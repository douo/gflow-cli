"""Multi-profile pool scheduling, tiered cooldown state, and safe failover.

Coordinates multiple signed-in Google Flow profiles so that when one profile
enters a WAF/risk or daily-quota cooldown, eligible generation tasks rotate to
another healthy profile in the pool instead of stalling the pipeline.

Design invariants:
- Never auto-failover when ``charged != "no"`` (``charged="maybe"`` always
  stays ``reconcile`` and is never re-submitted on another account).
- Never rotate requests that reference account-scoped Flow media UUIDs or saved
  Flow Characters (``@Name`` / ``reference_entities``); only text-only or
  local-file reference tasks can move across accounts.
- Cooldowns are tracked per ``(profile, scope)`` where ``scope`` is ``"image"``
  or ``"video"``, with per-model quota entries so exhausting e.g. ``nano3``
  does not block ``nano2`` or video on the same account.
- Risk (WAF 403) cooldowns escalate ``5m -> 15m -> 45m -> 60m`` on consecutive
  rejections and reset immediately on the first completed run.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import structlog

from gflow_cli import profile_store
from gflow_cli.auth import profile_dir
from gflow_cli.config import Settings, get_settings
from gflow_cli.data.queries import list_projects
from gflow_cli.data.store import DataStore
from gflow_cli.error_docs import mcp_docs_pointer
from gflow_cli.errors import outcome_members

log = structlog.get_logger(__name__)

Scope = Literal["image", "video"]
FailureKind = Literal["risk", "quota", "auth"]

#: Escalating WAF/risk cooldown: 5m -> 15m -> 45m -> 60m (capped), reset on success.
RISK_COOLDOWN_BASE_SECONDS: float = 300.0
RISK_COOLDOWN_MULTIPLIER: int = 3
RISK_COOLDOWN_MAX_SECONDS: float = 3600.0
#: Daily model/account quota exhaustion cooldown (6 hours).
QUOTA_COOLDOWN_SECONDS: float = 6 * 3600.0
#: Expired/revoked session cooldown while rotating to healthy profiles (30 min).
AUTH_COOLDOWN_SECONDS: float = 1800.0

POOL_STATE_FILENAME = "profile_pool_state.json"

_VIDEO_TASK_TYPES = frozenset({"t2v", "i2v", "r2v", "extend", "edit", "movie"})
_ROTATABLE_TASK_TYPES = frozenset({"t2i", "i2i", "t2v", "i2v", "r2v"})

_MODEL_QUOTA_ALIASES: dict[str, str] = {
    "nano2": "nano2",
    "nano21": "nano2",
    "nano2.1": "nano2",
    "nano-2.1": "nano2",
    "narwhal": "nano2",
    # nano2 and nano2-lite share Flow's daily image quota pool.
    "nano2-lite": "nano2",
    "harbor_seal": "nano2",
    "nano3": "nano3",
    "nano-3": "nano3",
    "beluga_thinking_med": "nano3",
    "beluga": "nano3",
    "nano-pro": "nano-pro",
    "gem_pix_2": "nano-pro",
    "veo-lite": "veo_3_1_lite",
    "veo_lite": "veo_3_1_lite",
    "veo_3_1_lite": "veo_3_1_lite",
    "omni-1.2": "omni_1_2_flash",
    "omni-1.2-flash": "omni_1_2_flash",
    "omni_1_2_flash": "omni_1_2_flash",
}


def scope_for_task_type(task_type: str) -> Scope:
    """Map a queue ``task_type`` to its cooldown scope (``"image"`` or ``"video"``)."""
    return "video" if task_type in _VIDEO_TASK_TYPES else "image"


def normalize_model_quota_key(model: str | None) -> str | None:
    """Normalize a CLI/MCP model string into its quota-pool key, or ``None``."""
    if not isinstance(model, str):
        return None
    cleaned = model.strip().lower()
    if not cleaned:
        return None
    return _MODEL_QUOTA_ALIASES.get(cleaned, cleaned)


def configured_pool_names(*, settings: Settings | None = None) -> list[str]:
    """Configured profile pool names from ``GFLOW_CLI_PROFILE_POOL`` or ``config.toml``."""
    cfg = settings or get_settings()
    if cfg.profile_pool is not None and cfg.profile_pool.strip():
        try:
            return profile_store.parse_profile_pool(cfg.profile_pool)
        except ValueError:
            log.warning("profile_pool.invalid_env", value=cfg.profile_pool)
            return []
    return profile_store.get_configured_profile_pool(cfg.home)


def active_pool_profiles(
    primary_profile: str,
    *,
    settings: Settings | None = None,
) -> list[str]:
    """Existing profile directories participating in rotation.

    Returns ``[primary_profile]`` when no multi-profile pool is configured.
    When a pool is configured, keeps only profiles whose directories exist on
    disk (preserving pool order and falling back to ``[primary_profile]`` if
    none exist).
    """
    cfg = settings or get_settings()
    names = configured_pool_names(settings=cfg)
    if not names:
        return [primary_profile]
    existing: list[str] = []
    for name in names:
        if cfg.profile_subdir(name).exists() or profile_dir(name).exists():
            existing.append(name)
        else:
            log.warning("profile_pool.missing_profile_dir", profile=name)
    return existing or [primary_profile]


def _as_dict(value: object) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return cast("dict[str, Any]", value)
    return None


def _as_mapping(value: object) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return cast("Mapping[str, Any]", value)
    return None


def _nonempty_list(value: object) -> bool:
    return isinstance(value, list) and bool(cast("list[Any]", value))


def can_rotate_payload(payload: Mapping[str, Any], task_type: str) -> bool:
    """True when ``payload`` has no account-scoped Flow media/character bindings."""
    if task_type not in _ROTATABLE_TASK_TYPES:
        return False
    if payload.get("provider") == "gemini":
        return False
    # Account-scoped Flow image media UUIDs cannot be read from another account.
    if _nonempty_list(payload.get("refs")):
        return False
    # Saved Flow Characters (@Name or entity ids) are account-scoped.
    if _nonempty_list(payload.get("reference_entities")):
        return False
    if _nonempty_list(payload.get("reference_entity_names")):
        return False
    prompt = payload.get("prompt")
    if isinstance(prompt, str) and "@" in prompt:
        return False
    # Account-scoped video start/end frame media UUIDs.
    return not (payload.get("initial_frame_media_id") or payload.get("end_frame_media_id"))


def classify_pool_failure(result: Mapping[str, Any]) -> tuple[FailureKind | None, str]:
    """Classify a failed MCP task reply for pool cooldown & failover.

    Strictly requires ``charged == "no"`` so an indeterminate or possibly-billed
    submission is never re-run on another account.
    """
    if result.get("status") not in ("failed", "error"):
        return None, ""
    err = _as_mapping(result.get("error"))
    if err is None:
        return None, ""
    # Iron rule: never auto-failover unless Flow confirmed nothing was billed.
    if err.get("charged") != "no":
        return None, ""
    err_type = str(err.get("type") or "").lower()
    detail = str(err.get("detail") or err.get("title") or "")
    detail_lower = detail.lower()
    exit_code = err.get("exit_code")

    if (
        "waf-rejection" in err_type
        or "public_error_unusual_activity" in detail_lower
        or exit_code == 10
    ):
        return "risk", detail
    if (
        "model-quota-reached" in err_type
        or "insufficient-credits" in err_type
        or "rate-limit" in err_type
        or exit_code in (4, 40)
    ):
        return "quota", detail
    if (
        "auth-expired" in err_type
        or "auth-missing" in err_type
        or "flow-account-chooser" in err_type
        or exit_code in (2, 12, 38)
    ):
        return "auth", detail
    return None, ""


def project_owner_profile(db_path: Path, project_id: str) -> str | None:
    """Return the profile name recorded as owning ``project_id`` in SQLite, or ``None``."""
    if not project_id or not db_path.exists():
        return None
    try:
        with DataStore.open(db_path) as store:
            row = store.conn.execute(
                "SELECT profile_name FROM projects WHERE flow_project_id = ? LIMIT 1",
                (project_id,),
            ).fetchone()
            return str(row["profile_name"]) if row is not None else None
    except Exception:  # noqa: BLE001 - best-effort catalog lookup
        return None


def standing_project_for_profile(db_path: Path, profile: str) -> str | None:
    """Return the newest recorded Flow project id for ``profile``, or ``None``."""
    if not db_path.exists():
        return None
    try:
        rows = list_projects(db_path=db_path, profile=profile, limit=1, offset=0)
        return rows[0].project_id if rows else None
    except Exception:  # noqa: BLE001 - best-effort catalog lookup
        return None


def resolve_project_for_profile(
    *,
    db_path: Path,
    target_profile: str,
    original_profile: str,
    original_project: str | None,
    project_name: str | None,
    pool_active: bool,
) -> tuple[str | None, bool]:
    """Resolve the Flow project id to use on ``target_profile``.

    Returns ``(project_id, remapped)``:
    - When ``target_profile == original_profile``: keeps ``original_project`` if
      provided; if omitted (and no explicit ``project_name`` asks for a new one)
      while pool rotation is active, reuses ``target_profile``'s newest standing
      project to avoid project churn.
    - When rotated to a different ``target_profile``: keeps ``original_project``
      only if the catalog says ``target_profile`` owns it; otherwise maps to
      ``target_profile``'s newest standing project (or ``None`` so Flow creates
      one cleanly on first run).
    """
    if target_profile == original_profile:
        if original_project is not None or project_name is not None or not pool_active:
            return original_project, False
        standing = standing_project_for_profile(db_path, target_profile)
        return standing, standing is not None

    if original_project is not None:
        owner = project_owner_profile(db_path, original_project)
        if owner == target_profile:
            return original_project, False

    if project_name is not None:
        return None, True
    standing = standing_project_for_profile(db_path, target_profile)
    return standing, True


def _blank_entry() -> dict[str, Any]:
    return {
        "risk_streak": 0,
        "cooldown_until": 0.0,
        "kind": "",
        "reason": "",
        "model_quotas": {},
        "updated_at": 0.0,
    }


class ProfilePoolManager:
    """Persistent cooldown & round-robin state for a set of Flow profiles."""

    def __init__(
        self,
        *,
        state_path: Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._explicit_state_path = state_path
        self._clock = clock
        self._lock = threading.Lock()

    def _state_path(self) -> Path:
        if self._explicit_state_path is not None:
            return self._explicit_state_path
        return get_settings().home / POOL_STATE_FILENAME

    def _load(self) -> dict[str, Any]:
        path = self._state_path()
        if not path.exists():
            return {"entries": {}, "round_robin": {}}
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"entries": {}, "round_robin": {}}
        data = _as_dict(raw_data)
        if data is None:
            return {"entries": {}, "round_robin": {}}
        entries = _as_dict(data.get("entries"))
        rr = _as_dict(data.get("round_robin"))
        return {
            "entries": dict(entries) if entries is not None else {},
            "round_robin": dict(rr) if rr is not None else {},
        }

    def _save(self, data: dict[str, Any]) -> None:
        path = self._state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".pool_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _key(profile: str, scope: Scope) -> str:
        return f"{profile}:{scope}"

    def record_success(
        self,
        profile: str,
        scope: Scope,
        *,
        model: str | None = None,
    ) -> None:
        """Reset risk streak and clear cooldowns for ``(profile, scope)`` on success."""
        now = self._clock()
        mkey = normalize_model_quota_key(model)
        with self._lock:
            data = self._load()
            key = self._key(profile, scope)
            entry = _as_dict(data["entries"].get(key))
            if entry is None:
                return
            changed = False
            if entry.get("risk_streak", 0) or float(entry.get("cooldown_until", 0.0)) > 0.0:
                entry["risk_streak"] = 0
                entry["cooldown_until"] = 0.0
                entry["kind"] = ""
                entry["reason"] = ""
                changed = True
            quotas = _as_dict(entry.get("model_quotas"))
            if quotas is not None and mkey and mkey in quotas:
                quotas.pop(mkey, None)
                changed = True
            if changed:
                entry["updated_at"] = now
                data["entries"][key] = entry
                self._save(data)

    def record_risk_rejection(
        self,
        profile: str,
        scope: Scope,
        *,
        reason: str = "",
    ) -> float:
        """Record a WAF/risk rejection with escalating ``5m -> 15m -> 45m -> 60m`` cooldown."""
        now = self._clock()
        with self._lock:
            data = self._load()
            key = self._key(profile, scope)
            raw = _as_dict(data["entries"].get(key))
            entry: dict[str, Any] = dict(raw) if raw is not None else _blank_entry()
            streak = int(entry.get("risk_streak", 0)) + 1
            duration = min(
                RISK_COOLDOWN_BASE_SECONDS * (RISK_COOLDOWN_MULTIPLIER ** (streak - 1)),
                RISK_COOLDOWN_MAX_SECONDS,
            )
            entry["risk_streak"] = streak
            entry["cooldown_until"] = max(float(entry.get("cooldown_until", 0.0)), now + duration)
            entry["kind"] = "risk"
            entry["reason"] = reason[:200]
            entry["updated_at"] = now
            data["entries"][key] = entry
            self._save(data)
            log.warning(
                "profile_pool.risk_cooldown",
                profile=profile,
                scope=scope,
                streak=streak,
                cooldown_s=int(duration),
            )
            return duration

    def record_quota_exhausted(
        self,
        profile: str,
        scope: Scope,
        *,
        model: str | None = None,
        duration: float = QUOTA_COOLDOWN_SECONDS,
        reason: str = "",
    ) -> float:
        """Record a model- or scope-level quota exhaustion cooldown."""
        now = self._clock()
        mkey = normalize_model_quota_key(model)
        with self._lock:
            data = self._load()
            key = self._key(profile, scope)
            raw = _as_dict(data["entries"].get(key))
            entry: dict[str, Any] = dict(raw) if raw is not None else _blank_entry()
            if mkey:
                raw_quotas = _as_dict(entry.get("model_quotas"))
                quotas: dict[str, Any] = dict(raw_quotas) if raw_quotas is not None else {}
                quotas[mkey] = {
                    "cooldown_until": now + duration,
                    "reason": reason[:200],
                }
                entry["model_quotas"] = quotas
            else:
                entry["cooldown_until"] = max(
                    float(entry.get("cooldown_until", 0.0)), now + duration
                )
                entry["kind"] = "quota"
                entry["reason"] = reason[:200]
            entry["updated_at"] = now
            data["entries"][key] = entry
            self._save(data)
            log.warning(
                "profile_pool.quota_cooldown",
                profile=profile,
                scope=scope,
                model=mkey,
                cooldown_s=int(duration),
            )
            return duration

    def record_auth_failure(self, profile: str, *, reason: str = "") -> float:
        """Record an auth failure on both image and video scopes for ``profile``."""
        now = self._clock()
        with self._lock:
            data = self._load()
            for scope in ("image", "video"):
                key = f"{profile}:{scope}"
                raw = _as_dict(data["entries"].get(key))
                entry: dict[str, Any] = dict(raw) if raw is not None else _blank_entry()
                entry["cooldown_until"] = max(
                    float(entry.get("cooldown_until", 0.0)), now + AUTH_COOLDOWN_SECONDS
                )
                entry["kind"] = "auth"
                entry["reason"] = reason[:200]
                entry["updated_at"] = now
                data["entries"][key] = entry
            self._save(data)
            log.warning(
                "profile_pool.auth_cooldown",
                profile=profile,
                cooldown_s=int(AUTH_COOLDOWN_SECONDS),
            )
            return AUTH_COOLDOWN_SECONDS

    def record_failure(
        self,
        profile: str,
        scope: Scope,
        kind: FailureKind,
        *,
        model: str | None = None,
        reason: str = "",
    ) -> float:
        """Dispatch failure recording by ``kind``."""
        if kind == "risk":
            return self.record_risk_rejection(profile, scope, reason=reason)
        if kind == "quota":
            return self.record_quota_exhausted(profile, scope, model=model, reason=reason)
        return self.record_auth_failure(profile, reason=reason)

    def clear_profile(self, profile: str | None = None) -> None:
        """Clear cooldown state for one ``profile``, or all profiles if ``None``."""
        with self._lock:
            data = self._load()
            if profile is None:
                data["entries"] = {}
                data["round_robin"] = {}
            else:
                for scope in ("image", "video"):
                    data["entries"].pop(f"{profile}:{scope}", None)
            self._save(data)

    def _entry_remaining(
        self,
        data: Mapping[str, Any],
        profile: str,
        scope: Scope,
        *,
        model: str | None = None,
        now: float,
    ) -> tuple[float, str, str, int]:
        """Return ``(remaining_s, kind, reason, risk_streak)`` for one ``(profile, scope)``."""
        entry = _as_dict(data["entries"].get(self._key(profile, scope)))
        if entry is None:
            return 0.0, "", "", 0
        streak = int(entry.get("risk_streak", 0))
        best_rem = max(0.0, float(entry.get("cooldown_until", 0.0)) - now)
        best_kind = str(entry.get("kind") or "") if best_rem > 0 else ""
        best_reason = str(entry.get("reason") or "") if best_rem > 0 else ""

        mkey = normalize_model_quota_key(model)
        quotas = _as_dict(entry.get("model_quotas"))
        q_info = _as_dict(quotas.get(mkey)) if (mkey and quotas is not None) else None
        if q_info is not None:
            q_rem = max(0.0, float(q_info.get("cooldown_until", 0.0)) - now)
            if q_rem > best_rem:
                best_rem = q_rem
                best_kind = "quota"
                best_reason = str(q_info.get("reason") or f"model quota exhausted ({mkey})")
        return best_rem, best_kind, best_reason, streak

    def select_candidates(
        self,
        profiles: Sequence[str],
        scope: Scope,
        *,
        model: str | None = None,
        preferred_profile: str | None = None,
        advance_round_robin: bool = True,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Order healthy profiles for execution and report currently cooling ones.

        - If ``preferred_profile`` is given (e.g. caller passed a project owned
          by that profile) and is healthy, it is placed first.
        - Otherwise, healthy profiles are ordered using a per-scope round-robin
          cursor so multi-account traffic spreads evenly instead of saturating
          one profile before switching.
        """
        now = self._clock()
        with self._lock:
            data = self._load()
            healthy: list[str] = []
            cooling: list[dict[str, Any]] = []
            for p in profiles:
                rem, kind, reason, streak = self._entry_remaining(
                    data, p, scope, model=model, now=now
                )
                if rem > 0:
                    cooling.append(
                        {
                            "profile": p,
                            "scope": scope,
                            "kind": kind or "risk",
                            "remaining_seconds": math.ceil(rem),
                            "risk_streak": streak,
                            "reason": reason,
                        }
                    )
                else:
                    healthy.append(p)

            cooling.sort(key=lambda item: item["remaining_seconds"])

            if len(healthy) > 1:
                if preferred_profile and preferred_profile in healthy:
                    healthy = [preferred_profile, *[p for p in healthy if p != preferred_profile]]
                else:
                    idx = int(data["round_robin"].get(scope, 0)) % len(healthy)
                    healthy = healthy[idx:] + healthy[:idx]
                    if advance_round_robin:
                        data["round_robin"][scope] = (idx + 1) % len(healthy)
                        self._save(data)

            return healthy, cooling

    def has_active_cooldowns(self, profiles: Sequence[str] | None = None) -> bool:
        """True if any profile (or any in ``profiles``) has an unexpired cooldown."""
        now = self._clock()
        with self._lock:
            data = self._load()
            entries = data["entries"]
            for key, raw_entry in entries.items():
                entry = _as_dict(raw_entry)
                if entry is None:
                    continue
                prof = key.split(":", 1)[0]
                if profiles is not None and prof not in profiles:
                    continue
                if float(entry.get("cooldown_until", 0.0)) > now:
                    return True
                quotas = _as_dict(entry.get("model_quotas"))
                if quotas is not None:
                    for raw_q in quotas.values():
                        q = _as_dict(raw_q)
                        if q is not None and float(q.get("cooldown_until", 0.0)) > now:
                            return True
            return False

    def snapshot(
        self,
        profiles: Sequence[str],
        *,
        db_path: Path | None = None,
    ) -> dict[str, Any]:
        """Build a JSON-serializable status summary of every profile in ``profiles``."""
        now = self._clock()
        with self._lock:
            data = self._load()
            rows: list[dict[str, Any]] = []
            for p in profiles:
                scopes_info: dict[str, Any] = {}
                for scope in ("image", "video"):
                    rem, kind, reason, streak = self._entry_remaining(
                        data, p, scope, model=None, now=now
                    )
                    entry = _as_dict(data["entries"].get(self._key(p, scope)))
                    active_model_quotas: dict[str, int] = {}
                    quotas = _as_dict(entry.get("model_quotas")) if entry is not None else None
                    if quotas is not None:
                        for mk, raw_qv in quotas.items():
                            qv = _as_dict(raw_qv)
                            if qv is not None:
                                q_rem = float(qv.get("cooldown_until", 0.0)) - now
                                if q_rem > 0:
                                    active_model_quotas[mk] = math.ceil(q_rem)
                    scope_row: dict[str, Any] = {
                        "state": "cooling" if rem > 0 else "ready",
                        "risk_streak": streak,
                    }
                    if rem > 0:
                        scope_row["kind"] = kind or "risk"
                        scope_row["remaining_seconds"] = math.ceil(rem)
                        if reason:
                            scope_row["reason"] = reason
                    if active_model_quotas:
                        scope_row["model_quotas_remaining_seconds"] = active_model_quotas
                    scopes_info[scope] = scope_row
                item: dict[str, Any] = {"profile": p, "scopes": scopes_info}
                if db_path is not None:
                    item["standing_project"] = standing_project_for_profile(db_path, p)
                rows.append(item)
            return {
                "profiles": list(profiles),
                "members": rows,
            }


def all_cooling_error_envelope(
    cooling: list[dict[str, Any]],
    *,
    scope: Scope,
    failover_attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Structured error envelope returned when every profile in the pool is cooling."""
    min_wait = min((int(c["remaining_seconds"]) for c in cooling), default=60)
    summary_parts = [
        f"{c['profile']} ({c['kind']}, {c['remaining_seconds']}s left)" for c in cooling
    ]
    err_type = "https://gflow-cli.dev/errors/rate-limit"
    error_body: dict[str, Any] = {
        "type": err_type,
        "title": "All Pool Profiles Cooling Down",
        "status": 429,
        "detail": (
            f"All {len(cooling)} profiles in the {scope} pool are cooling down: "
            + ", ".join(summary_parts)
        ),
        "retry_after": min_wait,
        "remediation_hint": (
            f"Wait {min_wait}s for the earliest profile cooldown to expire, add another "
            "profile via `gflow auth login --profile <name> --browser chrome` and "
            "`gflow auth pool set ...`, or pass an explicit profile=<name>."
        ),
        "docs": mcp_docs_pointer(err_type),
        "retryable": True,
        **outcome_members("no", "wait"),
    }
    envelope: dict[str, Any] = {
        "status": "failed",
        "error": error_body,
        "pool_status": cooling,
    }
    if failover_attempts:
        envelope["failover_attempts"] = failover_attempts
    return envelope


#: Process-wide pool manager backed by ``$GFLOW_CLI_HOME/profile_pool_state.json``.
pool_manager = ProfilePoolManager()
