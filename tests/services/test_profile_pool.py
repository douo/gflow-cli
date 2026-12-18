"""Tests for multi-profile pool config, tiered cooldowns, failover, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from gflow_cli import profile_store
from gflow_cli.cli import main as cli_main
from gflow_cli.config import reset_settings
from gflow_cli.data.models import ProjectRecord
from gflow_cli.data.repository import DataRepository
from gflow_cli.data.store import DataStore
from gflow_cli.services import profile_pool as pp


def _make_profile(home: Path, name: str) -> Path:
    pdir = home / f"profile_{name}"
    pdir.mkdir(parents=True, exist_ok=True)
    return pdir


def _seed_project(db_path: Path, profile: str, project_id: str, home: Path) -> None:
    with DataStore.open(db_path) as store:
        repo = DataRepository(store)
        repo.upsert_profile(profile, _make_profile(home, profile))
        repo.upsert_project(
            ProjectRecord(
                id=f"proj-rec-{profile}",
                flow_project_id=project_id,
                profile_name=profile,
                title=f"proj-{profile}",
                source="mcp",
            )
        )


class TestProfileStorePool:
    def test_parse_and_persist_pool(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        reset_settings()
        _make_profile(tmp_path, "flow-main")
        _make_profile(tmp_path, "flow-2")

        assert profile_store.parse_profile_pool(" flow-main, flow-2 , flow-main ") == [
            "flow-main",
            "flow-2",
        ]
        assert profile_store.parse_profile_pool(["flow-2", "flow-main"]) == [
            "flow-2",
            "flow-main",
        ]
        with pytest.raises(ValueError, match="invalid characters"):
            profile_store.parse_profile_pool("flow-main,../evil")

        cfg = profile_store.set_profile_pool(["flow-main", "flow-2"])
        assert cfg == tmp_path / "config.toml"
        assert profile_store.get_configured_profile_pool() == ["flow-main", "flow-2"]

        # Preserves default_profile alongside profile_pool.
        profile_store.set_default_profile("flow-main")
        assert profile_store.get_default_profile() == "flow-main"
        assert profile_store.get_configured_profile_pool() == ["flow-main", "flow-2"]

        # Renaming a profile keeps pool membership intact.
        profile_store.rename_profile("flow-2", "flow-backup")
        assert profile_store.get_configured_profile_pool() == ["flow-main", "flow-backup"]

        # Deleting a profile removes it from the pool cleanly.
        profile_store.delete_profile("flow-backup")
        assert profile_store.get_configured_profile_pool() == ["flow-main"]

        profile_store.clear_profile_pool()
        assert profile_store.get_configured_profile_pool() == []
        assert profile_store.get_default_profile() == "flow-main"

    def test_set_profile_pool_rejects_missing_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        reset_settings()
        _make_profile(tmp_path, "flow-main")
        with pytest.raises(FileNotFoundError, match="ghost"):
            profile_store.set_profile_pool(["flow-main", "ghost"])


class TestCooldownStateMachine:
    def test_risk_cooldown_escalates_and_resets_on_success(self, tmp_path: Path) -> None:
        now = [1000.0]
        mgr = pp.ProfilePoolManager(state_path=tmp_path / "pool.json", clock=lambda: now[0])

        assert mgr.record_risk_rejection("a", "image", reason="WAF") == 300.0
        now[0] += 301.0
        assert mgr.record_risk_rejection("a", "image", reason="WAF") == 900.0
        now[0] += 901.0
        assert mgr.record_risk_rejection("a", "image", reason="WAF") == 2700.0
        now[0] += 2701.0
        assert mgr.record_risk_rejection("a", "image", reason="WAF") == 3600.0
        # Capped at 60m on further rejections.
        now[0] += 3601.0
        assert mgr.record_risk_rejection("a", "image", reason="WAF") == 3600.0

        # Video scope is completely unaffected by image risk cooldown.
        healthy_v, cooling_v = mgr.select_candidates(["a", "b"], "video")
        assert "a" in healthy_v
        assert cooling_v == []

        # Persistence across fresh manager instances.
        mgr2 = pp.ProfilePoolManager(state_path=tmp_path / "pool.json", clock=lambda: now[0])
        healthy_i, cooling_i = mgr2.select_candidates(["a", "b"], "image")
        assert healthy_i == ["b"]
        assert len(cooling_i) == 1
        assert cooling_i[0]["profile"] == "a"
        assert cooling_i[0]["risk_streak"] == 5

        # One success resets streak back to 0 (next rejection starts at 5m again).
        mgr2.record_success("a", "image")
        assert mgr2.record_risk_rejection("a", "image", reason="WAF") == 300.0

    def test_model_quota_cooldown_is_scoped_per_model_pool(self, tmp_path: Path) -> None:
        now = [5000.0]
        mgr = pp.ProfilePoolManager(state_path=tmp_path / "pool.json", clock=lambda: now[0])

        mgr.record_quota_exhausted("a", "image", model="nano3", duration=3600.0, reason="quota")
        # nano3 skips profile "a", but nano2 and video still see "a" as healthy.
        h_n3, c_n3 = mgr.select_candidates(["a", "b"], "image", model="nano3")
        assert h_n3 == ["b"]
        assert c_n3[0]["profile"] == "a" and c_n3[0]["kind"] == "quota"

        h_n2, c_n2 = mgr.select_candidates(["a", "b"], "image", model="nano2")
        assert set(h_n2) == {"a", "b"}
        assert c_n2 == []

        # nano2 and nano2-lite share Flow's quota pool.
        mgr.record_quota_exhausted("b", "image", model="nano2", duration=1800.0)
        h_lite, c_lite = mgr.select_candidates(["a", "b"], "image", model="nano2-lite")
        assert h_lite == ["a"]
        assert c_lite[0]["profile"] == "b"

    def test_round_robin_and_preferred_owner_selection(self, tmp_path: Path) -> None:
        now = [100.0]
        mgr = pp.ProfilePoolManager(state_path=tmp_path / "pool.json", clock=lambda: now[0])

        h1, _ = mgr.select_candidates(["a", "b", "c"], "image")
        h2, _ = mgr.select_candidates(["a", "b", "c"], "image")
        h3, _ = mgr.select_candidates(["a", "b", "c"], "image")
        assert [h1[0], h2[0], h3[0]] == ["a", "b", "c"]

        # When caller passes a project owned by healthy profile "b", stick to "b" first.
        hp, _ = mgr.select_candidates(["a", "b", "c"], "image", preferred_profile="b")
        assert hp[0] == "b"

        # If "b" enters cooldown, rotate away cleanly.
        mgr.record_risk_rejection("b", "image")
        hp2, cooling = mgr.select_candidates(["a", "b", "c"], "image", preferred_profile="b")
        assert "b" not in hp2
        assert len(cooling) == 1 and cooling[0]["profile"] == "b"


class TestRotationRulesAndClassification:
    @pytest.mark.parametrize(
        ("task_type", "payload", "expected"),
        [
            ("t2i", {"prompt": "cat", "model": "nano3"}, True),
            ("i2i", {"prompt": "cat", "ref_paths": ["/tmp/a.jpg"], "refs": []}, True),
            ("t2v", {"prompt": "dog", "model": "veo_3_1_lite"}, True),
            ("i2v", {"prompt": "dog", "initial_frame": "/tmp/a.jpg"}, True),
            ("r2v", {"prompt": "dog", "reference_images": ["/tmp/a.jpg"]}, True),
            # Account-scoped bindings must NOT rotate:
            ("i2i", {"prompt": "cat", "refs": [{"name": "uuid-1"}]}, False),
            ("t2i", {"prompt": "draw @Hero", "model": "nano3"}, False),
            ("t2i", {"prompt": "cat", "reference_entities": ["ent-1"]}, False),
            ("i2v", {"prompt": "dog", "initial_frame_media_id": "mid-1"}, False),
            ("t2i", {"prompt": "cat", "provider": "gemini"}, False),
            ("extend", {"prompt": "more"}, False),
            ("edit", {"prompt": "fix"}, False),
        ],
    )
    def test_can_rotate_payload(
        self, task_type: str, payload: dict[str, Any], expected: bool
    ) -> None:
        assert pp.can_rotate_payload(payload, task_type) is expected

    def test_classify_pool_failure_enforces_charged_no(self) -> None:
        waf_no = {
            "status": "failed",
            "error": {
                "type": "https://gflow-cli.dev/errors/waf-rejection",
                "detail": "PUBLIC_ERROR_UNUSUAL_ACTIVITY",
                "exit_code": 10,
                "charged": "no",
            },
        }
        assert pp.classify_pool_failure(waf_no)[0] == "risk"

        # charged="maybe" MUST NEVER rotate.
        waf_maybe = {
            "status": "failed",
            "error": {
                "type": "https://gflow-cli.dev/errors/waf-rejection",
                "detail": "PUBLIC_ERROR_UNUSUAL_ACTIVITY",
                "exit_code": 10,
                "charged": "maybe",
            },
        }
        assert pp.classify_pool_failure(waf_maybe) == (None, "")

        # Content policy rejection is not a profile cooldown/failover fault.
        content_err = {
            "status": "failed",
            "error": {
                "type": "https://gflow-cli.dev/errors/content-policy",
                "detail": "PUBLIC_ERROR_SEXUAL",
                "exit_code": 5,
                "charged": "no",
            },
        }
        assert pp.classify_pool_failure(content_err) == (None, "")

        quota_err = {
            "status": "failed",
            "error": {
                "type": "https://gflow-cli.dev/errors/model-quota-reached",
                "detail": "Daily limit reached",
                "exit_code": 4,
                "charged": "no",
            },
        }
        assert pp.classify_pool_failure(quota_err)[0] == "quota"

    def test_project_mapping_across_profiles(self, tmp_path: Path) -> None:
        db_path = tmp_path / "gflow.db"
        proj_a = "11111111-1111-1111-1111-111111111111"
        proj_b = "22222222-2222-2222-2222-222222222222"
        _seed_project(db_path, "flow-main", proj_a, tmp_path)
        _seed_project(db_path, "flow-2", proj_b, tmp_path)

        # Staying on original keeps proj_a.
        p, remapped = pp.resolve_project_for_profile(
            db_path=db_path,
            target_profile="flow-main",
            original_profile="flow-main",
            original_project=proj_a,
            project_name=None,
            pool_active=True,
        )
        assert (p, remapped) == (proj_a, False)

        # Rotating from flow-main (proj_a) to flow-2 maps to flow-2's standing proj_b.
        p2, remapped2 = pp.resolve_project_for_profile(
            db_path=db_path,
            target_profile="flow-2",
            original_profile="flow-main",
            original_project=proj_a,
            project_name=None,
            pool_active=True,
        )
        assert (p2, remapped2) == (proj_b, True)

        # Rotating to flow-3 (no project yet) returns None so Flow creates one cleanly.
        p3, remapped3 = pp.resolve_project_for_profile(
            db_path=db_path,
            target_profile="flow-3",
            original_profile="flow-main",
            original_project=proj_a,
            project_name=None,
            pool_active=True,
        )
        assert (p3, remapped3) == (None, True)


class TestMcpPoolIntegration:
    @pytest.mark.asyncio
    async def test_failover_on_uncharged_waf_remaps_project_and_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gflow_cli.mcp import tools

        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_DB_PATH", str(tmp_path / "gflow.db"))
        monkeypatch.setenv("GFLOW_CLI_PROFILE_POOL", "flow-main,flow-2")
        reset_settings()

        db_path = tmp_path / "gflow.db"
        proj_a = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        proj_b = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        _seed_project(db_path, "flow-main", proj_a, tmp_path)
        _seed_project(db_path, "flow-2", proj_b, tmp_path)

        mgr = pp.ProfilePoolManager(state_path=tmp_path / "pool_state.json", clock=lambda: 1000.0)
        monkeypatch.setattr(tools, "pool_manager", mgr)

        calls: list[tuple[str, str | None]] = []

        async def fake_single(
            *,
            profile: str,
            task_type: str,
            payload: dict[str, Any],
            wait: bool,
        ) -> dict[str, Any]:
            calls.append((profile, payload.get("project_id")))
            if profile == "flow-main":
                err_reply: dict[str, Any] = {
                    "status": "failed",
                    "task_id": "t-1",
                    "error": {
                        "type": "https://gflow-cli.dev/errors/waf-rejection",
                        "title": "WAF rejection (HTTP 403)",
                        "detail": "PUBLIC_ERROR_UNUSUAL_ACTIVITY",
                        "exit_code": 10,
                        "charged": "no",
                        "next_action": "wait",
                    },
                }
                mgr.record_risk_rejection(profile, "image", reason="PUBLIC_ERROR_UNUSUAL_ACTIVITY")
                return err_reply
            mgr.record_success(profile, "image", model="nano3")
            return {
                "status": "completed",
                "task_id": "t-2",
                "flow_project_id": payload.get("project_id"),
                "files": ["/tmp/out.jpg"],
            }

        monkeypatch.setattr(tools, "_execute_single_generation", fake_single)

        with tools._pool_rotation_scope(True):
            result = await tools._run_generation_task(
                profile="flow-main",
                task_type="i2i",
                payload={
                    "prompt": "portrait",
                    "model": "nano3",
                    "project_id": proj_a,
                    "ref_paths": ["/tmp/ref.jpg"],
                    "refs": [],
                },
                wait=True,
            )

        assert result["status"] == "completed"
        assert result["profile"] == "flow-2"
        assert result["flow_project_id"] == proj_b
        assert calls == [("flow-main", proj_a), ("flow-2", proj_b)]
        assert len(result["failover_attempts"]) == 1
        assert result["failover_attempts"][0]["profile"] == "flow-main"
        assert result["failover_attempts"][0]["kind"] == "risk"

        # Next call skips cooling flow-main immediately and goes straight to flow-2.
        calls.clear()
        with tools._pool_rotation_scope(True):
            result2 = await tools._run_generation_task(
                profile="flow-main",
                task_type="i2i",
                payload={
                    "prompt": "portrait 2",
                    "model": "nano3",
                    "project_id": proj_a,
                    "ref_paths": ["/tmp/ref.jpg"],
                    "refs": [],
                },
                wait=True,
            )
        assert result2["status"] == "completed"
        assert calls == [("flow-2", proj_b)]

    @pytest.mark.asyncio
    async def test_no_failover_on_charged_maybe_or_content_policy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gflow_cli.mcp import tools

        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_DB_PATH", str(tmp_path / "gflow.db"))
        monkeypatch.setenv("GFLOW_CLI_PROFILE_POOL", "flow-main,flow-2")
        reset_settings()
        _make_profile(tmp_path, "flow-main")
        _make_profile(tmp_path, "flow-2")

        mgr = pp.ProfilePoolManager(state_path=tmp_path / "pool_state.json", clock=lambda: 1000.0)
        monkeypatch.setattr(tools, "pool_manager", mgr)

        fake_single = AsyncMock(
            return_value={
                "status": "failed",
                "task_id": "t-maybe",
                "error": {
                    "type": "https://gflow-cli.dev/errors/indeterminate-outcome",
                    "detail": "timeout after send",
                    "charged": "maybe",
                    "next_action": "reconcile",
                },
            }
        )
        monkeypatch.setattr(tools, "_execute_single_generation", fake_single)

        with tools._pool_rotation_scope(True):
            res = await tools._run_generation_task(
                profile="flow-main",
                task_type="t2i",
                payload={"prompt": "cat", "model": "nano3"},
                wait=True,
            )
        assert res["status"] == "failed"
        assert fake_single.await_count == 1

    @pytest.mark.asyncio
    async def test_all_profiles_cooling_returns_wait_envelope_without_launching(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gflow_cli.mcp import tools

        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_DB_PATH", str(tmp_path / "gflow.db"))
        monkeypatch.setenv("GFLOW_CLI_PROFILE_POOL", "flow-main,flow-2")
        reset_settings()
        _make_profile(tmp_path, "flow-main")
        _make_profile(tmp_path, "flow-2")

        mgr = pp.ProfilePoolManager(state_path=tmp_path / "pool_state.json", clock=lambda: 1000.0)
        mgr.record_risk_rejection("flow-main", "image", reason="WAF")
        mgr.record_risk_rejection("flow-2", "image", reason="WAF")
        monkeypatch.setattr(tools, "pool_manager", mgr)

        fake_single = AsyncMock()
        monkeypatch.setattr(tools, "_execute_single_generation", fake_single)

        with tools._pool_rotation_scope(True):
            res = await tools._run_generation_task(
                profile="flow-main",
                task_type="t2i",
                payload={"prompt": "cat", "model": "nano3"},
                wait=True,
            )
        assert fake_single.await_count == 0
        assert res["status"] == "failed"
        assert res["error"]["charged"] == "no"
        assert res["error"]["next_action"] == "wait"
        assert res["error"]["retry_after"] == 300
        assert len(res["pool_status"]) == 2

    @pytest.mark.asyncio
    async def test_auth_status_includes_pool_only_when_configured_or_cooling(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gflow_cli.auth.verification import FlowSessionOutcome, FlowSessionStatus
        from gflow_cli.mcp import tools

        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_DB_PATH", str(tmp_path / "gflow.db"))
        monkeypatch.setenv("GFLOW_CLI_PROFILE_POOL", "flow-main,flow-2")
        reset_settings()
        _make_profile(tmp_path, "flow-main")
        _make_profile(tmp_path, "flow-2")

        mgr = pp.ProfilePoolManager(state_path=tmp_path / "pool_state.json", clock=lambda: 1000.0)
        mgr.record_risk_rejection("flow-2", "image", reason="WAF")
        monkeypatch.setattr(tools, "pool_manager", mgr)
        monkeypatch.setattr(tools, "_resolve_and_validate_profile", lambda p: "flow-main")

        async def fake_probe(pdir: Path, *, source: str = "chrome") -> FlowSessionStatus:
            return FlowSessionStatus(
                outcome=FlowSessionOutcome.AUTHENTICATED,
                user_email="a@example.com",
                source=source,
            )

        monkeypatch.setattr(tools.verification, "verify_flow_profile", fake_probe)
        res = await tools.gflow_auth_status()
        assert res["status"] == "authenticated"
        assert "pool" in res
        assert res["pool"]["profiles"] == ["flow-main", "flow-2"]
        by_name = {m["profile"]: m for m in res["pool"]["members"]}
        assert by_name["flow-main"]["scopes"]["image"]["state"] == "ready"
        assert by_name["flow-2"]["scopes"]["image"]["state"] == "cooling"


class TestAuthPoolCli:
    def test_cli_pool_commands(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_DB_PATH", str(tmp_path / "gflow.db"))
        reset_settings()
        _make_profile(tmp_path, "flow-main")
        _make_profile(tmp_path, "flow-2")
        profile_store.set_default_profile("flow-main")

        runner = CliRunner()
        r1 = runner.invoke(cli_main, ["auth", "pool", "set", "flow-main", "flow-2"])
        assert r1.exit_code == 0, r1.output
        assert profile_store.get_configured_profile_pool() == ["flow-main", "flow-2"]

        r2 = runner.invoke(cli_main, ["auth", "pool", "status", "--json"])
        assert r2.exit_code == 0, r2.output
        data = json.loads(r2.output)
        assert data["configured"] is True
        assert data["profiles"] == ["flow-main", "flow-2"]

        r3 = runner.invoke(cli_main, ["auth", "pool", "remove", "flow-2"])
        assert r3.exit_code == 0, r3.output
        assert profile_store.get_configured_profile_pool() == ["flow-main"]

        r4 = runner.invoke(cli_main, ["auth", "pool", "add", "flow-2"])
        assert r4.exit_code == 0, r4.output
        assert profile_store.get_configured_profile_pool() == ["flow-main", "flow-2"]

        r5 = runner.invoke(cli_main, ["auth", "pool", "clear"])
        assert r5.exit_code == 0, r5.output
        assert profile_store.get_configured_profile_pool() == []
