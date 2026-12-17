# pyright: reportPrivateUsage=false
"""Direct text-to-video (``YhhmEf``) and image-to-video (``eb1hJf``) on flow.google.com.

One attempt covers the submit and everything after it: the ``jwpduf`` poll, the ``as29s``
read with the bare workflow id, and the original mp4's download. All of it runs after the
billed POST was sent, so any failure there is ``Indeterminate`` and the clip is never
resubmitted (spike 2026-11-27, "Direct video works end to end").
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import httpx
import structlog

from gflow_cli.api.generation_route import (
    VIDEO_FAMILY_MODELS,
    selected_video_request,
    video_target,
)
from gflow_cli.api.refusal import unusual_activity_refusal
from gflow_cli.api.submit_policy import CLIP_RECOVER_HINT, not_sent
from gflow_cli.api.transports._common import recoverable_clip_hint
from gflow_cli.api.transports._ui_common import _is_allowed_download_host
from gflow_cli.api.transports.batchexecute import (
    STATUS_RUNNING,
    UNUSUAL_ACTIVITY_REASON,
    GenerationRecord,
    generation_records,
    parse_frames,
    rpc_errors,
)
from gflow_cli.api.transports.direct_http._gateway import (
    SubmitAttempt,
    _client,
    _first_line,
    _post_request,
)
from gflow_cli.api.transports.direct_http._parse import (
    existing_record,
    failed_record,
    original_video_url,
)
from gflow_cli.api.transports.direct_http._session import (
    _project_shell,
    _prompt_box_settings,
    _session_headers,
)
from gflow_cli.api.transports.frame_builder import build_i2v_body, build_rpc_body, build_t2v_body
from gflow_cli.api.transports.migrated_recover import _verify
from gflow_cli.api.video import VideoResult, VideoStarted, VideoStatus
from gflow_cli.errors import (
    MediaDownloadError,
    NetworkError,
    TransportTimeoutError,
    WireFormatError,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from playwright.async_api import Page

    from gflow_cli.api import flow_wire
    from gflow_cli.api.generation_route import VideoWireTarget
    from gflow_cli.api.submit_policy import RecaptchaTokenSource
    from gflow_cli.api.transports.migrated_composer import ClipSaver
    from gflow_cli.api.video import GenerateVideoRequest, VideoStartedCallback

log = structlog.get_logger(__name__)

_RECONCILE_HINT = (
    "Flow may have accepted this video request before the error, so gflow did not resend "
    "it. Check the project in Flow for the new clip before running the command again."
)
_T2V = ("YhhmEf", "VIDEO_GENERATION", "video submit", _RECONCILE_HINT)
_I2V = ("eb1hJf", "VIDEO_GENERATION", "video submit", _RECONCILE_HINT)

#: A start frame as the ``eb1hJf`` item carries it: the uploaded media id and its crop box.
StartFrame = tuple[str, list[float | int | None]]


@dataclass(frozen=True)
class VideoJob:
    """What one direct video sends and how its clip is collected.

    ``request`` is the resolved request (a bare t2v's carries the account's selection, read
    before the mint by :func:`selected_target`) and ``target`` its measured key.
    """

    request: GenerateVideoRequest
    target: VideoWireTarget
    start: StartFrame | None
    save: ClipSaver
    download: bool
    poll_timeout_s: float
    poll_interval_s: float
    on_started: VideoStartedCallback | None = None


async def run_direct_video(
    *,
    tokens: RecaptchaTokenSource,
    page: Page,
    profile_dir: Path,
    project_id: str,
    job: VideoJob,
    http_transport: httpx.AsyncBaseTransport | None = None,
    on_before_submit: Callable[[], None] | None = None,
) -> VideoResult:
    """One direct video batch (1–4 clips): mint, send once, poll, read, download."""
    request, target, start = job.request, job.target, job.start
    started = time.perf_counter()
    spec = _T2V if start is None else _I2V
    attempt = SubmitAttempt(spec, profile_dir, tokens, on_before_submit=on_before_submit)
    async with _client(http_transport) as client, attempt:
        shell = await _project_shell(client, page, profile_dir, project_id)
        token = await attempt.mint()
        body = _submit_body(request, target, start, project_id, token, shell.at)
        log.info(
            "direct.frame_built",
            rpcid=spec[0],
            wire_key=target.wire_key,
            count=request.count,
        )
        source = f"/project/{project_id}"
        headers = await _session_headers(page, profile_dir)
        response = await attempt.send(client, _post_request(spec[0], source, shell, headers, body))
        submitted = _submitted_records(spec[0], response.text)
        attempt.note_accepted(
            [rec.media_id for rec in submitted],
            recover_hint=CLIP_RECOVER_HINT,
        )
        log.info(
            "direct.video_post",
            status=response.status_code,
            workflow_id=submitted[0].workflow_id,
            count=len(submitted),
        )
        for rec in submitted:
            await _notify(job.on_started, rec, project_id)
        read = _reader(client, page, profile_dir, shell, source)
        records = (
            [
                await _poll(
                    read,
                    submitted[0].workflow_id,
                    job.poll_timeout_s,
                    job.poll_interval_s,
                    fallback_media_id=submitted[0].media_id,
                )
            ]
            if len(submitted) == 1
            else await _poll_many(read, submitted, job.poll_timeout_s, job.poll_interval_s)
        )
        result = await _finish_video_results(client, read, records, project_id=project_id, job=job)
    log.info("direct.video", total_ms=int((time.perf_counter() - started) * 1000))
    return result


async def selected_target(
    page: Page, request: GenerateVideoRequest
) -> tuple[GenerateVideoRequest, VideoWireTarget]:
    """A bare t2v's request and key, from the account's selection; ``NotSent`` otherwise.

    Read before the balance read and the mint, on ``page`` once armed (on flow.google.com);
    ``localStorage`` is shared by every page of the context, a re-armed one included. An
    unread selection, an unmapped or rejected one or an unmeasured tuple sends nothing: the
    retry loop runs the UI path, which applies the selection itself.
    """
    selection = await _prompt_box_settings(page)
    resolved = None if selection is None else selected_video_request(request, selection)
    target = None if resolved is None else video_target(resolved)
    if resolved is None or target is None:
        log.info(
            "direct.t2v_key_unresolved",
            selection_read=selection is not None,
            mapped=selection is not None
            and selection.get("videoModelFamilyId") in VIDEO_FAMILY_MODELS,
        )
        raise not_sent("t2v_key_unresolved")
    log.info(
        "direct.t2v_key_resolved",
        wire_key=target.wire_key,
        model=None if resolved.model is None else resolved.model.value,
        source="local_storage",
    )
    return resolved, target


def _submit_body(
    request: GenerateVideoRequest,
    target: VideoWireTarget,
    start: StartFrame | None,
    project_id: str,
    token: str,
    at: str,
) -> str:
    entry_ids = tuple(
        (str(uuid.uuid4()).upper(), str(uuid.uuid4()).upper()) for _ in range(request.count)
    )
    batch_id = str(uuid.uuid4()).upper()
    if start is None:
        return build_t2v_body(
            prompt=request.prompt,
            wire_key=target.wire_key,
            aspect_slot=target.aspect_slot,
            duration=request.duration,
            project_id=project_id,
            recaptcha_token=token,
            at_token=at,
            entry_request_ids=entry_ids,
            batch_id=batch_id,
        )
    return build_i2v_body(
        prompt=request.prompt,
        wire_key=target.wire_key,
        aspect_slot=target.aspect_slot,
        start_media_id=start[0],
        crop=start[1],
        project_id=project_id,
        recaptcha_token=token,
        at_token=at,
        entry_request_ids=entry_ids,
        batch_id=batch_id,
    )


def _reader(
    client: httpx.AsyncClient,
    page: Page,
    profile_dir: Path,
    shell: flow_wire.Tokens,
    source: str,
) -> Callable[[str, object], Awaitable[str]]:
    """A read after the send: cookies are read live, and a failure is past the send."""

    async def read(rpcid: str, payload: object) -> str:
        read_headers = await _session_headers(page, profile_dir)
        body = build_rpc_body(rpcid, payload, shell.at)
        reply = await client.send(_post_request(rpcid, source, shell, read_headers, body))
        if reply.status_code != 200:
            raise NetworkError(
                detail=f"batchexecute {rpcid} answered HTTP {reply.status_code}",
                status=reply.status_code,
                route=f"batchexecute:{rpcid}",
                next_action="reconcile",
                remediation_hint=_RECONCILE_HINT,
            )
        return reply.text

    return read


def _submitted_records(rpcid: str, text: str) -> list[GenerationRecord]:
    payloads = [payload for frame, payload in parse_frames(text) if frame == rpcid]
    records: list[GenerationRecord] = []
    seen: set[tuple[str, str]] = set()
    for payload in payloads:
        try:
            found = generation_records(rpcid, payload)
        except WireFormatError:
            continue
        for rec in found:
            key = (rec.workflow_id, rec.media_id)
            if key not in seen:
                seen.add(key)
                records.append(rec)
    if not records:
        return generation_records(rpcid, payloads[0] if payloads else None)
    return records


async def _notify(
    on_started: VideoStartedCallback | None, record: GenerationRecord, project_id: str
) -> None:
    if on_started is None:
        return
    started = VideoStarted(
        media_id=record.media_id,
        project_id=project_id,
        flow_operation_id=record.workflow_id,
        workflow_id=record.workflow_id,
    )
    pending = on_started(started)
    if inspect.isawaitable(pending):
        await pending


def _raise_on_refusal_frame(text: str, rpcid: str, what: str) -> None:
    """Raise when ``rpcid``'s reply is Flow's refusal frame (#1569, #1597).

    Every read after the send runs after Flow accepted the submit, so the refusal may follow
    a billed request: ``maybe`` / ``reconcile``.
    """
    if any(e.rpcid == rpcid and UNUSUAL_ACTIVITY_REASON in e.reasons for e in rpc_errors(text)):
        raise unusual_activity_refusal(
            f"Flow refused {what}: {UNUSUAL_ACTIVITY_REASON}",
            route=f"batchexecute:{rpcid}",
            charged="maybe",
            next_action="reconcile",
        )


def _poll_step_records(
    text: str,
    pending: Sequence[str],
    initial: dict[str, GenerationRecord],
    latest: dict[str, GenerationRecord],
    settled: dict[str, GenerationRecord],
) -> None:
    for wf in pending:
        rec = existing_record(text, "jwpduf", wf) or failed_record(text, "jwpduf", wf)
        if rec is None:
            continue
        resolved = rec if rec.media_id else replace(rec, media_id=initial[wf].media_id)
        latest[wf] = resolved
        if resolved.is_done or resolved.is_failed:
            settled[wf] = resolved


async def _poll(
    read: Callable[[str, object], Awaitable[str]],
    workflow_id: str,
    timeout_s: float,
    interval_s: float,
    *,
    fallback_media_id: str = "",
) -> GenerationRecord:
    """``jwpduf`` until one workflow record is done or failed; stubs (no media id) are neither."""
    stub = GenerationRecord(
        workflow_id=workflow_id, project_id="", media_id=fallback_media_id, status=None
    )
    return (await _poll_many(read, (stub,), timeout_s, interval_s))[0]


async def _poll_many(
    read: Callable[[str, object], Awaitable[str]],
    submitted: Sequence[GenerationRecord],
    timeout_s: float,
    interval_s: float,
) -> list[GenerationRecord]:
    """``jwpduf`` until every submitted record is done or failed; stubs (no media id) are neither.

    A refusal frame for ``jwpduf`` ends the poll (#1569). When ``len(submitted) > 1`` and the
    deadline expires with at least one clip already terminal, completed clips are returned with
    remaining ones left non-terminal so partial batches are preserved rather than discarded.
    """
    order = [rec.workflow_id for rec in submitted]
    initial = {rec.workflow_id: rec for rec in submitted}
    latest = dict(initial)
    settled: dict[str, GenerationRecord] = {}
    deadline = time.monotonic() + timeout_s
    polls = 0
    while True:
        pending = [wf for wf in order if wf not in settled]
        text = await read("jwpduf", [None, None, [[wf] for wf in pending]])
        polls += 1
        _raise_on_refusal_frame(text, "jwpduf", f"the status poll for {', '.join(pending)}")
        _poll_step_records(text, pending, initial, latest, settled)
        if len(settled) == len(order):
            log.info(
                "direct.video_poll",
                polls=polls,
                done=all(r.is_done for r in settled.values()),
                count=len(order),
            )
            return [settled[wf] for wf in order]
        if time.monotonic() >= deadline:
            if not settled:
                label = order[0] if len(order) == 1 else ", ".join(order)
                raise TransportTimeoutError(
                    detail=(
                        f"direct video {label} not finished after {timeout_s:.0f} s of jwpduf"
                    ),
                    route="batchexecute:jwpduf",
                    next_action="reconcile",
                    remediation_hint=_RECONCILE_HINT,
                )
            log.info(
                "direct.video_poll_partial",
                polls=polls,
                settled=len(settled),
                total=len(order),
            )
            return [settled.get(wf, latest[wf]) for wf in order]
        await asyncio.sleep(interval_s)


def _record_status(record: GenerationRecord) -> VideoStatus:
    if record.is_done:
        return VideoStatus(media_id=record.media_id, status="MEDIA_GENERATION_STATUS_SUCCESSFUL")
    if record.is_failed:
        return VideoStatus(
            media_id=record.media_id,
            status="MEDIA_GENERATION_STATUS_FAILED",
            error_message=record.failure_message,
        )
    wire = (
        "MEDIA_GENERATION_STATUS_ACTIVE"
        if record.status == STATUS_RUNNING
        else "MEDIA_GENERATION_STATUS_PENDING"
    )
    return VideoStatus(media_id=record.media_id, status=wire)


def _variant_result(
    record: GenerationRecord,
    *,
    project_id: str,
    request: GenerateVideoRequest,
    local_path: Path | None = None,
    download_error: str | None = None,
) -> VideoResult:
    return VideoResult(
        status=_record_status(record),
        local_path=local_path,
        project_id=project_id,
        flow_operation_id=record.workflow_id,
        workflow_id=record.workflow_id,
        transport="direct_http",
        sent_request=request,
        download_error=download_error,
    )


async def _finish_video_results(
    client: httpx.AsyncClient,
    read: Callable[[str, object], Awaitable[str]],
    records: Sequence[GenerationRecord],
    *,
    project_id: str,
    job: VideoJob,
) -> VideoResult:
    """Download finished direct clip(s) and build the single- or multi-variant ``VideoResult``."""
    if job.request.count == 1 and len(records) == 1:
        record = records[0]
        local_path: Path | None = None
        if job.download and record.is_done:
            local_path = await _download(client, read, record, job.save)
        return _variant_result(
            record, project_id=project_id, request=job.request, local_path=local_path
        )

    results: list[VideoResult] = []
    download_errors: list[Exception] = []
    for record in records:
        if not record.is_done or not job.download:
            results.append(_variant_result(record, project_id=project_id, request=job.request))
            continue
        try:
            local_path = await _download(client, read, record, job.save)
        except Exception as exc:  # noqa: BLE001 - preserve sibling clips on partial download failure
            log.warning(
                "direct.variant_download_failed",
                media_id=record.media_id,
                error=type(exc).__name__,
            )
            download_errors.append(exc)
            results.append(
                _variant_result(
                    record,
                    project_id=project_id,
                    request=job.request,
                    download_error=f"{type(exc).__name__}: {_first_line(exc)}",
                )
            )
        else:
            results.append(
                _variant_result(
                    record,
                    project_id=project_id,
                    request=job.request,
                    local_path=local_path,
                )
            )
    delivered = any(r.status.succeeded and r.download_error is None for r in results)
    settled = all(r.is_done or r.is_failed for r in records)
    if download_errors and not delivered and settled:
        raise download_errors[0]
    primary = next(
        (r for r in results if r.status.succeeded and r.download_error is None),
        results[0],
    )
    return replace(primary, variants=tuple(results))


async def _download(
    client: httpx.AsyncClient,
    read: Callable[[str, object], Awaitable[str]],
    record: GenerationRecord,
    save: ClipSaver,
) -> Path:
    """Fetch the record's original mp4 (:func:`_fetch_clip`) and store it."""
    return await save(record.media_id, await _fetch_clip(client, read, record))


async def _fetch_clip(
    client: httpx.AsyncClient,
    read: Callable[[str, object], Awaitable[str]],
    record: GenerationRecord,
) -> bytes:
    """Read the original mp4's URL with ``as29s`` and fetch it: allowlisted host, no cookies,
    no redirects, size checked against the record."""
    media_id, workflow_id = record.media_id, record.workflow_id
    text = await read("as29s", [workflow_id])
    _raise_on_refusal_frame(text, "as29s", f"the download read for {workflow_id}")
    url = original_video_url(text, workflow_id)
    if url is None:
        raise WireFormatError(
            detail=f"as29s named no original mp4 for workflow {workflow_id}",
            route="batchexecute:as29s",
            remediation_hint=recoverable_clip_hint(media_id),
        )
    if not _is_allowed_download_host(url):
        raise WireFormatError(
            detail=(
                f"video download: refusing {httpx.URL(url).host!r} (not an allowed Google host)"
            ),
            route="batchexecute:as29s",
            remediation_hint=recoverable_clip_hint(media_id),
        )
    reply = await client.get(url)
    if reply.status_code != 200:
        raise MediaDownloadError(
            media_id=media_id,
            detail=f"video download answered HTTP {reply.status_code} for {media_id!r}",
            status=reply.status_code,
            route="flow-content.google",
            remediation_hint=recoverable_clip_hint(media_id),
            retryable=False,
        )
    expected = existing_record(text, "as29s", workflow_id)
    size = expected.size_bytes if expected is not None and expected.size_bytes else None
    _verify(reply.content, expected=size or record.size_bytes, media_id=media_id)
    return reply.content
