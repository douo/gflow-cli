"""Worker + MCP end-to-end tests for multi-clip (count=1..4) video generation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from gflow_cli.api.video import VideoResult, VideoStarted, VideoStatus
from gflow_cli.config import reset_settings
from gflow_cli.data.store import DataStore
from gflow_cli.mcp import tools as mcp_tools
from gflow_cli.worker.daemon import FlowWorker
from gflow_cli.worker.queue import QueueRepository

_PID = "11111111-1111-1111-1111-111111111111"
_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _FakeClient:
    def __init__(self, result: VideoResult, started: tuple[VideoStarted, ...] = ()) -> None:
        self._result = result
        self._started = started
        self.generate_video = AsyncMock(side_effect=self._run)

    async def _run(self, **kwargs: Any) -> VideoResult:
        on_started = kwargs.get("on_started")
        if on_started is not None:
            for item in self._started:
                on_started(item)
        return self._result

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *_exc: object) -> bool:
        return False


def _make_variant(
    tmp_path: Path,
    idx: int,
    *,
    succeeded: bool = True,
    download_error: str | None = None,
) -> VideoResult:
    media_id = f"{idx}" * 8 + "-2222-2222-2222-222222222222"
    wf_id = f"{idx}" * 8 + "-3333-3333-3333-333333333333"
    local_path: Path | None = None
    if succeeded and download_error is None:
        staged = tmp_path / "staged" / f"{media_id}.mp4"
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(_MP4 + bytes([idx]))
        local_path = staged
    status = (
        VideoStatus(media_id=media_id, status="MEDIA_GENERATION_STATUS_SUCCESSFUL")
        if succeeded
        else VideoStatus(
            media_id=media_id,
            status="MEDIA_GENERATION_STATUS_FAILED",
            error_message="policy block",
        )
    )
    return VideoResult(
        status=status,
        local_path=local_path,
        project_id=_PID,
        flow_operation_id=wf_id,
        workflow_id=wf_id,
        transport="direct_http",
        visibility="headless",
        retried=False,
        download_error=download_error,
    )


@pytest.mark.asyncio
async def test_worker_and_mcp_full_i2v_count_4_relocates_numbered_and_returns_all_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """count=4 I2V relocates clips to clip_1..clip_4.mp4, records all 4 assets, returns 4 files."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    start = tmp_path / "start.png"
    start.write_bytes(_PNG)
    db_path = tmp_path / "gflow.db"
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GFLOW_CLI_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("GFLOW_CLI_DB_PATH", str(db_path))
    reset_settings()
    try:
        variants = tuple(_make_variant(tmp_path, i) for i in range(1, 5))
        started = tuple(
            VideoStarted(
                media_id=v.status.media_id,
                project_id=_PID,
                flow_operation_id=v.workflow_id,
                workflow_id=v.workflow_id,
            )
            for v in variants
        )
        batch = replace(variants[0], variants=variants)

        with DataStore.open(db_path) as store:
            store.conn.execute(
                "INSERT INTO profiles(name, profile_dir, first_seen_at) "
                "VALUES ('p1', ?, '2026-12-16T00:00:00Z')",
                (str(tmp_path / "home" / "profile_p1"),),
            )
            QueueRepository(store).enqueue_task(
                task_id="i2v-4",
                profile_name="p1",
                task_type="i2v",
                payload={
                    "prompt": "slow widescreen pan",
                    "mode": "i2v",
                    "model": "veo_3_1_lite",
                    "aspect": "16:9",
                    "duration": 8,
                    "count": 4,
                    "start_image": str(start),
                    "out_dir": str(out_dir),
                    "output_file": str(out_dir / "shot.mp4"),
                },
            )

        worker = FlowWorker("p1", str(db_path))
        try:
            fake = _FakeClient(batch, started=started)
            with (
                patch("gflow_cli.worker.daemon.FlowApiClient", return_value=fake),
                worker.repo.hold_task("i2v-4", claimant="test") as claimed,
            ):
                assert claimed is not None
                await worker.process_task(claimed)

            reply = mcp_tools.task_payload("p1", "i2v-4", db_path)
            assert reply["status"] == "completed"
            assert reply["route"] == "direct"
            assert reply["visibility"] == "headless"
            expected_files = [str(out_dir / f"shot_{i}.mp4") for i in range(1, 5)]
            assert reply["files"] == expected_files
            for path_str in expected_files:
                assert Path(path_str).is_file()
            assert reply["requested"] == 4
            assert reply["returned"] == 4
            assert reply["failed_count"] == 0
            assert "partial" not in reply
            assert [r["outcome"] for r in reply["results"]] == ["succeeded"] * 4
        finally:
            worker.close()
    finally:
        reset_settings()


@pytest.mark.asyncio
async def test_worker_and_mcp_partial_video_batch_reports_missing_ids_and_delivered_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial count=4 video batch delivers succeeded files and reports missing_media_ids."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    db_path = tmp_path / "gflow.db"
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GFLOW_CLI_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("GFLOW_CLI_DB_PATH", str(db_path))
    reset_settings()
    try:
        v1 = _make_variant(tmp_path, 1, succeeded=True)
        v2 = _make_variant(tmp_path, 2, succeeded=False)
        v3 = _make_variant(tmp_path, 3, succeeded=True)
        v4 = _make_variant(tmp_path, 4, succeeded=True, download_error="MediaDownloadError: 500")
        batch = replace(v1, variants=(v1, v2, v3, v4))

        with DataStore.open(db_path) as store:
            store.conn.execute(
                "INSERT INTO profiles(name, profile_dir, first_seen_at) "
                "VALUES ('p1', ?, '2026-12-16T00:00:00Z')",
                (str(tmp_path / "home" / "profile_p1"),),
            )
            QueueRepository(store).enqueue_task(
                task_id="t2v-partial",
                profile_name="p1",
                task_type="t2v",
                payload={
                    "prompt": "ocean waves",
                    "mode": "t2v",
                    "model": "omni-1.2-flash",
                    "duration": 4,
                    "resolution": "360p",
                    "aspect": "16:9",
                    "count": 4,
                    "out_dir": str(out_dir),
                    "output_file": str(out_dir / "wave.mp4"),
                },
            )

        worker = FlowWorker("p1", str(db_path))
        try:
            fake = _FakeClient(batch)
            with (
                patch("gflow_cli.worker.daemon.FlowApiClient", return_value=fake),
                worker.repo.hold_task("t2v-partial", claimant="test") as claimed,
            ):
                assert claimed is not None
                await worker.process_task(claimed)

            reply = mcp_tools.task_payload("p1", "t2v-partial", db_path)
            assert reply["status"] == "completed"
            assert reply["partial"] is True
            assert reply["requested"] == 4
            assert reply["returned"] == 2
            assert reply["failed_count"] == 2
            assert reply["files"] == [str(out_dir / "wave_1.mp4"), str(out_dir / "wave_3.mp4")]
            assert reply["missing_media_ids"] == [v2.status.media_id, v4.status.media_id]
            assert [r["outcome"] for r in reply["results"]] == [
                "succeeded",
                "failed",
                "succeeded",
                "failed",
            ]
        finally:
            worker.close()
    finally:
        reset_settings()


@pytest.mark.asyncio
async def test_worker_refuses_numbered_target_directory_collision_pre_spend(
    tmp_path: Path,
) -> None:
    """For count > 1, a directory at clip_2.mp4 fails pre-spend without calling Flow."""
    (tmp_path / "clip_2.mp4").mkdir()
    db_file = tmp_path / "gflow.db"
    with DataStore.open(db_file) as store:
        store.conn.execute(
            "INSERT INTO profiles(name, profile_dir, first_seen_at) "
            "VALUES ('default', 'C:/profiles/default', '2026-12-16T00:00:00Z')"
        )
        repo = QueueRepository(store)
        task = repo.enqueue_task(
            task_id="task-dir-2",
            profile_name="default",
            task_type="t2v",
            payload={
                "prompt": "p",
                "aspect": "16:9",
                "count": 2,
                "out_dir": str(tmp_path),
                "output_file": str(tmp_path / "clip.mp4"),
            },
        )
        worker = FlowWorker("default", str(db_file))
        fake = _FakeClient(_make_variant(tmp_path, 1))
        try:
            with patch("gflow_cli.worker.daemon.FlowApiClient", return_value=fake):
                await worker.process_task(task)
            updated = repo.get_task("task-dir-2")
            assert updated is not None
            assert updated.status == "failed"
            fake.generate_video.assert_not_called()
        finally:
            worker.close()


@pytest.mark.asyncio
async def test_mcp_generate_video_validates_count_and_numbered_out_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gflow_generate_video refuses count outside 1-4 and bad numbered out_file pre-enqueue."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "shot_2.mp4").mkdir()
    monkeypatch.setenv("GFLOW_CLI_OUTPUT_DIR", str(out_dir))
    reset_settings()
    try:
        for bad_count in (0, 5):
            res = await mcp_tools.gflow_generate_video(prompt="hi", count=bad_count)
            assert res["status"] == "error"
            assert res["error"]["title"] == "Invalid count"

        res_dir = await mcp_tools.gflow_generate_video(
            prompt="hi", count=2, out_file="shot.mp4"
        )
        assert res_dir["status"] == "error"
        assert res_dir["error"]["title"] == "Invalid Output"
    finally:
        reset_settings()
