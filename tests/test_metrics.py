from __future__ import annotations

from app.metrics import HISTORY_MAX, RECENT_JOBS_MAX, PipelineTiming, RuntimeMetrics
from app.serializers import metrics_status

SUCCESSFUL_TRANSCRIPTION_LATENCY_MS = 120
FAILED_TRANSCRIPTION_LATENCY_MS = 280
AVERAGE_TRANSCRIPTION_LATENCY_MS = 200
METRICS_SAMPLE_INTERVAL_SECONDS = 5.0


class _FakeClock:
    def __init__(self, start: float) -> None:
        self.current = start

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds


def _simulate_transcription(metrics: RuntimeMetrics, latency: int, *, success: bool) -> None:
    metrics.queued()
    metrics.started()
    metrics.record_result(latency, success=success)
    metrics.finished()


def test_runtime_metrics_track_work_and_outcomes() -> None:
    metrics = RuntimeMetrics(concurrency_limit=2)

    metrics.queued()
    assert metrics.snapshot().queue_depth == 1
    metrics.started()
    metrics.finished()

    _simulate_transcription(metrics, SUCCESSFUL_TRANSCRIPTION_LATENCY_MS, success=True)
    _simulate_transcription(metrics, FAILED_TRANSCRIPTION_LATENCY_MS, success=False)

    metrics.queued()
    metrics.dequeued(rejected=True)
    metrics.queued()
    metrics.dequeued()
    snapshot = metrics.snapshot()

    assert (
        snapshot.queue_depth,
        snapshot.active_transcriptions,
        snapshot.concurrency_limit,
        snapshot.successful_transcriptions,
        snapshot.failed_transcriptions,
        snapshot.rejected_transcriptions,
        snapshot.average_latency_ms,
        snapshot.last_latency_ms,
        snapshot.history,
    ) == (
        0,
        0,
        2,
        1,
        1,
        1,
        AVERAGE_TRANSCRIPTION_LATENCY_MS,
        FAILED_TRANSCRIPTION_LATENCY_MS,
        (),
    )


def test_runtime_metrics_history_samples_wh_aa(monkeypatch) -> None:
    metrics = RuntimeMetrics(concurrency_limit=1)
    clock = _FakeClock(1000.0)
    monkeypatch.setattr("app.metrics.time.monotonic", clock)

    history = metrics.snapshot(sample=True).history
    assert (len(history), history[0].queue_depth) == (1, 0)

    # Inside the min interval: no second sample.
    clock.advance(1.0)
    assert len(metrics.snapshot(sample=True).history) == 1

    metrics.queued()
    clock.advance(METRICS_SAMPLE_INTERVAL_SECONDS)
    history = metrics.snapshot(sample=True).history
    assert (len(history), history[-1].queue_depth) == (2, 1)

    # Cap the ring buffer.
    for _ in range(HISTORY_MAX + 5):
        clock.advance(METRICS_SAMPLE_INTERVAL_SECONDS)
        metrics.snapshot(sample=True)
    assert len(metrics.snapshot().history) == HISTORY_MAX


def test_offer_queue_admits_a_free_slot_even_when_waiting_is_forbidden() -> None:
    metrics = RuntimeMetrics(concurrency_limit=1)
    assert metrics.offer_queue(0) is True
    assert metrics.offer_queue(0) is False
    metrics.started()
    assert metrics.offer_queue(0) is False
    snapshot = metrics.snapshot()
    assert snapshot.queue_depth == 0
    assert snapshot.rejected_transcriptions == 2
    assert snapshot.active_transcriptions == 1


def test_offer_queue_caps_waiters_behind_a_busy_slot() -> None:
    metrics = RuntimeMetrics(concurrency_limit=1)
    assert metrics.offer_queue(1) is True
    metrics.started()
    assert metrics.offer_queue(1) is True
    assert metrics.offer_queue(1) is False
    snapshot = metrics.snapshot()
    assert snapshot.queue_depth == 1
    assert snapshot.rejected_transcriptions == 1


def test_stream_activity_does_not_dequeue_a_batch_job() -> None:
    metrics = RuntimeMetrics(2)
    metrics.queued()
    metrics.started(queued=False)
    assert metrics.snapshot().queue_depth == 1
    metrics.finished()
    assert metrics.snapshot().active_transcriptions == 0


def test_cleanup_latest_zero_duration_does_not_show_a_previous_pass() -> None:
    metrics = RuntimeMetrics(1)
    metrics.record_cleanup("applied", None, 250)
    metrics.record_cleanup("disabled", None, 0)
    metrics.record_cleanup("skipped", "raw_style", 0)
    snapshot = metrics.snapshot().cleanup
    assert snapshot.applied == 1
    assert snapshot.disabled == 1
    assert snapshot.skipped == 1
    assert snapshot.last_ms == 0


def _timing(total_ms: int, audio_ms: int) -> PipelineTiming:
    return PipelineTiming(
        total_ms=total_ms,
        normalization_ms=20,
        model_load_ms=0,
        inference_ms=total_ms - 20,
        audio_duration_ms=audio_ms,
        real_time_factor=None,
        engine="sherpa-onnx:test",
        peak_memory_mb=None,
    )


def test_recent_jobs_tell_uploads_streams_and_failures_apart() -> None:
    metrics = RuntimeMetrics(1)
    metrics.record_result(500, success=True, timing=_timing(500, 4000))
    metrics.record_result(9000, success=True)
    metrics.record_result(30, success=False)

    status = metrics_status(metrics.snapshot())

    assert [job.outcome for job in status.recent_jobs] == ["completed", "live", "failed"]
    assert [job.sequence for job in status.recent_jobs] == [1, 2, 3]
    assert status.recent_jobs[0].inference_ms == 480
    assert status.recent_jobs[1].inference_ms is None
    # Only a recording whose length is known counts towards the total.
    assert status.audio_transcribed_ms == 4000


def test_recent_jobs_are_capped_but_the_audio_total_is_not() -> None:
    metrics = RuntimeMetrics(1)
    recorded = RECENT_JOBS_MAX + 5
    for _ in range(recorded):
        metrics.record_result(100, success=True, timing=_timing(100, 1000))

    snapshot = metrics.snapshot()

    assert len(snapshot.recent_jobs) == RECENT_JOBS_MAX
    assert snapshot.recent_jobs[-1].sequence == recorded
    assert snapshot.audio_transcribed_ms == recorded * 1000
