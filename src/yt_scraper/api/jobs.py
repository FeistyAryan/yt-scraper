"""In-process background job tracking for long-running channel scrapes.

No external broker (Redis/Celery) — a channel scrape runs as an asyncio task and
reports progress into an in-memory store. Durability across restarts comes from
the on-disk ScrapeStateStore: a resumed scrape re-reads completed IDs and skips
them, so an interrupted job simply continues where it left off on the next run.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import structlog

from ..container import Container


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    id: str
    status: JobStatus = JobStatus.PENDING
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    progress: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class JobStore:
    """Thread-free store: all mutations happen on the event loop."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        # Strong references to in-flight background tasks. Without this, asyncio
        # only holds a weak reference and a running job can be garbage-collected
        # mid-execution.
        self._tasks: set[asyncio.Task[None]] = set()

    def track_task(self, task: asyncio.Task[None]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def create(self) -> Job:
        job = Job(id=str(uuid.uuid4()))
        self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def _touch(self, job: Job) -> None:
        job.updated_at = _now()

    def set_progress(self, job_id: str, progress: dict[str, Any]) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            return
        job.status = JobStatus.RUNNING
        job.progress = progress
        self._touch(job)

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            return
        job.status = JobStatus.COMPLETED
        job.result = result
        self._touch(job)

    def fail(self, job_id: str, error: str) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            return
        job.status = JobStatus.FAILED
        job.error = error
        self._touch(job)


async def run_channel_job(
    *,
    store: JobStore,
    job_id: str,
    container: Container,
    logger: structlog.stdlib.BoundLogger,
    url: str,
    limit: int | None,
) -> None:
    """Execute a channel scrape, streaming progress into the JobStore."""
    store.set_progress(job_id, {"index": 0, "total": None, "status": "starting"})

    def on_progress(progress: dict[str, Any]) -> None:
        store.set_progress(job_id, progress)

    try:
        summary = await container.channel_pipeline.run(url, limit=limit, on_progress=on_progress)
        store.complete(job_id, summary)
        logger.info("Channel job complete", job_id=job_id)
    except Exception as error:  # noqa: BLE001 — surface any failure as job state
        store.fail(job_id, str(error))
        logger.error("Channel job failed", job_id=job_id, err=str(error))


def launch_channel_job(
    *,
    store: JobStore,
    container: Container,
    logger: structlog.stdlib.BoundLogger,
    url: str,
    limit: int | None,
) -> Job:
    """Create a job and kick off its background task; returns immediately."""
    job = store.create()
    task = asyncio.create_task(
        run_channel_job(
            store=store,
            job_id=job.id,
            container=container,
            logger=logger,
            url=url,
            limit=limit,
        )
    )
    store.track_task(task)
    return job
