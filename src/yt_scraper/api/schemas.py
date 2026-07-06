"""Request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .jobs import JobStatus


class ScrapeVideoRequest(BaseModel):
    url: str


class ScrapeVideoResponse(BaseModel):
    video_id: str
    title: str
    segment_count: int
    output_dir: str


class ScrapeChannelRequest(BaseModel):
    url: str
    limit: int | None = None


class JobCreatedResponse(BaseModel):
    job_id: str
    status: JobStatus


class JobStatusResponse(BaseModel):
    id: str
    status: JobStatus
    created_at: str
    updated_at: str
    progress: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class ExportManifestResponse(BaseModel):
    segment_count: int
