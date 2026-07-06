"""HTTP endpoints — thin handlers that delegate to the service layer.

Single-video scrapes run to completion (they're short). Channel scrapes return a
job id immediately and run in the background; poll GET /jobs/{id} for progress.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from .jobs import JobStore, launch_channel_job
from .schemas import (
    ExportManifestResponse,
    JobCreatedResponse,
    JobStatusResponse,
    ScrapeChannelRequest,
    ScrapeVideoRequest,
    ScrapeVideoResponse,
)

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/scrape/video", response_model=ScrapeVideoResponse)
async def scrape_video(req: ScrapeVideoRequest, request: Request) -> ScrapeVideoResponse:
    container = request.app.state.container
    work_dir = await container.create_temp_dir()
    try:
        result = await container.video_pipeline.run(req.url, work_dir)
        await container.manifest_writer.append_segments(result.segments)
        return ScrapeVideoResponse(
            video_id=result.video.id,
            title=result.video.title,
            segment_count=len(result.segments),
            output_dir=result.output_dir,
        )
    finally:
        await container.cleanup_dir(work_dir)


@router.post("/scrape/channel", response_model=JobCreatedResponse, status_code=202)
async def scrape_channel(req: ScrapeChannelRequest, request: Request) -> JobCreatedResponse:
    container = request.app.state.container
    jobs: JobStore = request.app.state.jobs
    job = launch_channel_job(
        store=jobs,
        container=container,
        logger=container.logger,
        url=req.url,
        limit=req.limit,
    )
    return JobCreatedResponse(job_id=job.id, status=job.status)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str, request: Request) -> JobStatusResponse:
    jobs: JobStore = request.app.state.jobs
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        id=job.id,
        status=job.status,
        created_at=job.created_at,
        updated_at=job.updated_at,
        progress=job.progress,
        result=job.result,
        error=job.error,
    )


@router.post("/export-manifest", response_model=ExportManifestResponse)
async def export_manifest(request: Request) -> ExportManifestResponse:
    container = request.app.state.container
    count = await container.manifest_writer.rebuild(container.config.output_dir)
    return ExportManifestResponse(segment_count=count)
