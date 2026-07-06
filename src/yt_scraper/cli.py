"""Command-line interface (Typer).

A thin adapter over the service layer — every command builds a Container and calls
the same pipelines the HTTP API uses. Preserves the original three commands.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import typer

from .container import build_container
from .errors import ScraperError

app = typer.Typer(
    add_completion=False,
    help="Scrape YouTube audio + Hindi subtitles for TTS dataset collection",
)


def _print_scraper_error(error: ScraperError) -> None:
    """Mirror the original CLI: name + message, then context with stderr truncated."""
    typer.echo(f"[{type(error).__name__}] {error.message}", err=True)
    ctx = error.context
    if ctx:
        display = {
            key: (f"{value[:400]}…" if isinstance(value, str) and len(value) > 400 else value)
            for key, value in ctx.items()
        }
        typer.echo(str(display), err=True)


def _run(coro: Coroutine[Any, Any, None]) -> None:
    try:
        asyncio.run(coro)
    except ScraperError as error:
        _print_scraper_error(error)
        raise typer.Exit(code=1) from error


@app.command()
def video(
    url: str = typer.Option(..., "--url", "-u", help="YouTube video URL"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output directory override"),
) -> None:
    """Scrape a single YouTube video."""
    _run(_video(url, output))


async def _video(url: str, output: str | None) -> None:
    overrides = {"output_dir": output} if output else None
    container = await build_container(overrides)

    work_dir = await container.create_temp_dir()
    try:
        result = await container.video_pipeline.run(url, work_dir)
        await container.manifest_writer.append_segments(result.segments)
        container.logger.info(
            "Done",
            video_id=result.video.id,
            segments=len(result.segments),
            output_dir=result.output_dir,
        )
    finally:
        await container.cleanup_dir(work_dir)


@app.command()
def channel(
    url: str = typer.Option(..., "--url", "-u", help="YouTube channel URL"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output directory override"),
    limit: int | None = typer.Option(None, "--limit", "-l", help="Process only the first N videos"),
    dry_run: bool = typer.Option(False, "--dry-run", help="List channel videos without downloading"),
    delay: bool = typer.Option(
        True, "--delay/--no-delay", help="Randomized delay between channel videos"
    ),
) -> None:
    """Scrape all videos from a YouTube channel."""
    _run(_channel(url, output, limit, dry_run, delay))


async def _channel(
    url: str, output: str | None, limit: int | None, dry_run: bool, delay: bool
) -> None:
    overrides: dict[str, Any] = {}
    if output:
        overrides["output_dir"] = output
    if not delay:
        overrides["delay"] = {"enabled": False}

    container = await build_container(overrides)
    summary = await container.channel_pipeline.run(url, limit=limit, dry_run=dry_run)
    container.logger.info("Channel scrape finished", summary=summary)


@app.command(name="export-manifest")
def export_manifest(
    output: str = typer.Option("./output", "--output", "-o", help="Output directory to scan"),
) -> None:
    """Rebuild dataset.manifest.txt from all existing output segments."""
    _run(_export_manifest(output))


async def _export_manifest(output: str) -> None:
    container = await build_container({"output_dir": output})
    container.logger.info("Rebuilding manifest from output folder...", output_dir=output)
    count = await container.manifest_writer.rebuild(output)
    container.logger.info("Manifest export complete", segment_count=count)


if __name__ == "__main__":
    app()
