"""Thin async wrapper around external process execution (yt-dlp, ffmpeg).

Isolates subprocess concerns from business logic and maps a missing binary to a
``DependencyError`` — mirroring the original execa-based helper.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from ..errors import DependencyError


@dataclass
class CommandResult:
    stdout: str
    stderr: str
    combined: str  # stdout + stderr — approximates execa's `all`, used for error detail


class ProcessError(Exception):
    """A command ran but exited non-zero. Carries captured output for diagnostics."""

    def __init__(self, binary: str, returncode: int, stdout: str, stderr: str, combined: str):
        super().__init__(f"{binary} exited with code {returncode}")
        self.binary = binary
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.combined = combined


async def run_command(binary: str, args: list[str], cwd: str | None = None) -> CommandResult:
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            *args,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as error:
        raise DependencyError(binary, error) from error

    stdout_b, stderr_b = await proc.communicate()
    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    combined = stdout + stderr

    if proc.returncode != 0:
        raise ProcessError(binary, proc.returncode or -1, stdout, stderr, combined)

    return CommandResult(stdout=stdout, stderr=stderr, combined=combined)


async def assert_binary_exists(binary: str) -> None:
    """Fail fast if a required binary is missing. Non-zero exit is tolerated
    (some ffmpeg builds return non-zero for --version); only ENOENT is fatal."""
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            "--version",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except FileNotFoundError as error:
        raise DependencyError(binary, error) from error

    await proc.wait()
