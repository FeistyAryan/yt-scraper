"""Randomized delay to mimic human pacing and reduce bot-pattern detection."""

from __future__ import annotations

import asyncio
import random

from .config import DelayConfig


class RandomDelayStrategy:
    def __init__(self, config: DelayConfig) -> None:
        self.enabled = config.enabled
        self.min_ms = config.min_ms
        self.max_ms = config.max_ms

    def next_delay_ms(self) -> int:
        if not self.enabled:
            return 0
        span = max(0, self.max_ms - self.min_ms)
        return self.min_ms + random.randint(0, span)

    async def sleep(self, ms: int) -> None:
        if ms <= 0:
            return
        await asyncio.sleep(ms / 1000.0)
