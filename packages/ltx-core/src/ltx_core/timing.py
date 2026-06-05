from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import torch


_CURRENT_TIMING: ContextVar["TimingCollector | None"] = ContextVar("ltx_timing_collector", default=None)


def current_timing() -> "TimingCollector | None":
    collector = _CURRENT_TIMING.get()
    if collector is None or not collector.enabled:
        return None
    return collector


def timing_context(label: str):
    collector = current_timing()
    if collector is None:
        return nullcontext()
    return collector.time(label)


class TimingCollector:
    """Collect optional profiling timings across pipeline and core modules."""

    def __init__(self, enabled: bool, device: torch.device | None = None) -> None:
        self.enabled = enabled
        self.device = device
        self._elapsed: defaultdict[str, float] = defaultdict(float)
        self._counts: defaultdict[str, int] = defaultdict(int)

    def _synchronize(self) -> None:
        if not self.enabled:
            return
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

    @contextmanager
    def time(self, label: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return

        self._synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._synchronize()
            self._elapsed[label] += time.perf_counter() - start
            self._counts[label] += 1

    @contextmanager
    def activate(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return

        token = _CURRENT_TIMING.set(self)
        try:
            yield
        finally:
            _CURRENT_TIMING.reset(token)

    def wrap_iterator(self, label: str, iterator: Iterator[torch.Tensor]) -> Iterator[torch.Tensor]:
        if not self.enabled:
            yield from iterator
            return

        while True:
            self._synchronize()
            start = time.perf_counter()
            try:
                item = next(iterator)
            except StopIteration:
                break
            self._synchronize()
            self._elapsed[label] += time.perf_counter() - start
            self._counts[label] += 1
            yield item

    def print_summary(self, title: str) -> None:
        if not self.enabled:
            return

        total = sum(self._elapsed.values())
        print(f"Timing summary: {title}")
        for label, elapsed in sorted(self._elapsed.items(), key=lambda item: item[1], reverse=True):
            count = self._counts[label]
            avg = elapsed / count if count else 0.0
            pct = (elapsed / total * 100.0) if total else 0.0
            print(f"  {label}: {elapsed:.3f}s total, {count}x, {avg:.3f}s avg, {pct:.1f}%")
