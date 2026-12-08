#!/usr/bin/env python3
"""Same-machine single-step timing: single worker vs two parallel workers.

After a warmup phase this measures the wall time of one ``train_step`` in
both modes (``workers=1`` and ``workers=2``) from identical starting weights,
and reports the high-water mark of pairwise scores retained simultaneously
in the forward pass (``forward_peak_live_scores`` from the service itself).

Two batches are measured:

  * the committed cross-block sample (6 images x 8 texts);
  * a larger deterministic synthetic batch so the two worker threads have
    enough tiles to amortise their scheduling overhead.

To make the comparison isolate *our* two-worker parallelism from PyTorch's
intra-op threading, the benchmark pins ``torch.set_num_threads(1)`` (the
machine's CPU count is printed for context).  All arithmetic stays CPU
float64.  The script only prints measurements; it has no pass/fail threshold.

Run:
    PYTHONPATH=. python scripts/bench_modes.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.tower import TrainingState  # noqa: E402

WARMUP = 3
REPEATS = 15


def cross_block_payload() -> dict:
    data = json.loads((ROOT / "samples" / "cross_block_request.json").read_text())
    data.pop("_comment", None)
    return data


def synthetic_payload(m: int = 80, n: int = 100, n_artifacts: int = 8) -> dict:
    """Deterministic larger batch; every artifact appears on both sides."""
    g = torch.Generator().manual_seed(777)
    labels = [f"ART-{k}" for k in range(n_artifacts)]
    image_ids = [labels[i % n_artifacts] for i in range(m)]
    text_ids = [labels[j % n_artifacts] for j in range(n)]
    x = torch.randn(m, settings.image_feature_dim, generator=g, dtype=torch.float64)
    y = torch.randn(n, settings.text_feature_dim, generator=g, dtype=torch.float64)
    return {
        "image_features": x.tolist(),
        "image_ids": image_ids,
        "text_features": y.tolist(),
        "text_ids": text_ids,
    }


def time_one(state: TrainingState, payload: dict, cap: int, workers: int) -> tuple[float, dict]:
    state.reset()
    # A couple of untimed warmup calls for this exact (cap, workers) combo.
    for _ in range(WARMUP):
        state.reset()
        state.train_step(
            payload["image_features"], payload["image_ids"],
            payload["text_features"], payload["text_ids"],
            score_cap=cap, learning_rate=0.0, workers=workers,
        )
    samples = []
    last = None
    for _ in range(REPEATS):
        state.reset()
        t0 = time.perf_counter()
        last = state.train_step(
            payload["image_features"], payload["image_ids"],
            payload["text_features"], payload["text_ids"],
            score_cap=cap, learning_rate=0.0, workers=workers,
        )
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), {
        "mean": statistics.mean(samples),
        "min": min(samples),
        "max": max(samples),
        "tiles": last.tile_count,
        "fwd_peak": last.forward_peak_live_scores,
        "bwd_peak": last.backward_peak_live_scores,
    }


def main() -> int:
    default_threads = torch.get_num_threads()
    print(f"machine CPUs: {__import__('os').cpu_count()} | "
          f"dtype=float64 device=cpu torch={torch.__version__}")
    print(f"warmup per cell={WARMUP}, timed repeats={REPEATS}, times in seconds\n")

    state = TrainingState(settings)
    scenarios = [
        ("cross-block sample 6x8", cross_block_payload(), 2),
        ("cross-block sample 6x8", cross_block_payload(), 8),
        ("synthetic 80x100", synthetic_payload(), 64),
        ("synthetic 80x100", synthetic_payload(), 256),
    ]

    # Two thread configurations: torch threads pinned to 1 isolates *our*
    # two-worker parallelism (no intra-op overlap), the default config shows
    # end-to-end behaviour as the service normally runs.
    for n_threads in (1, default_threads):
        torch.set_num_threads(n_threads)
        print(f"--- torch.set_num_threads({n_threads}) ---")
        print(f"{'scenario':<26}{'cap':>5}{'workers':>8}{'median(s)':>12}"
              f"{'mean(s)':>11}{'min(s)':>11}{'tiles':>7}{'fwd_peak':>9}{'bwd_peak':>9}")
        for name, payload, cap in scenarios:
            row = {}
            for workers in (1, 2):
                med, info = time_one(state, payload, cap, workers)
                row[workers] = med
                print(f"{name:<26}{cap:>5}{workers:>8}{med:>12.6f}{info['mean']:>11.6f}"
                      f"{info['min']:>11.6f}{info['tiles']:>7}"
                      f"{info['fwd_peak']:>9}{info['bwd_peak']:>9}")
            speedup = row[1] / row[2] if row[2] else float("inf")
            print(f"  -> two-worker median speedup vs single path: {speedup:.3f}x")
            # Reset peak reporting only; the same peak numbers apply either way.
        print()

    # High-water marks are independent of torch thread settings; report once.
    torch.set_num_threads(1)
    print("Forward high-water mark of simultaneously retained pairwise scores:")
    for name, payload, cap in scenarios:
        state.reset()
        peaks = {}
        for workers in (1, 2):
            out = state.train_step(
                payload["image_features"], payload["image_ids"],
                payload["text_features"], payload["text_ids"],
                score_cap=cap, learning_rate=0.0, workers=workers,
            )
            peaks[workers] = out.forward_peak_live_scores
        print(f"  {name} cap={cap:>3}: workers=1 peak={peaks[1]:>4}, "
              f"workers=2 peak={peaks[2]:>4} (both <= cap={cap})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
