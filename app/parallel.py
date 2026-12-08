"""Two-worker parallel forward scoring with a *shared* pairwise-score budget.

When a training step requests ``workers=2`` the tile sequence produced by
:func:`app.chunked_loss.iter_tiles` is split into two disjoint streams and a
dedicated CPU worker thread runs each stream.  The key contract is that the
``score_cap`` bound applies to **both workers combined**: a global
:class:`ScoreBudget` with exactly ``score_cap`` permits is shared between the
two threads, so at every instant

    live score elements in worker 1 + live score elements in worker 2
        <= score_cap

A score counts against the budget for its whole lifetime, i.e. from the
moment its tile tensor is materialised until every statistic derived from it
has been computed -- including tiles that are already computed but still held
in memory while a worker is paused.

Both workers accumulate into their *own* per-line statistics / gradients and
the partial results are merged in deterministic worker order afterwards, so
the result is independent of thread scheduling.  The merge order differs from
the single-worker pass only by the association of floating-point additions,
which is harmless in float64 (measured diffs are ~1e-16, see REPORT.md).

If either worker raises, the other one is aborted as soon as it reaches its
next tile boundary, the budget is released by ``try/finally`` and the first
exception is re-raised as :class:`ParallelWorkerError`; the caller never
mutates any weight or step state on such a failure (whole-step rollback).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from .chunked_loss import (
    _col_positive_mask,
    _merge_online,
    _row_positive_mask,
    _tile_positive_stats,
    iter_tiles,
)

NEG_INF = float("-inf")


class ParallelWorkerError(RuntimeError):
    """Raised when one of the parallel tile workers fails.

    The whole training step is rejected: weights and step counter are left
    untouched.
    """

    code = "PARALLEL_WORKER_FAILED"


# --------------------------------------------------------------------------- #
# Shared global score budget
# --------------------------------------------------------------------------- #
class ScoreBudget:
    """Thread-safe global bound on simultaneously retained score elements.

    The budget is the *sum* across every worker.  ``acquire(k)`` blocks while
    fewer than ``k`` permits are free, which is what makes the shared-cap
    guarantee hold even when one worker keeps a finished tile live while
    paused.
    """

    def __init__(self, cap: int) -> None:
        if cap < 1:
            raise ValueError("score_cap must be a positive integer (>= 1)")
        self.cap = int(cap)
        self._free = int(cap)
        # Number of score elements retained right now (sum over workers).
        self.live = 0
        # High-water mark of simultaneously retained score elements.
        self.peak = 0
        self._cond = threading.Condition(threading.Lock())

    def acquire(self, k: int) -> None:
        if k > self.cap:
            # Tiles never exceed the cap by construction, but keep a clear
            # error instead of an eternal deadlock if that ever changes.
            raise RuntimeError(
                f"tile needs {k} score permits but the budget cap is {self.cap}"
            )
        with self._cond:
            if self._free >= k:
                # Fast path: no condition-wait machinery needed while enough
                # permits are free (the common case for well-sized tiles).
                self._free -= k
                self.live += k
                if self.live > self.peak:
                    self.peak = self.live
                return
            while self._free < k:
                self._cond.wait()
            self._free -= k
            self.live += k
            if self.live > self.peak:
                self.peak = self.live

    def release(self, k: int) -> None:
        with self._cond:
            if k > self.cap - self._free:
                raise RuntimeError("released more score permits than were held")
            self._free += k
            self.live -= k
            # Only wake a sibling when it might actually be able to proceed.
            self._cond.notify_all()

    class Lease:
        """Context manager retaining ``k`` permits for a tile's lifetime."""

        def __init__(self, budget: "ScoreBudget", k: int) -> None:
            self._budget = budget
            self._k = k

        def __enter__(self) -> "ScoreBudget.Lease":
            self._budget.acquire(self._k)
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            self._budget.release(self._k)

    def lease(self, k: int) -> "ScoreBudget.Lease":
        return ScoreBudget.Lease(self, k)


# --------------------------------------------------------------------------- #
# Deterministic worker control (used by the pause fixture and failure tests)
# --------------------------------------------------------------------------- #
@dataclass
class ParallelControl:
    """Hooks for observing / steering the two worker threads.

    Production calls leave every field at its default, in which case all hooks
    are no-ops.  Tests inject events to pause a worker after it has retained a
    given number of scores, or a callable to make a worker fail.

    - ``pause_after_scores``: maps a worker id to its *release* event; mere
      presence in the dict arms the pause, which fires the first time the
      worker reaches a tile boundary (with unit tiles that is exactly when it
      has retained one score).  The worker stays blocked -- still holding the
      tile's score permits -- until the test ``set()``s the release event.
    - ``on_retained``: called with ``(worker_id, total_live_across_workers)``
      right after a tile is retained.
    - ``fail_worker``: worker ``w`` raises ``ParallelWorkerError`` before
      processing its next tile once this returns True.
    """

    pause_after_scores: dict[int, threading.Event] = field(default_factory=dict)
    on_retained: Callable[[int, int], None] | None = None
    fail_worker: Callable[[int], bool] | None = None
    # Fired once per worker at its pause point; tests wait on these.
    paused_events: dict[int, threading.Event] = field(default_factory=dict)
    # Test-only: replace the production ``iter_tiles(m, n, cap)`` partition with
    # an explicit tile list (must still partition the matrix with every tile
    # <= cap).  Production callers leave this as None.
    tile_override: list[tuple[int, int, int, int]] | None = None

    def resolve_tiles(
        self, m: int, n: int, cap: int
    ) -> list[tuple[int, int, int, int]]:
        if self.tile_override is None:
            return list(iter_tiles(m, n, cap))
        tiles = list(self.tile_override)
        # Defensive validation so a bad fixture can never violate the cap.
        coverage = [[0] * n for _ in range(m)]
        for r0, r1, c0, c1 in tiles:
            if (r1 - r0) * (c1 - c0) > cap:
                raise ValueError("tile_override contains a tile exceeding score_cap")
            for r in range(r0, r1):
                for c in range(c0, c1):
                    coverage[r][c] += 1
        if any(v != 1 for row in coverage for v in row):
            raise ValueError("tile_override must partition every pair exactly once")
        return tiles

    def maybe_pause(self, worker_id: int, budget: ScoreBudget) -> None:
        gate = self.pause_after_scores.get(worker_id)
        if gate is None:
            return
        # One-shot: pause only on the first eligible tile of this worker.
        evt = self.paused_events.setdefault(worker_id, threading.Event())
        if not evt.is_set():
            evt.set()
            # Stay blocked (tile still retained) until the test opens the gate.
            gate.wait()

    def maybe_fail(self, worker_id: int) -> None:
        if self.fail_worker is not None and self.fail_worker(worker_id):
            raise ParallelWorkerError(
                f"injected failure in parallel scoring worker {worker_id}"
            )


# --------------------------------------------------------------------------- #
# Tile stream splitting and the two-thread runner
# --------------------------------------------------------------------------- #
def split_tiles_round_robin(
    tiles: Sequence[tuple[int, int, int, int]],
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Partition the tile sequence into two disjoint streams.

    Even tile indices go to worker 0, odd ones to worker 1, so each stream is
    a strided view over the same deterministic tile order and the two streams
    together still cover every pair exactly once.  Positives of one artifact
    routinely land in tiles assigned to *different* workers.
    """
    streams: tuple[list, list] = ([], [])
    for idx, tile in enumerate(tiles):
        streams[idx % 2].append(tile)
    return streams


def run_two_workers(
    worker_fn: Callable[[int, list[tuple[int, int, int, int]]], None],
    streams: tuple[
        list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]
    ],
) -> None:
    """Run ``worker_fn`` on two threads, one per stream; raise on any failure.

    The first worker exception is wrapped in :class:`ParallelWorkerError`.
    Whatever happens, both threads are joined before the exception propagates
    (a failed worker releases its budget permits in ``finally`` blocks, which
    unblocks the other thread so it can reach its abort check and finish).
    """

    errors: dict[int, BaseException] = {}
    threads: list[threading.Thread] = []

    def target(worker_id: int) -> None:
        try:
            worker_fn(worker_id, streams[worker_id])
        except BaseException as exc:  # noqa: BLE001 - re-raised after join
            errors[worker_id] = exc

    for worker_id in range(2):
        t = threading.Thread(
            target=target,
            args=(worker_id,),
            name=f"score-worker-{worker_id}",
            daemon=True,
        )
        threads.append(t)
        t.start()
    for t in threads:
        t.join()

    if errors:
        first_worker = min(errors)
        exc = errors[first_worker]
        if isinstance(exc, ParallelWorkerError):
            raise exc
        raise ParallelWorkerError(
            f"parallel scoring worker {first_worker} failed: {exc}"
        ) from exc


# --------------------------------------------------------------------------- #
# Parallel forward: per-worker partial statistics, merged deterministically
# --------------------------------------------------------------------------- #
def _fresh_line_state(length: int, dt: torch.dtype, device: torch.device):
    return (
        torch.full((length,), NEG_INF, dtype=dt, device=device),  # max
        torch.zeros((length,), dtype=dt, device=device),          # sum rel
    )


def _merge_line_state(
    max_acc: torch.Tensor,
    sum_acc: torch.Tensor,
    other_max: torch.Tensor,
    other_sum: torch.Tensor,
) -> None:
    """Merge another per-line LSE accumulator into ``max_acc/sum_acc``.

    Entries that were never touched by the other side stay ``(-inf, 0)`` and
    are ignored, so partial coverage per worker is fine.
    """
    active = torch.isfinite(other_max)
    if not bool(active.any()):
        return
    idx = active.nonzero(as_tuple=False).flatten()
    new_max = torch.maximum(max_acc[idx], other_max[idx])
    sum_acc[idx] = (
        sum_acc[idx] * torch.exp(max_acc[idx] - new_max)
        + other_sum[idx] * torch.exp(other_max[idx] - new_max)
    )
    max_acc[idx] = new_max


def parallel_chunked_statistics(
    P: torch.Tensor,
    Q: torch.Tensor,
    pos_cols_by_row: Sequence[Sequence[int]],
    pos_rows_by_col: Sequence[Sequence[int]],
    cap: int,
    control: ParallelControl | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, ScoreBudget]:
    """Two-worker version of :func:`chunked_loss.chunked_statistics`.

    Returns the same four per-line log-sum-exp vectors and tile count, plus
    the shared :class:`ScoreBudget` (callers read its high-water mark).
    """
    control = control or ParallelControl()
    m, n = P.shape[0], Q.shape[0]
    dt, device = P.dtype, P.device
    tiles = control.resolve_tiles(m, n, cap)
    streams = split_tiles_round_robin(tiles)
    budget = ScoreBudget(cap)

    # One partial accumulator set per worker: row LSE, col LSE, row-positive
    # LSE, col-positive LSE.
    partials = [
        {
            "row_max": torch.full((m,), NEG_INF, dtype=dt, device=device),
            "row_sum": torch.zeros((m,), dtype=dt, device=device),
            "col_max": torch.full((n,), NEG_INF, dtype=dt, device=device),
            "col_sum": torch.zeros((n,), dtype=dt, device=device),
            "rp_max": torch.full((m,), NEG_INF, dtype=dt, device=device),
            "rp_sum": torch.zeros((m,), dtype=dt, device=device),
            "cp_max": torch.full((n,), NEG_INF, dtype=dt, device=device),
            "cp_sum": torch.zeros((n,), dtype=dt, device=device),
        }
        for _ in range(2)
    ]
    abort = threading.Event()

    def worker(worker_id: int, my_tiles) -> None:
        st = partials[worker_id]
        for r0, r1, c0, c1 in my_tiles:
            if abort.is_set():
                return
            control.maybe_fail(worker_id)
            rr = torch.arange(r0, r1, device=device)
            cc = torch.arange(c0, c1, device=device)
            k = (r1 - r0) * (c1 - c0)
            try:
                with budget.lease(k):
                    # The only pairwise-score tensor of this worker; combined
                    # with the other worker's live tile it never exceeds cap.
                    T = P[r0:r1] @ Q[c0:c1].t()
                    if control.on_retained is not None:
                        control.on_retained(worker_id, budget.live)
                    control.maybe_pause(worker_id, budget)

                    # full-candidate row LSE
                    t_row_max = T.max(dim=1).values
                    t_row_lse = torch.logsumexp(T, dim=1)
                    old = st["row_max"][rr]
                    new_max = torch.maximum(old, t_row_max)
                    st["row_sum"][rr] = (
                        st["row_sum"][rr] * torch.exp(old - new_max)
                        + torch.exp(t_row_lse - new_max)
                    )
                    st["row_max"][rr] = new_max

                    # full-candidate column LSE
                    t_col_max = T.max(dim=0).values
                    t_col_lse = torch.logsumexp(T, dim=0)
                    oldc = st["col_max"][cc]
                    new_cmax = torch.maximum(oldc, t_col_max)
                    st["col_sum"][cc] = (
                        st["col_sum"][cc] * torch.exp(oldc - new_cmax)
                        + torch.exp(t_col_lse - new_cmax)
                    )
                    st["col_max"][cc] = new_cmax

                    # positive-only row / column LSE
                    mask_row = _row_positive_mask(
                        r0, r1, c0, c1, pos_cols_by_row
                    )
                    pt_max, pt_sum = _tile_positive_stats(T, mask_row, dim=1)
                    _merge_online(
                        st["rp_max"], st["rp_sum"], rr, pt_max, pt_sum
                    )
                    mask_col = _col_positive_mask(
                        r0, r1, c0, c1, pos_rows_by_col
                    )
                    pc_max, pc_sum = _tile_positive_stats(T, mask_col, dim=0)
                    _merge_online(
                        st["cp_max"], st["cp_sum"], cc, pc_max, pc_sum
                    )
            except BaseException:
                # Wake the sibling so it can observe the abort; permits are
                # released by the lease's __exit__ regardless.
                abort.set()
                raise

    try:
        run_two_workers(worker, streams)
    except BaseException:
        abort.set()
        raise

    # Deterministic merge: worker 0's partial state first, then worker 1's.
    row_max, row_sum = _fresh_line_state(m, dt, device)
    col_max, col_sum = _fresh_line_state(n, dt, device)
    rp_max, rp_sum = _fresh_line_state(m, dt, device)
    cp_max, cp_sum = _fresh_line_state(n, dt, device)
    for st in partials:
        _merge_line_state(row_max, row_sum, st["row_max"], st["row_sum"])
        _merge_line_state(col_max, col_sum, st["col_max"], st["col_sum"])
        _merge_line_state(rp_max, rp_sum, st["rp_max"], st["rp_sum"])
        _merge_line_state(cp_max, cp_sum, st["cp_max"], st["cp_sum"])

    lse_row = row_max + torch.log(row_sum)
    lp_row = rp_max + torch.log(rp_sum)
    lse_col = col_max + torch.log(col_sum)
    lp_col = cp_max + torch.log(cp_sum)
    return lse_row, lp_row, lse_col, lp_col, len(tiles), budget


# --------------------------------------------------------------------------- #
# Parallel backward: per-worker gradient accumulation, then one sum
# --------------------------------------------------------------------------- #
def parallel_backward(
    P: torch.Tensor,
    Q: torch.Tensor,
    lse_row: torch.Tensor,
    lp_row: torch.Tensor,
    lse_col: torch.Tensor,
    lp_col: torch.Tensor,
    pos_cols_by_row: Sequence[Sequence[int]],
    pos_rows_by_col: Sequence[Sequence[int]],
    m: int,
    n: int,
    cap: int,
    grad_loss: torch.Tensor,
    control: ParallelControl | None = None,
) -> tuple[torch.Tensor, torch.Tensor, ScoreBudget]:
    """Two-worker replay of the custom analytic backward.

    Each worker accumulates into private ``grad_P/grad_Q`` buffers; the two
    are summed once after joining, which is the single gradient pair the
    towers use for their one joint SGD update.
    """
    control = control or ParallelControl()
    device = P.device
    tiles = control.resolve_tiles(m, n, cap)
    streams = split_tiles_round_robin(tiles)
    budget = ScoreBudget(cap)
    grads = [
        (torch.zeros_like(P), torch.zeros_like(Q)) for _ in range(2)
    ]
    inv_m, inv_n, half = 1.0 / m, 1.0 / n, 0.5
    abort = threading.Event()

    def worker(worker_id: int, my_tiles) -> None:
        gP, gQ = grads[worker_id]
        for r0, r1, c0, c1 in my_tiles:
            if abort.is_set():
                return
            control.maybe_fail(worker_id)
            rr = torch.arange(r0, r1, device=device)
            cc = torch.arange(c0, c1, device=device)
            k = (r1 - r0) * (c1 - c0)
            try:
                with budget.lease(k):
                    T = P[r0:r1] @ Q[c0:c1].t()
                    if control.on_retained is not None:
                        control.on_retained(worker_id, budget.live)
                    control.maybe_pause(worker_id, budget)

                    p_row = torch.exp(T - lse_row[rr].unsqueeze(1))
                    p_col = torch.exp(T - lse_col[cc].unsqueeze(0))
                    mask_row = _row_positive_mask(
                        r0, r1, c0, c1, pos_cols_by_row
                    )
                    q_row = mask_row.to(T.dtype) * torch.exp(
                        T - lp_row[rr].unsqueeze(1)
                    )
                    mask_col = _col_positive_mask(
                        r0, r1, c0, c1, pos_rows_by_col
                    )
                    q_col = mask_col.to(T.dtype) * torch.exp(
                        T - lp_col[cc].unsqueeze(0)
                    )
                    G_t = grad_loss * half * (
                        inv_m * (p_row - q_row) + inv_n * (p_col - q_col)
                    )
                    gP[r0:r1] += G_t @ Q[c0:c1]
                    gQ[c0:c1] += G_t.t() @ P[r0:r1]
            except BaseException:
                abort.set()
                raise

    try:
        run_two_workers(worker, streams)
    except BaseException:
        abort.set()
        raise

    grad_P = grads[0][0] + grads[1][0]
    grad_Q = grads[0][1] + grads[1][1]
    return grad_P, grad_Q, budget
