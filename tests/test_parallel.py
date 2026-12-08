"""Tests for the optional two-worker parallel scoring path.

Covers:
  * the shared global :class:`ScoreBudget` (combined cap, blocking, peak);
  * round-robin tile splitting (disjoint partition, positives on both
    workers, so normalisation must stay whole-batch);
  * numerical equality of the two-worker kernel with an independent
    full-matrix float64 reference (tight tolerance) and with the
    single-worker kernel;
  * the required Python fixture: cap=3, one worker paused while retaining
    exactly one score, the other worker still scores (and finishes first),
    with the combined live-score count never exceeding 3;
  * whole-step rollback when a worker raises (threads joined, budget
    released) and tile-override validation.
"""

from __future__ import annotations

import threading
import time

import pytest
import torch

from app.chunked_loss import (
    ChunkedBidirLoss,
    build_positive_index_lists,
    iter_tiles,
)
from app.parallel import (
    ParallelControl,
    ParallelWorkerError,
    ScoreBudget,
    split_tiles_round_robin,
)

torch.manual_seed(20241208)


def _ids(m: int, n: int, n_artifacts: int = 3):
    k = max(1, min(n_artifacts, m, n))
    labels = [f"A{a}" for a in range(k)]
    image_ids = [labels[i % k] for i in range(m)]
    text_ids = [labels[j % k] for j in range(n)]
    return image_ids, text_ids


def _full_reference(P, Q, pos_txt, m, n):
    P2 = P.detach().clone().requires_grad_(True)
    Q2 = Q.detach().clone().requires_grad_(True)
    S = P2 @ Q2.t()
    mask = torch.zeros((m, n), dtype=torch.bool)
    for i, js in enumerate(pos_txt):
        for j in js:
            mask[i, j] = True
    l_i2t = (
        torch.logsumexp(S, dim=1)
        - torch.logsumexp(S.masked_fill(~mask, float("-inf")), dim=1)
    ).mean()
    l_t2i = (
        torch.logsumexp(S, dim=0)
        - torch.logsumexp(S.masked_fill(~mask, float("-inf")), dim=0)
    ).mean()
    loss = 0.5 * (l_i2t + l_t2i)
    loss.backward()
    return float(loss.item()), P2.grad.detach(), Q2.grad.detach()


def _parallel_step(P, Q, pos_txt, pos_img, m, n, cap, control=None):
    stats: dict = {}
    Pp = P.detach().clone().requires_grad_(True)
    Qp = Q.detach().clone().requires_grad_(True)
    loss_out, _, _ = ChunkedBidirLoss.apply(
        Pp, Qp, pos_txt, pos_img, m, n, cap, 2, stats, control
    )
    loss_out.backward()
    return float(loss_out.item()), Pp.grad.detach(), Qp.grad.detach(), stats


def _sequential_step(P, Q, pos_txt, pos_img, m, n, cap):
    stats: dict = {}
    Pp = P.detach().clone().requires_grad_(True)
    Qp = Q.detach().clone().requires_grad_(True)
    loss_out, _, _ = ChunkedBidirLoss.apply(
        Pp, Qp, pos_txt, pos_img, m, n, cap, 1, stats, None
    )
    loss_out.backward()
    return float(loss_out.item()), Pp.grad.detach(), Qp.grad.detach(), stats


# --------------------------------------------------------------------------- #
# ScoreBudget
# --------------------------------------------------------------------------- #
def test_score_budget_blocks_and_tracks_peak():
    b = ScoreBudget(3)
    assert b.cap == 3 and b.live == 0 and b.peak == 0
    b.acquire(2)
    assert b.live == 2 and b.peak == 2
    b.acquire(1)
    assert b.live == 3 and b.peak == 3

    progressed = threading.Event()

    def waiter():
        b.acquire(2)  # only 0 free -> must block until a release happens
        progressed.set()
        b.release(2)

    t = threading.Thread(target=waiter)
    t.start()
    assert not progressed.wait(0.2)
    b.release(1)  # 1 free: still not enough for 2
    assert not progressed.wait(0.2)
    b.release(2)  # now 3 free
    assert progressed.wait(2.0)
    t.join()
    assert b.live == 0


def test_score_budget_rejects_oversized_acquire():
    b = ScoreBudget(2)
    with pytest.raises(RuntimeError):
        b.acquire(3)
    with pytest.raises(RuntimeError):
        b.release(1)  # releasing more than held


# --------------------------------------------------------------------------- #
# Tile splitting
# --------------------------------------------------------------------------- #
def test_tile_split_is_a_disjoint_partition():
    m, n, cap = 6, 8, 3
    tiles = list(iter_tiles(m, n, cap))
    s0, s1 = split_tiles_round_robin(tiles)
    assert len(s0) + len(s1) == len(tiles)
    assert set(s0).isdisjoint(set(s1))
    coverage = torch.zeros((m, n), dtype=torch.int64)
    for r0, r1, c0, c1 in s0 + s1:
        coverage[r0:r1, c0:c1] += 1
    assert (coverage == 1).all()


def test_positives_are_split_across_workers():
    # With the cross-block sample layout every artifact's positives must show
    # up in BOTH worker streams, otherwise whole-batch normalisation would be
    # untested.  Unit tiles make the split maximally fine-grained.
    image_ids = ["A", "A", "B", "B", "C", "C"]
    text_ids = ["A", "A", "A", "B", "B", "C", "C", "C"]
    pos_txt, _, missing = build_positive_index_lists(image_ids, text_ids)
    assert not missing
    tiles = list(iter_tiles(6, 8, 1))
    s0, s1 = split_tiles_round_robin(tiles)

    def positive_pairs(stream):
        pairs = set()
        for r0, r1, c0, c1 in stream:
            for i in range(r0, r1):
                for j in range(c0, c1):
                    if j in pos_txt[i]:
                        pairs.add((i, j))
        return pairs

    p0, p1 = positive_pairs(s0), positive_pairs(s1)
    all_pos = {(i, j) for i, js in enumerate(pos_txt) for j in js}
    assert p0 | p1 == all_pos and p0.isdisjoint(p1)
    # Every artifact has at least one positive pair on each worker.
    for artifact in ("A", "B", "C"):
        rows = [i for i, iid in enumerate(image_ids) if iid == artifact]
        cols = [j for j, tid in enumerate(text_ids) if tid == artifact]
        art_pairs = {(i, j) for i in rows for j in cols}
        assert art_pairs & p0 and art_pairs & p1


# --------------------------------------------------------------------------- #
# Numerical correctness of the two-worker kernel
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("m,n,d", [(2, 3, 4), (6, 8, 4), (10, 12, 5), (7, 5, 3)])
@pytest.mark.parametrize("cap", [1, 2, 3, 5, 13, 1000])
def test_parallel_kernel_matches_full_batch(m, n, d, cap):
    image_ids, text_ids = _ids(m, n)
    pos_txt, pos_img, missing = build_positive_index_lists(image_ids, text_ids)
    assert not missing
    P = torch.randn(m, d, dtype=torch.float64) * 0.3
    Q = torch.randn(n, d, dtype=torch.float64) * 0.3

    loss, gP, gQ, stats = _parallel_step(P, Q, pos_txt, pos_img, m, n, cap)
    ref_loss, ref_gp, ref_gq = _full_reference(P, Q, pos_txt, m, n)

    assert abs(loss - ref_loss) <= 1e-6
    assert (gP - ref_gp).abs().max() <= 1e-6
    assert (gQ - ref_gq).abs().max() <= 1e-6
    # float64 tight agreement
    assert abs(loss - ref_loss) < 1e-10
    assert (gP - ref_gp).abs().max() < 1e-10
    assert (gQ - ref_gq).abs().max() < 1e-10
    assert stats["forward_peak_live_scores"] <= cap
    assert stats["backward_peak_live_scores"] <= cap


def test_parallel_and_sequential_agree_including_cap_one():
    m, n, d = 12, 10, 6
    image_ids, text_ids = _ids(m, n, n_artifacts=4)
    pos_txt, pos_img, missing = build_positive_index_lists(image_ids, text_ids)
    assert not missing
    P = torch.randn(m, d, dtype=torch.float64)
    Q = torch.randn(n, d, dtype=torch.float64)
    for cap in (1, 2, 7, 200):
        l1, p1, q1, s1 = _sequential_step(P, Q, pos_txt, pos_img, m, n, cap)
        l2, p2, q2, s2 = _parallel_step(P, Q, pos_txt, pos_img, m, n, cap)
        assert abs(l1 - l2) <= 1e-12, (cap, l1, l2)
        assert (p1 - p2).abs().max() <= 1e-12
        assert (q1 - q2).abs().max() <= 1e-12
        assert s1["forward_peak_live_scores"] <= cap
        assert s2["forward_peak_live_scores"] <= cap


# --------------------------------------------------------------------------- #
# The required pause fixture (cap=3, one retained score, other worker first)
# --------------------------------------------------------------------------- #
def test_paused_worker_holding_one_score_lets_other_worker_score_first():
    m, n, d, cap = 6, 8, 4, 3
    image_ids, text_ids = _ids(m, n)
    pos_txt, pos_img, missing = build_positive_index_lists(image_ids, text_ids)
    assert not missing
    P = torch.randn(m, d, dtype=torch.float64)
    Q = torch.randn(n, d, dtype=torch.float64)

    # Unit tiles: a retained tile is exactly one pairwise score, while the
    # shared budget stays at the requested score_cap=3.
    unit_tiles = list(iter_tiles(m, n, 1))
    assert len(unit_tiles) == m * n
    stream0, stream1 = split_tiles_round_robin(unit_tiles)

    release = threading.Event()
    retained: list[tuple[int, int]] = []
    retained_lock = threading.Lock()

    control = ParallelControl(
        pause_after_scores={0: release},
        on_retained=lambda wid, live: retained.append((wid, live)),
        tile_override=unit_tiles,
    )
    paused = control.paused_events.setdefault(0, threading.Event())

    outcome = {}

    def runner():
        outcome["value"] = _parallel_step(
            P, Q, pos_txt, pos_img, m, n, cap, control
        )

    th = threading.Thread(target=runner)
    th.start()
    try:
        assert paused.wait(5.0), "worker 0 never reached its pause point"
        # Worker 0 is now blocked inside its first tile's lease: it retains
        # exactly one score and keeps counting against the shared budget.
        deadline = time.monotonic() + 10.0
        # Worker 1 must keep scoring and finish its ENTIRE stream while
        # worker 0 stays paused at one retained score.
        while time.monotonic() < deadline:
            with retained_lock:
                w1_done = sum(1 for wid, _ in retained if wid == 1)
                w0_done = sum(1 for wid, _ in retained if wid == 0)
                max_live = max((live for _, live in retained), default=0)
            assert w0_done == 1, "paused worker 0 must not start another tile"
            assert max_live <= cap, "combined retained scores exceed score_cap"
            if w1_done == len(stream1):
                break
            time.sleep(0.01)
        assert w1_done == len(stream1), (
            f"worker 1 only completed {w1_done}/{len(stream1)} tiles "
            "while worker 0 was paused holding one score"
        )
        # With one permit permanently held by worker 0, worker 1 could hold
        # at most cap-1 = 2 scores itself.
        w1_live = [live for wid, live in retained if wid == 1]
        assert max(w1_live) <= cap - 1
    finally:
        release.set()
        th.join(10.0)
    assert not th.is_alive()

    loss, gP, gQ, stats = outcome["value"]
    assert stats["forward_peak_live_scores"] <= cap
    assert stats["backward_peak_live_scores"] <= cap
    # The pause changes nothing numerically: still matches the full reference.
    ref_loss, ref_gp, ref_gq = _full_reference(P, Q, pos_txt, m, n)
    assert abs(loss - ref_loss) < 1e-10
    assert (gP - ref_gp).abs().max() < 1e-10
    assert (gQ - ref_gq).abs().max() < 1e-10


# --------------------------------------------------------------------------- #
# Worker failure -> exception, joined threads, released budget
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("failing_worker", [0, 1])
def test_worker_failure_raises_and_joins(failing_worker):
    m, n, d, cap = 4, 5, 3, 2
    image_ids, text_ids = _ids(m, n)
    pos_txt, pos_img, missing = build_positive_index_lists(image_ids, text_ids)
    assert not missing
    P = torch.randn(m, d, dtype=torch.float64, requires_grad=True)
    Q = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    control = ParallelControl(
        fail_worker=lambda wid: wid == failing_worker
    )
    with pytest.raises(ParallelWorkerError):
        ChunkedBidirLoss.apply(
            P, Q, pos_txt, pos_img, m, n, cap, 2, {}, control
        )
    # run_two_workers joins both threads before propagating the error.
    alive = [
        t.name
        for t in threading.enumerate()
        if t.name.startswith("score-worker-") and t.is_alive()
    ]
    assert not alive


def test_tile_override_validation():
    m, n, cap = 3, 3, 2
    control = ParallelControl(tile_override=[(0, 2, 0, 2), (2, 3, 0, 2)])
    with pytest.raises(ValueError):
        control.resolve_tiles(m, n, cap)  # does not cover the full matrix
    control2 = ParallelControl(tile_override=[(0, 3, 0, 3)])
    with pytest.raises(ValueError):
        control2.resolve_tiles(m, n, cap)  # 9 > cap
