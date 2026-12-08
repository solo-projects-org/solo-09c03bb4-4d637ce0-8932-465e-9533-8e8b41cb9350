#!/usr/bin/env python3
"""Two-worker alignment check against a CPU float64 full-batch reference.

Using the in-repo cross-block sample
(``samples/cross_block_request.json``; 6 images x 8 texts, 16 same-number
positive pairs) and starting every call from the SAME fixed initial weights,
this script verifies that the optional two-worker parallel scoring path
(``"workers": 2``) reproduces an independent textbook full-batch PyTorch
implementation (one full M x N score matrix, plain softmax/log-sum-exp +
autograd, float64 on CPU):

  * both directional losses (image->text and text->image);
  * both tower parameter gradients;
  * the weights after the single joint SGD update;

all with maximum absolute difference <= 1e-6, for several ``score_cap``
values including cap=1 (forward and backward must still complete) and caps
smaller than one row.

It also checks that parallel and single-worker results agree and prints the
high-water marks of pairwise scores retained simultaneously across the two
workers (always <= score_cap).

Run:
    PYTHONPATH=. python scripts/parallel_align_check.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402

TOL = 1e-6
SAMPLE_PATH = ROOT / "samples" / "cross_block_request.json"
CAPS = [1, 2, 3, 4, 5, 8, 16, 48]


def load_sample() -> dict:
    data = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    data.pop("_comment", None)
    return data


def full_batch_reference(sample: dict, w_img: list, w_txt: list, lr: float):
    """Independent full-matrix CPU float64 reference, incl. SGD weights."""
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_txt, dtype=torch.float64, requires_grad=True)

    s = (x @ wi.t()) @ (y @ wt.t()).t()
    m, n = s.shape
    image_ids, text_ids = sample["image_ids"], sample["text_ids"]
    mask = torch.tensor(
        [[text_ids[j] == image_ids[i] for j in range(n)] for i in range(m)],
        dtype=torch.bool,
    )
    loss_i2t = (
        torch.logsumexp(s, dim=1)
        - torch.logsumexp(s.masked_fill(~mask, float("-inf")), dim=1)
    ).mean()
    loss_t2i = (
        torch.logsumexp(s, dim=0)
        - torch.logsumexp(s.masked_fill(~mask, float("-inf")), dim=0)
    ).mean()
    loss = 0.5 * (loss_i2t + loss_t2i)
    loss.backward()
    return {
        "loss": float(loss.item()),
        "loss_i2t": float(loss_i2t.item()),
        "loss_t2i": float(loss_t2i.item()),
        "image_grad": wi.grad.detach().clone(),
        "text_grad": wt.grad.detach().clone(),
        "image_weight_after": torch.tensor(w_img, dtype=torch.float64) - lr * wi.grad,
        "text_weight_after": torch.tensor(w_txt, dtype=torch.float64) - lr * wt.grad,
    }


def mdiff(a: list, b: torch.Tensor) -> float:
    return float((torch.tensor(a, dtype=torch.float64) - b).abs().max().item())


def main() -> int:
    sample = load_sample()
    client = TestClient(create_app())
    client.post("/v1/reset")
    init = client.get("/v1/initial-weights").json()
    w_img0, w_txt0 = init["weights"]["image_weight"], init["weights"]["text_weight"]

    lr = 0.05
    ref = full_batch_reference(sample, w_img0, w_txt0, lr)
    print(f"[full-batch reference] loss={ref['loss']:.12f} "
          f"i2t={ref['loss_i2t']:.12f} t2i={ref['loss_t2i']:.12f}")

    worst = {"loss": 0.0, "i2t": 0.0, "t2i": 0.0,
             "gimg": 0.0, "gtxt": 0.0, "wimg": 0.0, "wtxt": 0.0}
    failed = False

    header = (
        "cap  workers  tiles  d_loss      d_i2t       d_t2i      "
        "d_grad_img  d_grad_txt  d_w_img    d_w_txt    fwd_peak bwd_peak"
    )
    print("\n" + header)

    for workers in (1, 2):
        for cap in CAPS:
            client.post("/v1/reset")  # same starting weights every time
            body = copy.deepcopy(sample)
            body.update(score_cap=cap, workers=workers, learning_rate=lr)
            r = client.post("/v1/train/step", json=body)
            if r.status_code != 200:
                print(f"workers={workers} cap={cap} HTTP {r.status_code}: {r.text[:200]}")
                failed = True
                continue
            out = r.json()

            d_loss = abs(out["loss"] - ref["loss"])
            d_i2t = abs(out["loss_image_to_text"] - ref["loss_i2t"])
            d_t2i = abs(out["loss_text_to_image"] - ref["loss_t2i"])
            d_gi = mdiff(out["image_tower"]["weight_grad"], ref["image_grad"])
            d_gt = mdiff(out["text_tower"]["weight_grad"], ref["text_grad"])
            d_wi = mdiff(out["weights_after_update"]["image_weight"],
                         ref["image_weight_after"])
            d_wt = mdiff(out["weights_after_update"]["text_weight"],
                         ref["text_weight_after"])
            peak = out["live_score_budget"]

            for key, val in (
                ("loss", d_loss), ("i2t", d_i2t), ("t2i", d_t2i),
                ("gimg", d_gi), ("gtxt", d_gt), ("wimg", d_wi), ("wtxt", d_wt),
            ):
                worst[key] = max(worst[key], val)

            ok = max(d_loss, d_i2t, d_t2i, d_gi, d_gt, d_wi, d_wt) <= TOL
            assert peak["forward_peak_live_scores"] <= cap
            assert peak["backward_peak_live_scores"] <= cap
            failed |= not ok
            print(
                f"{cap:>3}  {workers:>7}  {out['tile_count']:>5}  "
                f"{d_loss:.2e}  {d_i2t:.2e}  {d_t2i:.2e}  "
                f"{d_gi:.2e}  {d_gt:.2e}  {d_wi:.2e}  {d_wt:.2e}  "
                f"{peak['forward_peak_live_scores']:>7}  {peak['backward_peak_live_scores']:>7}  "
                f"{'PASS' if ok else 'FAIL'}"
            )

    # cap=1 must complete forward AND backward in parallel mode.
    client.post("/v1/reset")
    body = copy.deepcopy(sample)
    body.update(score_cap=1, workers=2, learning_rate=0.0)
    out = client.post("/v1/train/step", json=body).json()
    assert out["tile_count"] == 48
    assert out["live_score_budget"]["forward_peak_live_scores"] == 1
    assert out["live_score_budget"]["backward_peak_live_scores"] == 1
    print("\n[cap=1 parallel] forward+backward completed with 48 unit tiles, "
          "peak live scores = 1 in both passes")

    # Parallel vs single-worker cross-check on every cap (lr=0, same weights).
    print("\n[parallel vs single-worker] cap   d_loss      d_grad_img  d_grad_txt")
    for cap in CAPS:
        client.post("/v1/reset")
        b1 = copy.deepcopy(sample); b1.update(score_cap=cap, workers=1, learning_rate=0.0)
        b2 = copy.deepcopy(sample); b2.update(score_cap=cap, workers=2, learning_rate=0.0)
        o1 = client.post("/v1/train/step", json=b1).json()
        o2 = client.post("/v1/train/step", json=b2).json()
        dl = abs(o1["loss"] - o2["loss"])
        dg_i = mdiff(o1["image_tower"]["weight_grad"],
                     torch.tensor(o2["image_tower"]["weight_grad"], dtype=torch.float64))
        dg_t = mdiff(o1["text_tower"]["weight_grad"],
                     torch.tensor(o2["text_tower"]["weight_grad"], dtype=torch.float64))
        assert max(dl, dg_i, dg_t) < 1e-12
        print(f"  cap={cap:>3} {dl:.2e}  {dg_i:.2e}  {dg_t:.2e}")

    print(f"\n=== worst max abs diff over both modes and all caps "
          f"(threshold {TOL:g}) ===")
    for key in ("loss", "i2t", "t2i", "gimg", "gtxt", "wimg", "wtxt"):
        print(f"  {key:>5}: {worst[key]:.3e} -> "
              f"{'PASS' if worst[key] <= TOL else 'FAIL'}")

    print("\nPARALLEL ALIGNMENT RESULT:",
          "ALL CHECKS PASSED" if not failed else "FAILURES PRESENT")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
