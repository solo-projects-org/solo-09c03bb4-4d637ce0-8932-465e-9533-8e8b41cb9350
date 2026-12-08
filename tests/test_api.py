"""End-to-end API tests using FastAPI's TestClient (real routing + state)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from app.main import create_app
from app.parallel import ParallelControl
from app.tower import ParallelStepError

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = json.loads((ROOT / "samples" / "cross_block_request.json").read_text())
MISSING = json.loads((ROOT / "samples" / "missing_positive_request.json").read_text())
SAMPLE.pop("_comment", None)
MISSING.pop("_comment", None)

TOL = 1e-6


@pytest.fixture()
def client():
    app = create_app()
    c = TestClient(app)
    c.post("/v1/reset")
    yield c
    c.post("/v1/reset")


def _reference(sample, w_img, w_txt):
    x = torch.tensor(sample["image_features"], dtype=torch.float64)
    y = torch.tensor(sample["text_features"], dtype=torch.float64)
    wi = torch.tensor(w_img, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_txt, dtype=torch.float64, requires_grad=True)
    s = (x @ wi.t()) @ (y @ wt.t()).t()
    m, n = s.shape
    mask = torch.tensor(
        [[sample["text_ids"][j] == sample["image_ids"][i] for j in range(n)]
         for i in range(m)],
        dtype=torch.bool,
    )
    li = (torch.logsumexp(s, 1) - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 1)).mean()
    lt = (torch.logsumexp(s, 0) - torch.logsumexp(s.masked_fill(~mask, float("-inf")), 0)).mean()
    loss = 0.5 * (li + lt)
    loss.backward()
    return float(loss), wi.grad, wt.grad


def test_health_config_and_initial_weights(client):
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"
    cfg = client.get("/v1/config").json()
    assert cfg["dtype"] == "float64" and cfg["device"] == "cpu"
    assert cfg["image_feature_dim"] == 6 and cfg["text_feature_dim"] == 5
    iw = client.get("/v1/initial-weights").json()["weights"]
    assert len(iw["image_weight"]) == 4 and len(iw["image_weight"][0]) == 6
    assert len(iw["text_weight"]) == 4 and len(iw["text_weight"][0]) == 5


@pytest.mark.parametrize("cap", [1, 2, 3, 8, 48])
def test_api_loss_and_grads_match_full_batch(client, cap):
    w0 = client.get("/v1/initial-weights").json()["weights"]
    ref_loss, ref_gi, ref_gt = _reference(SAMPLE, w0["image_weight"], w0["text_weight"])

    body = copy.deepcopy(SAMPLE)
    body["score_cap"] = cap
    body["learning_rate"] = 0.0
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["ok"] is True
    assert out["score_cap"] == cap
    assert out["tile_count"] >= 1
    assert abs(out["loss"] - ref_loss) <= TOL
    gi = torch.tensor(out["image_tower"]["weight_grad"], dtype=torch.float64)
    gt = torch.tensor(out["text_tower"]["weight_grad"], dtype=torch.float64)
    assert (gi - ref_gi).abs().max().item() <= TOL
    assert (gt - ref_gt).abs().max().item() <= TOL
    assert out["image_tower"]["weight_shape"] == [4, 6]
    assert out["text_tower"]["weight_shape"] == [4, 5]
    # lr=0 must not move the weights.
    state = client.get("/v1/state").json()["weights"]
    assert state["image_weight"] == w0["image_weight"]
    assert state["text_weight"] == w0["text_weight"]


def test_missing_positive_rejects_and_rolls_back(client):
    before = client.get("/v1/state").json()["weights"]
    r = client.post("/v1/train/step", json=MISSING)
    assert r.status_code == 422, r.text
    err = r.json()["error"]
    assert err["code"] == "MISSING_POSITIVE"
    sides = {(d["side"], d["artifact_id"]) for d in err["details"]}
    assert ("image", "ART-ORPHAN-IMAGE") in sides
    assert ("text", "ART-ORPHAN-TEXT") in sides

    after = client.get("/v1/state").json()["weights"]
    assert after["image_weight"] == before["image_weight"]
    assert after["text_weight"] == before["text_weight"]
    assert client.get("/v1/state").json()["step_count"] == 0

    # The next valid step still trains from the original fixed weights and
    # matches the full-batch reference built from the initial matrices.
    w0 = client.get("/v1/initial-weights").json()["weights"]
    ref_loss, ref_gi, ref_gt = _reference(SAMPLE, w0["image_weight"], w0["text_weight"])
    body = copy.deepcopy(SAMPLE)
    body["score_cap"] = 2
    body["learning_rate"] = 0.0
    out = client.post("/v1/train/step", json=body).json()
    assert abs(out["loss"] - ref_loss) <= TOL
    assert (torch.tensor(out["image_tower"]["weight_grad"]) - ref_gi).abs().max() <= TOL
    assert (torch.tensor(out["text_tower"]["weight_grad"]) - ref_gt).abs().max() <= TOL


def test_text_side_missing_positive_rolls_back(client):
    before = client.get("/v1/state").json()["weights"]
    body = copy.deepcopy(SAMPLE)
    body["text_ids"][0] = "ART-UNSEEN"  # no image uses this id
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "MISSING_POSITIVE"
    after = client.get("/v1/state").json()["weights"]
    assert after == before


def test_successful_step_applies_joint_sgd_and_advances_state(client):
    w0 = client.get("/v1/initial-weights").json()["weights"]
    lr = 0.1
    body = copy.deepcopy(SAMPLE)
    body["score_cap"] = 2
    body["learning_rate"] = lr
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["sgd_applied"] is True and out["step"] == 1
    gi = torch.tensor(out["image_tower"]["weight_grad"], dtype=torch.float64)
    gt = torch.tensor(out["text_tower"]["weight_grad"], dtype=torch.float64)
    wi0 = torch.tensor(w0["image_weight"], dtype=torch.float64)
    wt0 = torch.tensor(w0["text_weight"], dtype=torch.float64)
    assert (torch.tensor(out["weights_after_update"]["image_weight"], dtype=torch.float64)
            - (wi0 - lr * gi)).abs().max() < 1e-12
    assert (torch.tensor(out["weights_after_update"]["text_weight"], dtype=torch.float64)
            - (wt0 - lr * gt)).abs().max() < 1e-12

    state = client.get("/v1/state").json()
    assert state["step_count"] == 1
    assert state["weights"]["image_weight"] == out["weights_after_update"]["image_weight"]
    # Weights really moved.
    assert (torch.tensor(state["weights"]["image_weight"], dtype=torch.float64) - wi0).abs().max() > 1e-4

    # A second step is stateful: step counter advances and gradients are taken
    # at the updated weights (loss differs from the initial-weight loss).
    body2 = copy.deepcopy(SAMPLE)
    body2["score_cap"] = 2
    body2["learning_rate"] = 0.0
    out2 = client.post("/v1/train/step", json=body2).json()
    assert out2["step"] == 2
    assert abs(out2["loss"] - out["loss"]) > 1e-6


def test_numeric_artifact_ids_are_normalized(client):
    body = copy.deepcopy(SAMPLE)
    body["image_ids"] = [1001, 1001, 1002, 1002, 1003, 1003]
    body["text_ids"] = [1001, 1001, 1001, 1002, 1002, 1003, 1003, 1003]
    body["score_cap"] = 2
    body["learning_rate"] = 0.0
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["batch"]["positive_pair_count"] == 16
    # Numeric ids with one orphan must surface the normalized string id.
    bad = copy.deepcopy(body)
    bad["image_ids"][0] = 9999
    rb = client.post("/v1/train/step", json=bad)
    assert rb.status_code == 422
    codes = {(d["side"], d["artifact_id"]) for d in rb.json()["error"]["details"]}
    assert ("image", "9999") in codes


def test_validation_errors(client):
    bad_cap = copy.deepcopy(SAMPLE)
    bad_cap["score_cap"] = 0
    assert client.post("/v1/train/step", json=bad_cap).status_code == 422

    bad_len = copy.deepcopy(SAMPLE)
    bad_len["image_ids"].pop()
    assert client.post("/v1/train/step", json=bad_len).status_code == 422

    bad_width = copy.deepcopy(SAMPLE)
    # Every image row must share the same wrong width so the request passes
    # the schema's internal consistency check and reaches the tower dim check.
    bad_width["image_features"] = [row[:-1] for row in bad_width["image_features"]]
    r = client.post("/v1/train/step", json=bad_width)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "FEATURE_DIM_MISMATCH"

    empty = copy.deepcopy(SAMPLE)
    empty["image_features"] = []
    empty["image_ids"] = []
    assert client.post("/v1/train/step", json=empty).status_code == 422


def test_reset_restores_fixed_weights(client):
    body = copy.deepcopy(SAMPLE)
    body["learning_rate"] = 0.5
    client.post("/v1/train/step", json=body)
    assert client.get("/v1/state").json()["step_count"] == 1
    r = client.post("/v1/reset")
    assert r.status_code == 200
    state = client.get("/v1/state").json()
    assert state["step_count"] == 0
    initial = client.get("/v1/initial-weights").json()["weights"]
    assert state["weights"] == initial


# --------------------------------------------------------------------------- #
# Optional two-worker parallel scoring
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cap", [1, 2, 3, 8, 48])
def test_parallel_workers_match_full_batch_and_sequential(client, cap):
    w0 = client.get("/v1/initial-weights").json()["weights"]
    ref_loss, ref_gi, ref_gt = _reference(SAMPLE, w0["image_weight"], w0["text_weight"])

    seq_body = copy.deepcopy(SAMPLE)
    seq_body.update(score_cap=cap, workers=1, learning_rate=0.0)
    par_body = copy.deepcopy(SAMPLE)
    par_body.update(score_cap=cap, workers=2, learning_rate=0.0)

    r_seq = client.post("/v1/train/step", json=seq_body)
    r_par = client.post("/v1/train/step", json=par_body)
    assert r_seq.status_code == 200 and r_par.status_code == 200
    seq, par = r_seq.json(), r_par.json()

    assert par["workers"] == 2
    budget = par["live_score_budget"]
    assert budget["cap"] == cap and budget["workers"] == 2
    assert budget["forward_peak_live_scores"] <= cap
    assert budget["backward_peak_live_scores"] <= cap
    assert par["tile_count"] == seq["tile_count"]

    # Whole-batch reference (positives split across the two workers).
    assert abs(par["loss"] - ref_loss) <= TOL
    gi = torch.tensor(par["image_tower"]["weight_grad"], dtype=torch.float64)
    gt = torch.tensor(par["text_tower"]["weight_grad"], dtype=torch.float64)
    assert (gi - ref_gi).abs().max() <= TOL
    assert (gt - ref_gt).abs().max() <= TOL

    # Both modes must agree to float64 rounding.
    assert abs(par["loss"] - seq["loss"]) <= 1e-12
    assert (
        torch.tensor(par["image_tower"]["weight_grad"], dtype=torch.float64)
        - torch.tensor(seq["image_tower"]["weight_grad"], dtype=torch.float64)
    ).abs().max() <= 1e-12
    assert (
        torch.tensor(par["text_tower"]["weight_grad"], dtype=torch.float64)
        - torch.tensor(seq["text_tower"]["weight_grad"], dtype=torch.float64)
    ).abs().max() <= 1e-12

    # lr=0 keeps the fixed weights in either mode.
    state = client.get("/v1/state").json()["weights"]
    assert state == w0


def test_parallel_cap_one_completes_forward_and_backward(client):
    body = copy.deepcopy(SAMPLE)
    body.update(score_cap=1, workers=2, learning_rate=0.0)
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["tile_count"] == 48
    assert out["live_score_budget"]["forward_peak_live_scores"] == 1
    assert out["live_score_budget"]["backward_peak_live_scores"] == 1
    assert len(out["image_tower"]["weight_grad"]) == 4
    assert len(out["text_tower"]["weight_grad"]) == 4


def test_parallel_step_applies_one_joint_sgd(client):
    w0 = client.get("/v1/initial-weights").json()["weights"]
    lr = 0.11
    body = copy.deepcopy(SAMPLE)
    body.update(score_cap=3, workers=2, learning_rate=lr)
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["sgd_applied"] is True and out["step"] == 1

    # Exactly one SGD update, matching the single-worker formula up to
    # float64 last-ULP reordering of the tile merges.
    body_seq = copy.deepcopy(SAMPLE)
    body_seq.update(score_cap=3, workers=1, learning_rate=lr)
    client.post("/v1/reset")
    seq = client.post("/v1/train/step", json=body_seq).json()
    assert (
        torch.tensor(out["weights_after_update"]["image_weight"], dtype=torch.float64)
        - torch.tensor(seq["weights_after_update"]["image_weight"], dtype=torch.float64)
    ).abs().max() < 1e-15
    assert (
        torch.tensor(out["weights_after_update"]["text_weight"], dtype=torch.float64)
        - torch.tensor(seq["weights_after_update"]["text_weight"], dtype=torch.float64)
    ).abs().max() < 1e-15

    gi = torch.tensor(out["image_tower"]["weight_grad"], dtype=torch.float64)
    gt = torch.tensor(out["text_tower"]["weight_grad"], dtype=torch.float64)
    wi0 = torch.tensor(w0["image_weight"], dtype=torch.float64)
    wt0 = torch.tensor(w0["text_weight"], dtype=torch.float64)
    assert (
        torch.tensor(out["weights_after_update"]["image_weight"], dtype=torch.float64)
        - (wi0 - lr * gi)
    ).abs().max() < 1e-12
    assert (
        torch.tensor(out["weights_after_update"]["text_weight"], dtype=torch.float64)
        - (wt0 - lr * gt)
    ).abs().max() < 1e-12
    assert client.get("/v1/state").json()["step_count"] == 1


def test_parallel_worker_failure_rolls_back_whole_step(client):
    # Inject a failing worker through the process-wide training state; the
    # HTTP layer must translate it into a rejected step with untouched
    # weights and step counter (whole-step rollback).
    from app.main import state as global_state

    before = client.get("/v1/state").json()
    control = ParallelControl(fail_worker=lambda wid: wid == 0)
    body = copy.deepcopy(SAMPLE)
    body.update(score_cap=3, workers=2, learning_rate=0.05)
    with pytest.raises(ParallelStepError):
        global_state.train_step(
            image_features=body["image_features"],
            image_ids=body["image_ids"],
            text_features=body["text_features"],
            text_ids=body["text_ids"],
            score_cap=3,
            learning_rate=0.05,
            workers=2,
            control=control,
        )
    after = client.get("/v1/state").json()
    assert after["weights"] == before["weights"]
    assert after["step_count"] == before["step_count"]

    # The next valid parallel step still trains from the original weights.
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["step"] == 1


def test_workers_field_validation(client):
    bad = copy.deepcopy(SAMPLE)
    bad["workers"] = 3
    assert client.post("/v1/train/step", json=bad).status_code == 422
    bad["workers"] = 0
    assert client.post("/v1/train/step", json=bad).status_code == 422
    # Default stays single-path when the field is omitted.
    ok = copy.deepcopy(SAMPLE)
    ok["learning_rate"] = 0.0
    r = client.post("/v1/train/step", json=ok)
    assert r.status_code == 200 and r.json()["workers"] == 1


def test_parallel_failure_maps_to_http_500_with_rollback(client, monkeypatch):
    from app.main import state as global_state

    before = client.get("/v1/state").json()

    def boom(*args, **kwargs):
        raise ParallelStepError("simulated worker failure")

    monkeypatch.setattr(global_state, "train_step", boom)
    body = copy.deepcopy(SAMPLE)
    body.update(workers=2, score_cap=3)
    r = client.post("/v1/train/step", json=body)
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "PARALLEL_WORKER_FAILED"
    monkeypatch.undo()

    # State untouched and the service keeps serving valid steps afterwards.
    after = client.get("/v1/state").json()
    assert after["weights"] == before["weights"]
    assert after["step_count"] == before["step_count"]
    body["learning_rate"] = 0.0
    ok = client.post("/v1/train/step", json=body)
    assert ok.status_code == 200 and ok.json()["workers"] == 2
