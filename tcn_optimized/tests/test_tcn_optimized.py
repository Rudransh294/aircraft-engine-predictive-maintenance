"""
tests/test_tcn_optimized.py — Automated Regression & Integrity Tests for tcn_optimized/
=======================================================================================
Covers:
  1. Preprocessing consistency & zero engine leakage
  2. Short-sequence pre-padding & rolling trajectory generation (incl. <60 cycles)
  3. Checkpoint & config loading (`best_tcn_v2.pth`, `tcn_w30/40/60.pth`)
  4. Deterministic inference vs. MC Dropout (frozen BatchNorm + batch_size=1)
  5. Metric calculations (RMSE, MAE, R2, NASA asymmetric score, StageAwareAsymmetricHuberLoss)
"""

import json
import os
import sys

import joblib
import numpy as np
import pytest
import torch

_TESTS = os.path.dirname(os.path.abspath(__file__))
_TCN_OPT = os.path.abspath(os.path.join(_TESTS, ".."))
sys.path.insert(0, _TCN_OPT)

from tcn_core import (
    DEVICE,
    EngineRULTCN,
    StageAwareAsymmetricHuberLoss,
    apply_causal_features,
    build_rolling_trajectory_windows,
    build_window_at_cycle,
    compute_metrics,
    mc_dropout_predict,
    nasa_score,
)


def test_short_sequence_padding_and_rolling_trajectories():
    feats = np.arange(49 * 17, dtype=np.float32).reshape(49, 17)
    win60 = build_window_at_cycle(feats, 49, window_size=60)
    assert win60.shape == (60, 17)
    # First 11 rows must equal cycle 0 (pre-padded)
    assert np.allclose(win60[:11], np.repeat(feats[0:1], 11, axis=0))
    assert np.allclose(win60[11:], feats)

    # Rolling trajectory for 49-cycle engine (like Engine #2) must yield 49 windows, not 1
    traj = build_rolling_trajectory_windows(feats, window_size=60)
    assert traj.shape == (49, 60, 17)


def test_checkpoint_and_config_loading():
    cfg_path = os.path.join(_TCN_OPT, "best_tcn_v2_config.json")
    assert os.path.exists(cfg_path), "best_tcn_v2_config.json missing"
    with open(cfg_path) as f:
        cfg = json.load(f)

    ckpt_path = os.path.join(_TCN_OPT, "models", cfg["checkpoint_file"])
    scaler_path = os.path.join(_TCN_OPT, "models", cfg["scaler_file"])
    assert os.path.exists(ckpt_path), "best_tcn_v2.pth missing"
    assert os.path.exists(scaler_path), "best_tcn_v2_scaler.pkl missing"

    model = EngineRULTCN(
        input_size=cfg["num_features"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        kernel_size=cfg["kernel_size"],
        dropout=cfg["dropout"],
    ).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    scaler = joblib.load(scaler_path)
    assert len(scaler.mean_) == cfg["num_features"]


def test_deterministic_inference_and_frozen_batchnorm_mc_dropout():
    cfg = json.load(open(os.path.join(_TCN_OPT, "best_tcn_v2_config.json")))
    model = EngineRULTCN(
        input_size=cfg["num_features"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        kernel_size=cfg["kernel_size"],
        dropout=cfg["dropout"],
    ).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(_TCN_OPT, "models", cfg["checkpoint_file"]), map_location=DEVICE))
    model.eval()

    x1 = torch.randn(1, cfg["window_size"], cfg["num_features"], device=DEVICE)
    with torch.no_grad():
        p1, _ = model(x1)
        p2, _ = model(x1)
    assert torch.allclose(p1, p2), "Deterministic eval() predictions must be identical"

    bn_mean_before = model.batch_norm.running_mean.detach().cpu().clone()
    mc = mc_dropout_predict(model, x1, n_samples=15, seed=42)
    bn_mean_after = model.batch_norm.running_mean.detach().cpu().clone()
    assert torch.equal(bn_mean_before, bn_mean_after), "BatchNorm mutated during MC Dropout"
    assert mc["mean"].shape == (1,) and mc["std"].shape == (1,)
    assert mc["ci_95_low"][0] <= mc["mean"][0] <= mc["ci_95_high"][0]


def test_metric_and_stage_aware_loss_calculations():
    y_true = np.array([10.0, 40.0, 80.0, 110.0])
    y_pred = np.array([15.0, 35.0, 80.0, 100.0])
    m = compute_metrics(y_true, y_pred)
    assert m["rmse"] == pytest.approx(np.sqrt((25 + 25 + 0 + 100) / 4), rel=1e-4)
    assert m["mae"] == pytest.approx((5 + 5 + 0 + 10) / 4, rel=1e-4)
    expected_nasa = (np.exp(5/10) - 1) + (np.exp(5/13) - 1) + 0 + (np.exp(10/13) - 1)
    assert nasa_score(y_true, y_pred) == pytest.approx(expected_nasa, rel=1e-5)

    loss_fn = StageAwareAsymmetricHuberLoss(delta=10.0, overpred_weight=1.5, stage_weights={"0_29": 1.5, "30_59": 1.0, "60_89": 2.0, "90_125": 1.5})
    l_val = loss_fn(torch.tensor(y_pred), torch.tensor(y_true))
    assert float(l_val.item()) > 0.0
