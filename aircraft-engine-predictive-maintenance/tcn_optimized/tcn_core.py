import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.nn.utils import weight_norm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR = "/Users/rudranshsharma/Desktop/CMAPSSData"
SUBSET = "FD001"
RUL_CAP = 125

SETTINGS_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
RAW_COLUMNS = ["engine_id", "cycle"] + SETTINGS_COLS + SENSOR_COLS
ALL_RAW_FEATURES = SETTINGS_COLS + SENSOR_COLS

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


# ── TCN Architecture (WeightNorm + CausalConv1d + TemporalAttention) ──────────

class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = weight_norm(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=self.padding)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class TCNResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.skip = (
            weight_norm(nn.Conv1d(in_channels, out_channels, 1))
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.dropout(self.relu(self.conv1(x)))
        out = self.dropout(self.relu(self.conv2(out)))
        return self.relu(out + residual)


class TemporalAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Tanh(),
            nn.Linear(channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, T), optional mask: (B, T) bool where True = valid timestep
        x_t = x.transpose(1, 2)
        scores = self.attn(x_t).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), x_t).squeeze(1)
        return context, weights


class EngineRULTCN(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        self.dropout = dropout

        self.input_proj = weight_norm(nn.Conv1d(input_size, hidden_size, 1))
        layers = [
            TCNResidualBlock(hidden_size, hidden_size, kernel_size, 2 ** i, dropout)
            for i in range(num_layers)
        ]
        self.tcn = nn.Sequential(*layers)
        self.attention = TemporalAttention(hidden_size)
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.dropout_layer = nn.Dropout(dropout)
        self.head_rul = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU(),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                w = module.weight_v if hasattr(module, "weight_v") else module.weight
                nn.init.kaiming_normal_(w)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for layer in self.head_rul:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(x.transpose(1, 2))
        tcn_out = self.tcn(x)
        context, attn_weights = self.attention(tcn_out, mask=mask)
        context = self.dropout_layer(self.batch_norm(context))
        return self.head_rul(context), attn_weights

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def receptive_field(self) -> int:
        return 1 + 2 * (self.kernel_size - 1) * (2 ** self.num_layers - 1)


def mc_dropout_predict(model: nn.Module, x: torch.Tensor, n_samples: int = 50, seed: int = 42) -> Dict[str, np.ndarray]:
    """MC Dropout with BatchNorm frozen in eval() mode and only Dropout enabled."""
    cpu_state = torch.get_rng_state()
    if seed is not None:
        torch.manual_seed(seed)
    preds = []
    try:
        model.eval()
        for m in model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
                m.train()
        with torch.no_grad():
            for _ in range(n_samples):
                pr, _ = model(x)
                preds.append(pr.squeeze(-1).cpu().numpy())
    finally:
        model.eval()
        torch.set_rng_state(cpu_state)

    arr = np.stack(preds, axis=0)
    return {
        "mean": arr.mean(axis=0),
        "std": arr.std(axis=0),
        "ci_90_low": np.percentile(arr, 5.0, axis=0),
        "ci_90_high": np.percentile(arr, 95.0, axis=0),
        "ci_95_low": np.percentile(arr, 2.5, axis=0),
        "ci_95_high": np.percentile(arr, 97.5, axis=0),
    }


# ── Metrics ───────────────────────────────────────────────────────────────────

def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0).sum())


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    d = y_pred - y_true
    mse = float(np.mean(d ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(d)))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(d ** 2) / ss_tot) if ss_tot > 0 else 0.0
    ns = nasa_score(y_true, y_pred)
    nf_mask = y_true < 30.0
    nf_rmse = float(np.sqrt(np.mean(d[nf_mask] ** 2))) if nf_mask.sum() > 0 else 0.0
    return {
        "n_samples": int(len(y_true)),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "r2": round(r2, 4),
        "nasa_score": round(ns, 2),
        "nasa_per_100": round(ns * (100.0 / max(1, len(y_true))), 2),
        "near_failure_rmse": round(nf_rmse, 4),
        "mean_bias": round(float(np.mean(d)), 4),
        "overprediction_rate": round(float(np.mean(d > 0)), 4),
        "underprediction_rate": round(float(np.mean(d < 0)), 4),
        "severe_overpred_rate": round(float(np.mean(d > 20.0)), 4),
        "severe_overpred_gt20": int(np.sum(d > 20.0)),
        "max_abs_error": round(float(np.max(np.abs(d))), 4),
    }


# ── Phase 5: Degradation-Stage-Aware Asymmetric Huber Loss ────────────────────

DEFAULT_STAGE_WEIGHTS = {
    "0_29": 1.5,
    "30_59": 1.0,
    "60_89": 2.0,
    "90_125": 1.5,
}


class StageAwareAsymmetricHuberLoss(nn.Module):
    """
    L = mean(w_norm(y) * alpha(e) * Huber(e))
    where e = pred - true, alpha(e) = overpred_weight if e > 0 else 1.0,
    and w_norm(y) are normalized degradation-stage weights.
    """

    def __init__(
        self,
        delta: float = 10.0,
        overpred_weight: float = 1.0,
        stage_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.delta = float(delta)
        self.overpred_weight = float(overpred_weight)
        self.stage_weights = stage_weights

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        e = pred - target
        abs_e = torch.abs(e)
        huber = torch.where(
            abs_e <= self.delta,
            0.5 * (e ** 2),
            self.delta * (abs_e - 0.5 * self.delta),
        )
        alpha = torch.where(e > 0, self.overpred_weight, 1.0)
        if self.stage_weights is not None:
            w = torch.ones_like(target)
            w = torch.where(target < 30.0, self.stage_weights["0_29"], w)
            w = torch.where((target >= 30.0) & (target < 60.0), self.stage_weights["30_59"], w)
            w = torch.where((target >= 60.0) & (target < 90.0), self.stage_weights["60_89"], w)
            w = torch.where(target >= 90.0, self.stage_weights["90_125"], w)
            w = w / (w.mean() + 1e-8)
            return torch.mean(w * alpha * huber)
        return torch.mean(alpha * huber)


# ── Data Loading & Causal Feature Engineering ─────────────────────────────────

def load_raw_fd001(rul_cap: int = RUL_CAP) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    df_train = pd.read_csv(
        os.path.join(DATA_DIR, f"train_{SUBSET}.txt"),
        sep=r"\s+", header=None, names=RAW_COLUMNS, usecols=range(26),
    )
    df_test = pd.read_csv(
        os.path.join(DATA_DIR, f"test_{SUBSET}.txt"),
        sep=r"\s+", header=None, names=RAW_COLUMNS, usecols=range(26),
    )
    y_test_uncapped = pd.read_csv(
        os.path.join(DATA_DIR, f"RUL_{SUBSET}.txt"),
        sep=r"\s+", header=None,
    )[0].values.astype(np.float32)

    max_cycles = df_train.groupby("engine_id")["cycle"].transform("max")
    df_train["rul_linear"] = max_cycles - df_train["cycle"]
    df_train["rul"] = df_train["rul_linear"].clip(upper=rul_cap)
    return df_train, df_test, y_test_uncapped


def select_non_constant_features(df_tr: pd.DataFrame) -> List[str]:
    variances = df_tr[ALL_RAW_FEATURES].var()
    return [c for c in ALL_RAW_FEATURES if variances[c] >= 1e-10]


def _causal_slope(vals: np.ndarray, window: int = 10) -> np.ndarray:
    n = len(vals)
    slopes = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        start = max(0, i - window + 1)
        y = vals[start : i + 1]
        m = len(y)
        x = np.arange(m, dtype=np.float64)
        xm = x.mean()
        denom = np.sum((x - xm) ** 2)
        if denom > 0:
            slopes[i] = float(np.sum((x - xm) * (y - y.mean())) / denom)
    return slopes


def apply_causal_features(df: pd.DataFrame, base_cols: List[str], feature_mode: str = "original") -> Tuple[pd.DataFrame, List[str]]:
    """
    Strictly causal (current + historical only) per-engine feature engineering.
    feature_mode options:
      - 'original'       : base non-constant features (17)
      - 'baseline_dev'   : base + deviation from engine's own initial 5-cycle mean
      - 'ema_10'         : base + causal EMA (span=10)
      - 'rolling_10'     : base + causal rolling mean(10) + rolling std(10)
      - 'slopes_10'      : base + causal rolling slope(10)
      - 'diffs_1_2'      : base + 1st-order diff + 2nd-order diff
      - 'compact_best'   : base + baseline_dev + ema_10
    """
    if feature_mode == "original":
        return df.copy(), list(base_cols)

    out = df.copy()
    feat_cols = list(base_cols)
    new_cols = {}

    for col in base_cols:
        grp = out.groupby("engine_id")[col]
        if feature_mode in ("baseline_dev", "compact_best"):
            # Initial baseline uses ONLY first <=5 observed cycles (past-only at cycle >= 5)
            init_mean = grp.transform(lambda s: s.iloc[: min(5, len(s))].mean())
            new_cols[f"{col}_bdev"] = out[col] - init_mean
        if feature_mode in ("ema_10", "compact_best"):
            new_cols[f"{col}_ema10"] = grp.transform(lambda s: s.ewm(span=10, adjust=False).mean())
        if feature_mode == "rolling_5":
            new_cols[f"{col}_rm5"] = grp.transform(lambda s: s.rolling(5, min_periods=1).mean())
            new_cols[f"{col}_rs5"] = grp.transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0.0))
        if feature_mode == "rolling_10":
            new_cols[f"{col}_rm10"] = grp.transform(lambda s: s.rolling(10, min_periods=1).mean())
            new_cols[f"{col}_rs10"] = grp.transform(lambda s: s.rolling(10, min_periods=1).std().fillna(0.0))
        if feature_mode == "rolling_20":
            new_cols[f"{col}_rm20"] = grp.transform(lambda s: s.rolling(20, min_periods=1).mean())
            new_cols[f"{col}_rs20"] = grp.transform(lambda s: s.rolling(20, min_periods=1).std().fillna(0.0))
        if feature_mode == "slopes_10":
            new_cols[f"{col}_slp10"] = grp.transform(lambda s: pd.Series(_causal_slope(s.values.astype(np.float64), 10), index=s.index))
        if feature_mode == "diffs_1_2":
            d1 = grp.transform(lambda s: s.diff().fillna(0.0))
            d2 = grp.transform(lambda s: s.diff().diff().fillna(0.0))
            new_cols[f"{col}_d1"] = d1
            new_cols[f"{col}_d2"] = d2

    if new_cols:
        out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
        feat_cols.extend(list(new_cols.keys()))
    return out, feat_cols


# ── Consistent Windowing (Includes Pre-Padded Short Sequences) ────────────────

def build_window_at_cycle(feats: np.ndarray, end_idx_exclusive: int, window_size: int) -> np.ndarray:
    """Extract window ending at `end_idx_exclusive`, pre-padding with cycle-0 if shorter."""
    seq = feats[:end_idx_exclusive]
    if len(seq) >= window_size:
        return seq[-window_size:]
    pad = np.repeat(seq[0:1], window_size - len(seq), axis=0)
    return np.vstack([pad, seq])


def build_training_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    window_size: int,
    min_cycle: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build training windows from cycle `min_cycle` to max_cycle per engine.
    Crucially, starting at `min_cycle=30` (rather than `window_size`) ensures
    TCN-40 and TCN-60 ALSO train on pre-padded short sequences (cycles 30..59),
    eliminating the distribution shift on <60-cycle FD001 test engines!
    """
    X_list, y_list = [], []
    for _, grp in df.groupby("engine_id"):
        grp = grp.sort_values("cycle").reset_index(drop=True)
        feats = grp[feature_cols].values.astype(np.float32)
        ruls = grp["rul"].values.astype(np.float32)
        start_c = min(min_cycle, len(grp))
        for end_idx in range(start_c, len(grp) + 1):
            X_list.append(build_window_at_cycle(feats, end_idx, window_size))
            y_list.append(ruls[end_idx - 1])
    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32)


def generate_truncated_endpoints(df_train: pd.DataFrame, seed: int = 42, endpoints_per_engine: int = 5) -> Dict[int, List[int]]:
    """
    Generate fixed, deterministic truncated cycle endpoints per engine covering
    all degradation stages (including short sequences 31..59 cycles), matching
    the official FD001 test set distribution. Identical across all window sizes!
    """
    rng = random.Random(seed)
    endpoints: Dict[int, List[int]] = {}
    for eid, grp in df_train.groupby("engine_id"):
        max_c = int(grp["cycle"].max())
        # Sample 5 diverse truncated endpoints spanning early (31+), mid, and near-failure (<30 RUL)
        lo = min(31, max_c)
        # Bucketed stratified endpoints so every degradation stage is represented
        c_early = rng.randint(lo, max(lo, min(65, max_c - 60)))
        c_mid1  = rng.randint(max(lo, max_c - 105), max(lo, max_c - 65))
        c_mid2  = rng.randint(max(lo, max_c - 64), max(lo, max_c - 32))
        c_late  = rng.randint(max(lo, max_c - 29), max(lo, max_c - 5))
        c_final = rng.randint(max(lo, max_c - 4), max_c)
        pts = sorted(set([c_early, c_mid1, c_mid2, c_late, c_final]))
        endpoints[int(eid)] = pts
    return endpoints


def build_validation_endpoints(
    df_val: pd.DataFrame,
    feature_cols: List[str],
    window_size: int,
    endpoints_map: Dict[int, List[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build identical truncated-endpoint validation windows for any window_size."""
    X_list, y_list, eids = [], [], []
    for eid, grp in df_val.groupby("engine_id"):
        grp = grp.sort_values("cycle").reset_index(drop=True)
        feats = grp[feature_cols].values.astype(np.float32)
        ruls = grp["rul"].values.astype(np.float32)
        for cyc in endpoints_map[int(eid)]:
            X_list.append(build_window_at_cycle(feats, cyc, window_size))
            y_list.append(ruls[cyc - 1])
            eids.append(int(eid))
    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(eids, dtype=np.int32),
    )


def build_rolling_trajectory_windows(feats: np.ndarray, window_size: int) -> np.ndarray:
    """Build rolling pre-padded windows across ALL cycles 1..T (fixes Engine #2 bug)."""
    return np.asarray(
        [build_window_at_cycle(feats, end_idx, window_size) for end_idx in range(1, len(feats) + 1)],
        dtype=np.float32,
    )


def build_test_final_windows(df_test: pd.DataFrame, feature_cols: List[str], window_size: int) -> np.ndarray:
    X_list = []
    for eid in sorted(df_test["engine_id"].unique()):
        grp = df_test[df_test["engine_id"] == eid].sort_values("cycle")
        feats = grp[feature_cols].values.astype(np.float32)
        X_list.append(build_window_at_cycle(feats, len(feats), window_size))
    return np.asarray(X_list, dtype=np.float32)


def prepare_fold_data(
    df_train_all: pd.DataFrame,
    train_eids: List[int],
    val_eids: List[int],
    endpoints_map: Dict[int, List[int]],
    window_size: int,
    feature_mode: str = "original",
    min_train_cycle: int = 30,
) -> Dict:
    assert len(set(train_eids) & set(val_eids)) == 0, "Engine leakage detected!"
    df_tr = df_train_all[df_train_all["engine_id"].isin(train_eids)].copy()
    df_va = df_train_all[df_train_all["engine_id"].isin(val_eids)].copy()

    base_cols = select_non_constant_features(df_tr)
    df_tr, feat_cols = apply_causal_features(df_tr, base_cols, feature_mode=feature_mode)
    df_va, _         = apply_causal_features(df_va, base_cols, feature_mode=feature_mode)

    scaler = StandardScaler()
    df_tr[feat_cols] = scaler.fit_transform(df_tr[feat_cols]).astype(np.float32)
    df_va[feat_cols] = scaler.transform(df_va[feat_cols]).astype(np.float32)

    X_tr, y_tr = build_training_windows(df_tr, feat_cols, window_size, min_cycle=min_train_cycle)
    X_va, y_va, eids_va = build_validation_endpoints(df_va, feat_cols, window_size, endpoints_map)

    return {
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_va,   "y_val": y_va, "eids_val": eids_va,
        "base_cols": base_cols, "feature_cols": feat_cols, "scaler": scaler,
    }


def train_tcn_single(
    fold_data: Dict,
    hidden_size: int = 64,
    num_layers: int = 4,
    kernel_size: int = 3,
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    optimizer_name: str = "AdamW",
    scheduler_name: str = "ReduceLROnPlateau",
    grad_clip: float = 1.0,
    huber_delta: float = 10.0,
    overpred_weight: float = 1.0,
    stage_weights: Optional[Dict[str, float]] = None,
    epochs: int = 35,
    patience: int = 9,
    seed: int = 42,
    return_model: bool = False,
) -> Dict:
    set_seed(seed)
    X_tr, y_tr = fold_data["X_train"], fold_data["y_train"]
    X_va, y_va = fold_data["X_val"], fold_data["y_val"]

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    y_va_t = torch.tensor(y_va, dtype=torch.float32, device=DEVICE)
    n_tr = len(X_tr)

    model = EngineRULTCN(
        input_size=X_tr.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        kernel_size=kernel_size,
        dropout=dropout,
    ).to(DEVICE)

    criterion = StageAwareAsymmetricHuberLoss(
        delta=huber_delta, overpred_weight=overpred_weight, stage_weights=stage_weights
    )
    opt_cls = torch.optim.AdamW if optimizer_name == "AdamW" else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)

    if scheduler_name == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=4, factor=0.5)

    best_rmse = float("inf")
    best_state = None
    best_epoch = 0
    pat_ctr = 0
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        tr_loss_sum = 0.0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred, _ = model(X_tr_t[idx])
            loss = criterion(pred.squeeze(-1), y_tr_t[idx])
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            tr_loss_sum += loss.item() * len(idx)
        tr_loss = tr_loss_sum / n_tr

        model.eval()
        with torch.no_grad():
            vp = model(X_va_t)[0].squeeze(-1)
            val_loss = float(criterion(vp, y_va_t).item())
            vp_np = vp.cpu().numpy()
        val_rmse = float(np.sqrt(np.mean((vp_np - y_va) ** 2)))

        if scheduler_name == "CosineAnnealingLR":
            scheduler.step()
        else:
            scheduler.step(val_rmse)

        history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4), "val_rmse": round(val_rmse, 4)})
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            pat_ctr = 0
        else:
            pat_ctr += 1
        if pat_ctr >= patience:
            break

    train_s = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_state)
    model.to(DEVICE).eval()
    with torch.no_grad():
        vp_np = model(X_va_t)[0].squeeze(-1).cpu().numpy()

    out = {
        "best_epoch": best_epoch,
        "train_time_s": train_s,
        "parameters": model.count_parameters(),
        "receptive_field": model.receptive_field,
        "val_preds": vp_np,
        "val_metrics": compute_metrics(y_va, vp_np),
        "history": history,
    }
    if return_model:
        out["model"] = model
        out["state_dict"] = best_state
    return out


def run_5fold_cv(
    df_train_all: pd.DataFrame,
    endpoints_map: Dict[int, List[int]],
    window_size: int = 30,
    feature_mode: str = "original",
    min_train_cycle: int = 30,
    fold_cache: Optional[Dict] = None,
    **train_kwargs,
) -> Dict:
    """Run 5-fold GroupKFold CV and return OOF predictions + fold-level & OOF metrics."""
    gkf = GroupKFold(n_splits=5)
    all_eids = np.array(sorted(df_train_all["engine_id"].unique()))

    oof_true, oof_pred, oof_eids = [], [], []
    fold_metrics = []
    total_time = 0.0
    params = 0

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(all_eids, groups=all_eids), 1):
        tr_eids = all_eids[tr_idx].tolist()
        va_eids = all_eids[va_idx].tolist()

        cache_key = (fold_idx, window_size, feature_mode, min_train_cycle)
        if fold_cache is not None and cache_key in fold_cache:
            fdata = fold_cache[cache_key]
        else:
            fdata = prepare_fold_data(
                df_train_all, tr_eids, va_eids, endpoints_map,
                window_size=window_size, feature_mode=feature_mode, min_train_cycle=min_train_cycle,
            )
            if fold_cache is not None:
                fold_cache[cache_key] = fdata

        res = train_tcn_single(fdata, **train_kwargs)
        total_time += res["train_time_s"]
        params = res["parameters"]
        fold_metrics.append({"fold": fold_idx, **res["val_metrics"], "train_time_s": res["train_time_s"]})
        oof_true.append(fdata["y_val"])
        oof_pred.append(res["val_preds"])
        oof_eids.append(fdata["eids_val"])

    oof_true_np = np.concatenate(oof_true)
    oof_pred_np = np.concatenate(oof_pred)
    oof_eids_np = np.concatenate(oof_eids)

    return {
        "oof_true": oof_true_np,
        "oof_pred": oof_pred_np,
        "oof_eids": oof_eids_np,
        "oof_metrics": compute_metrics(oof_true_np, oof_pred_np),
        "fold_metrics": fold_metrics,
        "fold_rmse_mean": round(float(np.mean([f["rmse"] for f in fold_metrics])), 4),
        "fold_rmse_std": round(float(np.std([f["rmse"] for f in fold_metrics])), 4),
        "total_time_s": round(total_time, 2),
        "parameters": params,
    }
