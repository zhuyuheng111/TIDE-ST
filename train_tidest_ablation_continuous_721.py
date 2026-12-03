import os
import argparse
import json
import math
import random
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================================================
# 0. 基本设置
# =========================================================

DATA_DIR = r"E:\TIDEST_v5p8_source_split721_pseudospots"

TIME_POINTS = ["0h", "12h", "24h", "48h"]
TIME_TO_INDEX = {"0h": 0, "12h": 1, "24h": 2, "48h": 3}
N_TIME = 4

X_FILES = {
    t: os.path.join(DATA_DIR, f"X_pseudospots_{t}.npy")
    for t in TIME_POINTS
}

META_FILES = {
    t: os.path.join(DATA_DIR, f"meta_pseudospots_{t}.csv")
    for t in TIME_POINTS
}

CELLTYPE_FILE = os.path.join(DATA_DIR, "celltypes_v2_residual.csv")

RANDOM_SEED = 1234
BATCH_SIZE = 64
NUM_EPOCHS = 80
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 12

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BURDEN_COL = "infection_burden"
GLOBAL_COL = "global_program_score"
RESID_MESO_COL = "residual_score__Mesophyll_v2"
RESID_XYLEM_COL = "residual_score__Xylem_v2"


# =========================================================
# 0.1 消融实验设置
# =========================================================

# 可以直接改这里：
# "wo_time_encoder"
# "wo_infection_auxiliary"
# "wo_celltype_weight"
# "wo_all_three"
#
# 也可以在 Windows 命令行里设置：
# set TIDEST_ABLATION=wo_time_encoder
# python train_tidest_v5p4_ablation.py

ABLATION_NAME = os.environ.get("TIDEST_ABLATION", "wo_celltype_weight")

ABLATION_BASE_OUT_DIR = r"E:\TIDEST_ablation_continuous_721"

ABLATION_CONFIGS = {
    "wo_time_encoder": {
        "use_time_encoder": False,
        "use_celltype_weight": True,
        "use_infection_auxiliary": True,
        "description": "Remove time encoder while keeping cell-type weights and infection auxiliary tasks."
    },

    "wo_infection_auxiliary": {
        "use_time_encoder": True,
        "use_celltype_weight": True,
        "use_infection_auxiliary": False,
        "description": "Remove infection burden, global program, residual response and decorrelation auxiliary losses."
    },

    "wo_celltype_weight": {
        "use_time_encoder": True,
        "use_celltype_weight": False,
        "use_infection_auxiliary": True,
        "description": "Use uniform cell-type weights in proportion loss."
    },

    "wo_all_three": {
        "use_time_encoder": False,
        "use_celltype_weight": False,
        "use_infection_auxiliary": False,
        "description": "Remove time encoder, infection auxiliary tasks, and cell-type weighted proportion loss simultaneously."
    },
}

if ABLATION_NAME not in ABLATION_CONFIGS:
    raise ValueError(
        f"Unknown ABLATION_NAME: {ABLATION_NAME}. "
        f"Available: {list(ABLATION_CONFIGS.keys())}"
    )

ABLATION_CFG = ABLATION_CONFIGS[ABLATION_NAME]

OUT_DIR = os.path.join(ABLATION_BASE_OUT_DIR, ABLATION_NAME)


USE_TIME_ENCODER = ABLATION_CFG["use_time_encoder"]
USE_CELLTYPE_WEIGHT = ABLATION_CFG["use_celltype_weight"]
USE_INFECTION_AUXILIARY = ABLATION_CFG["use_infection_auxiliary"]


# =========================================================
# 0.2 Loss 权重
# =========================================================

LAMBDA_PROP = 1.0

if USE_INFECTION_AUXILIARY:
    LAMBDA_BURDEN = 0.3
    LAMBDA_GLOBAL = 0.2
    LAMBDA_RESID_MESO = 0.3
    LAMBDA_RESID_XYLEM = 0.3
    LAMBDA_DECOR = 0.1  # match full-model default; override from --lambda-config
else:
    LAMBDA_BURDEN = 0.0
    LAMBDA_GLOBAL = 0.0
    LAMBDA_RESID_MESO = 0.0
    LAMBDA_RESID_XYLEM = 0.0
    LAMBDA_DECOR = 0.0


# =========================================================
# 0.3 Proportion 加权策略
# =========================================================

PROP_WEIGHT_POWER = 0.5
PROP_WEIGHT_EPS = 1e-6
PROP_WEIGHT_CLIP_MIN = 0.7
PROP_WEIGHT_CLIP_MAX = 2.0

TIME_PROP_WEIGHTS = {
    "0h": 1.0,
    "12h": 1.2,
    "24h": 1.0,
    "48h": 1.0,
}


# =========================================================
# 1. 固定随机种子
# =========================================================

def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False




# =========================================================
# 2. 工具函数
# =========================================================

def load_celltypes(celltype_file: str) -> List[str]:
    df = pd.read_csv(celltype_file, header=None)
    return df.iloc[:, 0].astype(str).tolist()


def safe_pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    mask = ~np.isnan(x) & ~np.isnan(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 3:
        return np.nan

    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def masked_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)

    if mask.sum() == 0:
        return np.nan

    return math.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))


def lin_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) < 3:
        return np.nan

    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)

    var_true = np.var(y_true)
    var_pred = np.var(y_pred)

    cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))

    return float(
        2 * cov /
        (var_true + var_pred + (mean_true - mean_pred) ** 2 + 1e-12)
    )


def build_prop_weights(
    y_prop_train: np.ndarray,
    celltypes: List[str],
    eps: float = PROP_WEIGHT_EPS,
    power: float = PROP_WEIGHT_POWER,
    clip_min: float = PROP_WEIGHT_CLIP_MIN,
    clip_max: float = PROP_WEIGHT_CLIP_MAX,
) -> Tuple[np.ndarray, Dict[str, float]]:

    mean_prop = y_prop_train.mean(axis=0)

    weights = 1.0 / np.power(mean_prop + eps, power)
    weights = weights / weights.mean()
    weights = np.clip(weights, clip_min, clip_max).astype(np.float32)

    weight_dict = {
        ct: float(w)
        for ct, w in zip(celltypes, weights.tolist())
    }

    return weights, weight_dict


# =========================================================
# 3. 读入并拼接 pseudo-spot 数据
# =========================================================

def validate_fixed_splits(root):
    """Read-only audit; never split or regenerate existing pseudo-spots."""
    expected = {"0h": 2000, "12h": 2000, "24h": 2000, "48h": 1000}
    fractions = {"train": 0.7, "validation": 0.2, "test": 0.1}
    spot_sets, source_sets = {}, {}
    n_features = None
    for split, fraction in fractions.items():
        spot_sets[split], source_sets[split] = set(), set()
        for t, total in expected.items():
            folder = os.path.join(root, split)
            meta = pd.read_csv(os.path.join(folder, f"meta_pseudospots_{t}.csv"))
            X = np.load(os.path.join(folder, f"X_pseudospots_{t}.npy"), mmap_mode="r")
            if X.ndim != 2 or len(meta) != X.shape[0] or len(meta) != round(total * fraction):
                raise ValueError(f"Unexpected 70:20:10 size: {split}/{t}: {X.shape}, {len(meta)}")
            if n_features is None: n_features = X.shape[1]
            if X.shape[1] != n_features: raise ValueError("Feature dimension mismatch")
            if set(meta["time_str"].astype(str)) != {t}:
                raise ValueError(f"Incorrect time metadata: {split}/{t}")
            if "split" in meta and set(meta["split"].astype(str)) != {split}:
                raise ValueError(f"Incorrect split metadata: {split}/{t}")
            ids = meta["spot_id"].astype(str)
            if meta["spot_id"].isna().any() or ids.duplicated().any() or spot_sets[split].intersection(ids):
                raise ValueError(f"Duplicate/missing spot IDs: {split}/{t}")
            spot_sets[split].update(ids)
            if "source_profile_ids" not in meta or meta["source_profile_ids"].isna().any():
                raise ValueError("Cannot verify source-level independence: source_profile_ids missing")
            for value in meta["source_profile_ids"].astype(str):
                source_sets[split].update(value.split("|"))
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if spot_sets[a] & spot_sets[b] or source_sets[a] & source_sets[b]:
            raise ValueError(f"Cross-split overlap: {a}/{b}")
    print("[PASS] Fixed source-disjoint 70:20:10 pseudo-spots:", {k: len(v) for k,v in spot_sets.items()}, flush=True)


def load_pseudospot_data(
    x_files: Dict[str, str],
    meta_files: Dict[str, str],
    celltypes: List[str]
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DataFrame
]:

    X_list = []
    time_idx_list = []
    y_prop_list = []
    y_burden_list = []
    y_global_list = []
    y_resid_meso_list = []
    y_resid_xylem_list = []
    meta_all = []

    prop_cols = [f"prop__{ct}" for ct in celltypes]

    for t in TIME_POINTS:
        x_fp = x_files[t]
        m_fp = meta_files[t]

        if not os.path.exists(x_fp):
            raise FileNotFoundError(f"X file not found: {x_fp}")

        if not os.path.exists(m_fp):
            raise FileNotFoundError(f"Meta file not found: {m_fp}")

        X = np.load(x_fp)
        meta = pd.read_csv(m_fp)

        if X.shape[0] != meta.shape[0]:
            raise ValueError(
                f"Row mismatch for {t}: X={X.shape[0]}, meta={meta.shape[0]}"
            )

        missing_cols = [c for c in prop_cols if c not in meta.columns]

        if len(missing_cols) > 0:
            raise ValueError(
                f"Missing proportion columns in {m_fp}: {missing_cols}"
            )

        for col in [
            BURDEN_COL,
            GLOBAL_COL,
            RESID_MESO_COL,
            RESID_XYLEM_COL,
            "time_str",
            "spot_id"
        ]:
            if col not in meta.columns:
                raise ValueError(f"'{col}' not found in {m_fp}")

        y_prop = meta[prop_cols].values.astype(np.float32)

        y_burden = meta[BURDEN_COL].values.astype(np.float32).reshape(-1, 1)
        y_global = meta[GLOBAL_COL].values.astype(np.float32).reshape(-1, 1)
        y_resid_meso = meta[RESID_MESO_COL].values.astype(np.float32).reshape(-1, 1)
        y_resid_xylem = meta[RESID_XYLEM_COL].values.astype(np.float32).reshape(-1, 1)

        time_mapped = meta["time_str"].map(TIME_TO_INDEX)

        if time_mapped.isna().any():
            bad_times = sorted(
                meta.loc[
                    time_mapped.isna(),
                    "time_str"
                ].astype(str).unique().tolist()
            )
            raise ValueError(f"Unknown time_str values in {m_fp}: {bad_times}")

        time_idx = time_mapped.values.astype(np.int64)

        X_list.append(X.astype(np.float32))
        time_idx_list.append(time_idx)
        y_prop_list.append(y_prop)
        y_burden_list.append(y_burden)
        y_global_list.append(y_global)
        y_resid_meso_list.append(y_resid_meso)
        y_resid_xylem_list.append(y_resid_xylem)
        meta_all.append(meta.copy())

        print(f"[Loaded] {t}: X={X.shape}, meta={meta.shape}")

    X_all = np.vstack(X_list).astype(np.float32)
    time_idx_all = np.concatenate(time_idx_list).astype(np.int64)

    y_prop_all = np.vstack(y_prop_list).astype(np.float32)
    y_burden_all = np.vstack(y_burden_list).astype(np.float32)
    y_global_all = np.vstack(y_global_list).astype(np.float32)
    y_resid_meso_all = np.vstack(y_resid_meso_list).astype(np.float32)
    y_resid_xylem_all = np.vstack(y_resid_xylem_list).astype(np.float32)

    meta_df = pd.concat(meta_all, axis=0, ignore_index=True)

    return (
        X_all,
        time_idx_all,
        y_prop_all,
        y_burden_all,
        y_global_all,
        y_resid_meso_all,
        y_resid_xylem_all,
        meta_df
    )


# =========================================================
# 4. Dataset
# =========================================================

class TIDESTDatasetV5p1(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        time_idx: np.ndarray,
        y_prop: np.ndarray,
        y_burden: np.ndarray,
        y_global: np.ndarray,
        y_resid_meso: np.ndarray,
        y_resid_xylem: np.ndarray,
    ):

        self.X = torch.from_numpy(X).float()
        self.time_idx = torch.from_numpy(time_idx).long()

        self.y_prop = torch.from_numpy(y_prop).float()
        self.y_burden = torch.from_numpy(y_burden).float()
        self.y_global = torch.from_numpy(y_global).float()
        self.y_resid_meso = torch.from_numpy(y_resid_meso).float()
        self.y_resid_xylem = torch.from_numpy(y_resid_xylem).float()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.time_idx[idx],
            self.y_prop[idx],
            self.y_burden[idx],
            self.y_global[idx],
            self.y_resid_meso[idx],
            self.y_resid_xylem[idx],
        )


# =========================================================
# 5. 模型定义
# =========================================================

class TIDESTv5p2WeightedProp(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_celltypes: int,
        n_time: int = 4,
        time_hidden_dim: int = 16,
        use_time_encoder: bool = True
    ):

        super().__init__()

        self.use_time_encoder = use_time_encoder
        self.n_time = n_time
        self.time_hidden_dim = time_hidden_dim

        self.expr_encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 64),
            nn.ReLU()
        )

        if self.use_time_encoder:
            self.time_encoder = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(),
                nn.Linear(16, time_hidden_dim),
                nn.ReLU()
            )
            fused_dim = 64 + time_hidden_dim
        else:
            self.time_encoder = None
            fused_dim = 64

        self.prop_head = nn.Linear(fused_dim, n_celltypes)

        self.burden_head = nn.Linear(fused_dim, 1)
        self.global_head = nn.Linear(fused_dim, 1)
        self.resid_meso_head = nn.Linear(fused_dim, 1)
        self.resid_xylem_head = nn.Linear(fused_dim, 1)

    def forward(self, x, time_idx):
        h_expr = self.expr_encoder(x)

        if self.use_time_encoder:
            time_values = torch.tensor(
                [0.0, 0.25, 0.5, 1.0],
                dtype=torch.float32,
                device=time_idx.device
            )[time_idx].view(-1, 1)

            h_time = self.time_encoder(time_values)
            h_fused = torch.cat([h_expr, h_time], dim=1)
        else:
            h_fused = h_expr

        prop_logits = self.prop_head(h_fused)
        prop_pred = torch.softmax(prop_logits, dim=1)

        burden_pred = torch.sigmoid(self.burden_head(h_fused))
        global_pred = torch.sigmoid(self.global_head(h_fused))
        resid_meso_pred = torch.sigmoid(self.resid_meso_head(h_fused))
        resid_xylem_pred = torch.sigmoid(self.resid_xylem_head(h_fused))

        return (
            prop_pred,
            burden_pred,
            global_pred,
            resid_meso_pred,
            resid_xylem_pred
        )


# =========================================================
# 6. Loss
# =========================================================

def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mask = ~torch.isnan(target)

    if mask.sum() == 0:
        return (pred * 0.0).sum()

    diff = pred[mask] - target[mask]

    return torch.mean(diff ** 2)


class WeightedPropMSELoss(nn.Module):
    def __init__(
        self,
        celltype_weights: torch.Tensor,
        time_weights: torch.Tensor = None
    ):

        super().__init__()

        self.register_buffer(
            "celltype_weights",
            celltype_weights.view(1, -1)
        )

        if time_weights is not None:
            self.register_buffer("time_weights", time_weights.view(-1))
        else:
            self.time_weights = None

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        time_idx: torch.Tensor = None
    ) -> torch.Tensor:

        loss = (pred - target) ** 2
        loss = loss * self.celltype_weights

        if self.time_weights is not None and time_idx is not None:
            sample_w = self.time_weights[time_idx].view(-1, 1)
            loss = loss * sample_w

        return loss.mean()


def _standardize_for_corr(z: torch.Tensor) -> torch.Tensor:
    z = z.view(z.size(0), -1)

    z = (
        z - z.mean(dim=0, keepdim=True)
    ) / (
        z.std(dim=0, keepdim=True) + 1e-6
    )

    return z


def selective_decorrelation_loss(
    pred_burden: torch.Tensor,
    pred_global: torch.Tensor,
    pred_resid_meso: torch.Tensor,
    pred_resid_xylem: torch.Tensor
) -> torch.Tensor:

    zb = _standardize_for_corr(pred_burden)
    zg = _standardize_for_corr(pred_global)
    zm = _standardize_for_corr(pred_resid_meso)
    zx = _standardize_for_corr(pred_resid_xylem)

    corr_g_b = torch.mean(zg * zb)
    corr_g_m = torch.mean(zg * zm)
    corr_g_x = torch.mean(zg * zx)

    loss = corr_g_b ** 2 + corr_g_m ** 2 + corr_g_x ** 2

    return loss


# =========================================================
# 7. 训练与评估
# =========================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_prop_fn,
    loss_burden_fn,
    loss_global_fn,
    device
):

    model.train()

    total_loss = 0.0
    total_prop_loss = 0.0
    total_burden_loss = 0.0
    total_global_loss = 0.0
    total_resid_meso_loss = 0.0
    total_resid_xylem_loss = 0.0
    total_decor_loss = 0.0
    n_samples = 0

    for Xb, tb, ypb, ybb, ygb, yrmb, yrxb in loader:
        Xb = Xb.to(device)
        tb = tb.to(device)
        ypb = ypb.to(device)
        ybb = ybb.to(device)
        ygb = ygb.to(device)
        yrmb = yrmb.to(device)
        yrxb = yrxb.to(device)

        optimizer.zero_grad()

        (
            pred_prop,
            pred_burden,
            pred_global,
            pred_resid_meso,
            pred_resid_xylem
        ) = model(Xb, tb)

        loss_prop = loss_prop_fn(pred_prop, ypb, tb)
        loss_burden = loss_burden_fn(pred_burden, ybb)
        loss_global = loss_global_fn(pred_global, ygb)
        loss_resid_meso = masked_mse_loss(pred_resid_meso, yrmb)
        loss_resid_xylem = masked_mse_loss(pred_resid_xylem, yrxb)

        loss_decor = selective_decorrelation_loss(
            pred_burden,
            pred_global,
            pred_resid_meso,
            pred_resid_xylem
        )

        loss = (
            LAMBDA_PROP * loss_prop +
            LAMBDA_BURDEN * loss_burden +
            LAMBDA_GLOBAL * loss_global +
            LAMBDA_RESID_MESO * loss_resid_meso +
            LAMBDA_RESID_XYLEM * loss_resid_xylem +
            LAMBDA_DECOR * loss_decor
        )

        loss.backward()
        optimizer.step()

        bs = Xb.size(0)

        total_loss += loss.item() * bs
        total_prop_loss += loss_prop.item() * bs
        total_burden_loss += loss_burden.item() * bs
        total_global_loss += loss_global.item() * bs
        total_resid_meso_loss += loss_resid_meso.item() * bs
        total_resid_xylem_loss += loss_resid_xylem.item() * bs
        total_decor_loss += loss_decor.item() * bs

        n_samples += bs

    return {
        "loss": total_loss / n_samples,
        "prop_loss": total_prop_loss / n_samples,
        "burden_loss": total_burden_loss / n_samples,
        "global_loss": total_global_loss / n_samples,
        "resid_meso_loss": total_resid_meso_loss / n_samples,
        "resid_xylem_loss": total_resid_xylem_loss / n_samples,
        "decor_loss": total_decor_loss / n_samples,
    }


@torch.no_grad()
def eval_one_epoch(
    model,
    loader,
    loss_prop_fn,
    loss_burden_fn,
    loss_global_fn,
    device
):

    model.eval()

    total_loss = 0.0
    total_prop_loss = 0.0
    total_burden_loss = 0.0
    total_global_loss = 0.0
    total_resid_meso_loss = 0.0
    total_resid_xylem_loss = 0.0
    total_decor_loss = 0.0
    n_samples = 0

    all_pred_prop = []
    all_true_prop = []

    all_pred_burden = []
    all_true_burden = []

    all_pred_global = []
    all_true_global = []

    all_pred_resid_meso = []
    all_true_resid_meso = []

    all_pred_resid_xylem = []
    all_true_resid_xylem = []

    all_time_idx = []

    for Xb, tb, ypb, ybb, ygb, yrmb, yrxb in loader:
        Xb = Xb.to(device)
        tb = tb.to(device)
        ypb = ypb.to(device)
        ybb = ybb.to(device)
        ygb = ygb.to(device)
        yrmb = yrmb.to(device)
        yrxb = yrxb.to(device)

        (
            pred_prop,
            pred_burden,
            pred_global,
            pred_resid_meso,
            pred_resid_xylem
        ) = model(Xb, tb)

        loss_prop = loss_prop_fn(pred_prop, ypb, tb)
        loss_burden = loss_burden_fn(pred_burden, ybb)
        loss_global = loss_global_fn(pred_global, ygb)
        loss_resid_meso = masked_mse_loss(pred_resid_meso, yrmb)
        loss_resid_xylem = masked_mse_loss(pred_resid_xylem, yrxb)

        loss_decor = selective_decorrelation_loss(
            pred_burden,
            pred_global,
            pred_resid_meso,
            pred_resid_xylem
        )

        loss = (
            LAMBDA_PROP * loss_prop +
            LAMBDA_BURDEN * loss_burden +
            LAMBDA_GLOBAL * loss_global +
            LAMBDA_RESID_MESO * loss_resid_meso +
            LAMBDA_RESID_XYLEM * loss_resid_xylem +
            LAMBDA_DECOR * loss_decor
        )

        bs = Xb.size(0)

        total_loss += loss.item() * bs
        total_prop_loss += loss_prop.item() * bs
        total_burden_loss += loss_burden.item() * bs
        total_global_loss += loss_global.item() * bs
        total_resid_meso_loss += loss_resid_meso.item() * bs
        total_resid_xylem_loss += loss_resid_xylem.item() * bs
        total_decor_loss += loss_decor.item() * bs

        n_samples += bs

        all_pred_prop.append(pred_prop.cpu().numpy())
        all_true_prop.append(ypb.cpu().numpy())

        all_pred_burden.append(pred_burden.cpu().numpy())
        all_true_burden.append(ybb.cpu().numpy())

        all_pred_global.append(pred_global.cpu().numpy())
        all_true_global.append(ygb.cpu().numpy())

        all_pred_resid_meso.append(pred_resid_meso.cpu().numpy())
        all_true_resid_meso.append(yrmb.cpu().numpy())

        all_pred_resid_xylem.append(pred_resid_xylem.cpu().numpy())
        all_true_resid_xylem.append(yrxb.cpu().numpy())

        all_time_idx.append(tb.cpu().numpy())

    return {
        "loss": total_loss / n_samples,
        "prop_loss": total_prop_loss / n_samples,
        "burden_loss": total_burden_loss / n_samples,
        "global_loss": total_global_loss / n_samples,
        "resid_meso_loss": total_resid_meso_loss / n_samples,
        "resid_xylem_loss": total_resid_xylem_loss / n_samples,
        "decor_loss": total_decor_loss / n_samples,

        "pred_prop": np.vstack(all_pred_prop),
        "true_prop": np.vstack(all_true_prop),

        "pred_burden": np.vstack(all_pred_burden).ravel(),
        "true_burden": np.vstack(all_true_burden).ravel(),

        "pred_global": np.vstack(all_pred_global).ravel(),
        "true_global": np.vstack(all_true_global).ravel(),

        "pred_resid_meso": np.vstack(all_pred_resid_meso).ravel(),
        "true_resid_meso": np.vstack(all_true_resid_meso).ravel(),

        "pred_resid_xylem": np.vstack(all_pred_resid_xylem).ravel(),
        "true_resid_xylem": np.vstack(all_true_resid_xylem).ravel(),

        "time_idx": np.concatenate(all_time_idx).ravel(),
    }


# =========================================================
# 8. 指标
# =========================================================

def compute_metrics(
    pred_prop,
    true_prop,
    pred_burden,
    true_burden,
    pred_global,
    true_global,
    pred_resid_meso,
    true_resid_meso,
    pred_resid_xylem,
    true_resid_xylem,
    time_idx,
    celltypes
):

    metrics = {}
    idx_to_time = {v: k for k, v in TIME_TO_INDEX.items()}

    metrics["burden_rmse"] = masked_rmse(true_burden, pred_burden)
    metrics["burden_pearson"] = safe_pearsonr(true_burden, pred_burden)
    metrics["burden_ccc"] = lin_ccc(true_burden, pred_burden)

    metrics["global_rmse"] = masked_rmse(true_global, pred_global)
    metrics["global_pearson"] = safe_pearsonr(true_global, pred_global)
    metrics["global_ccc"] = lin_ccc(true_global, pred_global)

    metrics["resid_meso_rmse"] = masked_rmse(true_resid_meso, pred_resid_meso)
    metrics["resid_meso_pearson"] = safe_pearsonr(true_resid_meso, pred_resid_meso)
    metrics["resid_meso_ccc"] = lin_ccc(true_resid_meso, pred_resid_meso)

    metrics["resid_xylem_rmse"] = masked_rmse(true_resid_xylem, pred_resid_xylem)
    metrics["resid_xylem_pearson"] = safe_pearsonr(true_resid_xylem, pred_resid_xylem)
    metrics["resid_xylem_ccc"] = lin_ccc(true_resid_xylem, pred_resid_xylem)

    metrics["prop_mse"] = float(np.mean((pred_prop - true_prop) ** 2))

    celltype_metrics = []

    for i, ct in enumerate(celltypes):
        y_t = true_prop[:, i]
        y_p = pred_prop[:, i]

        celltype_metrics.append({
            "celltype": ct,
            "pearson": safe_pearsonr(y_t, y_p),
            "rmse": masked_rmse(y_t, y_p),
            "ccc": lin_ccc(y_t, y_p),
            "n_samples": int(np.sum(~np.isnan(y_t) & ~np.isnan(y_p)))
        })

    metrics["celltype_metrics"] = celltype_metrics

    metrics["celltype_mean_pearson"] = float(
        np.nanmean([x["pearson"] for x in celltype_metrics])
    )

    metrics["celltype_mean_rmse"] = float(
        np.nanmean([x["rmse"] for x in celltype_metrics])
    )

    metrics["celltype_mean_ccc"] = float(
        np.nanmean([x["ccc"] for x in celltype_metrics])
    )

    time_celltype_metrics = []
    uniq_times = sorted(np.unique(time_idx).tolist())

    for t in uniq_times:
        mask_t = (time_idx == t)

        for i, ct in enumerate(celltypes):
            y_t = true_prop[mask_t, i]
            y_p = pred_prop[mask_t, i]

            time_celltype_metrics.append({
                "time_idx": int(t),
                "time_str": idx_to_time[int(t)],
                "celltype": ct,
                "pearson": safe_pearsonr(y_t, y_p),
                "rmse": masked_rmse(y_t, y_p),
                "ccc": lin_ccc(y_t, y_p),
                "n_samples": int(np.sum(~np.isnan(y_t) & ~np.isnan(y_p)))
            })

    metrics["time_celltype_metrics"] = time_celltype_metrics

    time_metrics = []

    for t in uniq_times:
        rows_t = [
            x for x in time_celltype_metrics
            if x["time_idx"] == int(t)
        ]

        time_metrics.append({
            "time_idx": int(t),
            "time_str": idx_to_time[int(t)],
            "celltype_mean_ccc": float(
                np.nanmean([x["ccc"] for x in rows_t])
            ),
            "celltype_mean_pearson": float(
                np.nanmean([x["pearson"] for x in rows_t])
            ),
            "celltype_mean_rmse": float(
                np.nanmean([x["rmse"] for x in rows_t])
            ),
            "n_celltypes": len(rows_t)
        })

    metrics["time_metrics"] = time_metrics

    metrics["pred_global_vs_pred_burden_pearson"] = safe_pearsonr(
        pred_global,
        pred_burden
    )

    metrics["pred_resid_meso_vs_pred_global"] = safe_pearsonr(
        pred_resid_meso,
        pred_global
    )

    metrics["pred_resid_xylem_vs_pred_global"] = safe_pearsonr(
        pred_resid_xylem,
        pred_global
    )

    metrics["pred_resid_meso_vs_pred_burden"] = safe_pearsonr(
        pred_resid_meso,
        pred_burden
    )

    metrics["pred_resid_xylem_vs_pred_burden"] = safe_pearsonr(
        pred_resid_xylem,
        pred_burden
    )

    metrics["pred_resid_meso_vs_pred_resid_xylem"] = safe_pearsonr(
        pred_resid_meso,
        pred_resid_xylem
    )

    return metrics


# =========================================================
# 9. 主程序
# =========================================================

def main():
    print("=" * 80)
    print("TIDE-ST v5.4 ablation training")
    print("=" * 80)

    print(f"Ablation name: {ABLATION_NAME}")
    print(f"Description  : {ABLATION_CFG['description']}")
    print(f"OUT_DIR      : {OUT_DIR}")
    print(f"Using device : {DEVICE}")
    print(f"USE_TIME_ENCODER        = {USE_TIME_ENCODER}")
    print(f"USE_CELLTYPE_WEIGHT     = {USE_CELLTYPE_WEIGHT}")
    print(f"USE_INFECTION_AUXILIARY = {USE_INFECTION_AUXILIARY}")
    print(f"LAMBDA_PROP             = {LAMBDA_PROP}")
    print(f"LAMBDA_BURDEN           = {LAMBDA_BURDEN}")
    print(f"LAMBDA_GLOBAL           = {LAMBDA_GLOBAL}")
    print(f"LAMBDA_RESID_MESO       = {LAMBDA_RESID_MESO}")
    print(f"LAMBDA_RESID_XYLEM      = {LAMBDA_RESID_XYLEM}")
    print(f"LAMBDA_DECOR            = {LAMBDA_DECOR}")

    celltypes = load_celltypes(CELLTYPE_FILE)
    print(f"\nLoaded celltypes ({len(celltypes)}): {celltypes}")

    validate_fixed_splits(DATA_DIR)
    def load_split(split):
        folder = os.path.join(DATA_DIR, split)
        return load_pseudospot_data(
            {t: os.path.join(folder, f"X_pseudospots_{t}.npy") for t in TIME_POINTS},
            {t: os.path.join(folder, f"meta_pseudospots_{t}.csv") for t in TIME_POINTS},
            celltypes)
    X_train, time_train, y_prop_train, y_burden_train, y_global_train, y_resid_meso_train, y_resid_xylem_train, meta_train = load_split("train")
    X_val, time_val, y_prop_val, y_burden_val, y_global_val, y_resid_meso_val, y_resid_xylem_val, meta_val = load_split("validation")
    X_test, time_test, y_prop_test, y_burden_test, y_global_test, y_resid_meso_test, y_resid_xylem_test, meta_test = load_split("test")

    print("\n[Split]")
    print(
        "Train:",
        X_train.shape,
        time_train.shape,
        y_prop_train.shape,
        y_burden_train.shape,
        y_global_train.shape,
        y_resid_meso_train.shape,
        y_resid_xylem_train.shape
    )

    print(
        "Val  :",
        X_val.shape,
        time_val.shape,
        y_prop_val.shape,
        y_burden_val.shape,
        y_global_val.shape,
        y_resid_meso_val.shape,
        y_resid_xylem_val.shape
    )

    print("\nTrain time counts:")
    print(meta_train["time_str"].value_counts())

    print("\nVal time counts:")
    print(meta_val["time_str"].value_counts())

    scaler = StandardScaler(with_mean=False)

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    X_train_scaled = np.asarray(X_train_scaled, dtype=np.float32)
    X_val_scaled = np.asarray(X_val_scaled, dtype=np.float32)

    # =====================================================
    # Cell-type weighted loss ablation
    # =====================================================

    if USE_CELLTYPE_WEIGHT:
        prop_weights_np, prop_weight_dict = build_prop_weights(
            y_prop_train,
            celltypes
        )
        print("\n[Weighted proportion loss]")
    else:
        prop_weights_np = np.ones(len(celltypes), dtype=np.float32)
        prop_weight_dict = {
            ct: 1.0
            for ct in celltypes
        }
        print("\n[Uniform proportion loss: w/o cell-type weighted loss]")

    print(json.dumps(prop_weight_dict, indent=2, ensure_ascii=False))

    scaler_info = {
        "mean_shape": (
            list(np.asarray(scaler.mean_).shape)
            if hasattr(scaler, "mean_")
            else None
        ),
        "scale_shape": (
            list(np.asarray(scaler.scale_).shape)
            if hasattr(scaler, "scale_")
            else None
        ),
        "n_features_in": int(
            getattr(scaler, "n_features_in_", X_train.shape[1])
        ),
    }

    with open(
        os.path.join(OUT_DIR, "scaler_info.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(scaler_info, f, indent=2, ensure_ascii=False)

    with open(os.path.join(OUT_DIR, "scaler.pkl"), "wb") as f:
        import pickle
        pickle.dump(scaler, f)

    model_config = {
        "ablation_name": ABLATION_NAME,
        "ablation_description": ABLATION_CFG["description"],

        "use_time_encoder": bool(USE_TIME_ENCODER),
        "use_celltype_weight": bool(USE_CELLTYPE_WEIGHT),
        "use_infection_auxiliary": bool(USE_INFECTION_AUXILIARY),

        "lambda_prop": float(LAMBDA_PROP),
        "lambda_burden": float(LAMBDA_BURDEN),
        "lambda_global": float(LAMBDA_GLOBAL),
        "lambda_resid_meso": float(LAMBDA_RESID_MESO),
        "lambda_resid_xylem": float(LAMBDA_RESID_XYLEM),
        "lambda_decor": float(LAMBDA_DECOR),

        "input_dim": int(X_train.shape[1]),
        "n_celltypes": int(len(celltypes)),
        "n_time": int(N_TIME),
        "time_hidden_dim": 16,

        "random_seed": int(RANDOM_SEED),
        "split_fractions": {"train": 0.7, "validation": 0.2, "test": 0.1},
        "time_encoding": "continuous_hpi_div_48",
        "time_mapping": {"0h": 0.0, "12h": 0.25, "24h": 0.5, "48h": 1.0},
        "batch_size": int(BATCH_SIZE),

        "prop_weight_power": float(PROP_WEIGHT_POWER),
        "prop_weight_clip_min": float(PROP_WEIGHT_CLIP_MIN),
        "prop_weight_clip_max": float(PROP_WEIGHT_CLIP_MAX),
        "prop_weights": prop_weight_dict,
        "time_prop_weights": TIME_PROP_WEIGHTS,
    }

    with open(
        os.path.join(OUT_DIR, "model_config.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(model_config, f, indent=2, ensure_ascii=False)

    train_ds = TIDESTDatasetV5p1(
        X_train_scaled,
        time_train,
        y_prop_train,
        y_burden_train,
        y_global_train,
        y_resid_meso_train,
        y_resid_xylem_train
    )

    val_ds = TIDESTDatasetV5p1(
        X_val_scaled,
        time_val,
        y_prop_val,
        y_burden_val,
        y_global_val,
        y_resid_meso_val,
        y_resid_xylem_val
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False
    )

    X_test_scaled = np.asarray(scaler.transform(X_test), dtype=np.float32)
    test_ds = TIDESTDatasetV5p1(X_test_scaled, time_test, y_prop_test, y_burden_test,
                              y_global_test, y_resid_meso_test, y_resid_xylem_test)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    model = TIDESTv5p2WeightedProp(
        input_dim=X_train.shape[1],
        n_celltypes=len(celltypes),
        n_time=N_TIME,
        time_hidden_dim=16,
        use_time_encoder=USE_TIME_ENCODER
    ).to(DEVICE)

    prop_weights_t = torch.tensor(
        prop_weights_np,
        dtype=torch.float32,
        device=DEVICE
    )

    time_weights_np = np.array(
        [
            TIME_PROP_WEIGHTS["0h"],
            TIME_PROP_WEIGHTS["12h"],
            TIME_PROP_WEIGHTS["24h"],
            TIME_PROP_WEIGHTS["48h"],
        ],
        dtype=np.float32
    )

    time_weights_t = torch.tensor(
        time_weights_np,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\n[Time weights for proportion loss]")
    print({
        "0h": float(time_weights_np[0]),
        "12h": float(time_weights_np[1]),
        "24h": float(time_weights_np[2]),
        "48h": float(time_weights_np[3]),
    })

    loss_prop_fn = WeightedPropMSELoss(
        celltype_weights=prop_weights_t,
        time_weights=time_weights_t
    )

    loss_burden_fn = nn.MSELoss()
    loss_global_fn = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = np.inf
    best_val_celltype_mean_ccc = -np.inf
    best_epoch = -1
    patience_counter = 0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_prop_fn,
            loss_burden_fn,
            loss_global_fn,
            DEVICE
        )

        val_stats = eval_one_epoch(
            model,
            val_loader,
            loss_prop_fn,
            loss_burden_fn,
            loss_global_fn,
            DEVICE
        )

        metrics = compute_metrics(
            pred_prop=val_stats["pred_prop"],
            true_prop=val_stats["true_prop"],
            pred_burden=val_stats["pred_burden"],
            true_burden=val_stats["true_burden"],
            pred_global=val_stats["pred_global"],
            true_global=val_stats["true_global"],
            pred_resid_meso=val_stats["pred_resid_meso"],
            true_resid_meso=val_stats["true_resid_meso"],
            pred_resid_xylem=val_stats["pred_resid_xylem"],
            true_resid_xylem=val_stats["true_resid_xylem"],
            time_idx=val_stats["time_idx"],
            celltypes=celltypes
        )

        row = {
            "epoch": epoch,

            "train_loss": train_stats["loss"],
            "train_prop_loss": train_stats["prop_loss"],
            "train_burden_loss": train_stats["burden_loss"],
            "train_global_loss": train_stats["global_loss"],
            "train_resid_meso_loss": train_stats["resid_meso_loss"],
            "train_resid_xylem_loss": train_stats["resid_xylem_loss"],
            "train_decor_loss": train_stats["decor_loss"],

            "val_loss": val_stats["loss"],
            "val_prop_loss": val_stats["prop_loss"],
            "val_burden_loss": val_stats["burden_loss"],
            "val_global_loss": val_stats["global_loss"],
            "val_resid_meso_loss": val_stats["resid_meso_loss"],
            "val_resid_xylem_loss": val_stats["resid_xylem_loss"],
            "val_decor_loss": val_stats["decor_loss"],

            "val_burden_rmse": metrics["burden_rmse"],
            "val_burden_pearson": metrics["burden_pearson"],
            "val_global_rmse": metrics["global_rmse"],
            "val_global_pearson": metrics["global_pearson"],
            "val_resid_meso_rmse": metrics["resid_meso_rmse"],
            "val_resid_meso_pearson": metrics["resid_meso_pearson"],
            "val_resid_xylem_rmse": metrics["resid_xylem_rmse"],
            "val_resid_xylem_pearson": metrics["resid_xylem_pearson"],

            "val_prop_mse": metrics["prop_mse"],
            "val_celltype_mean_pearson": metrics["celltype_mean_pearson"],

            "val_pred_global_vs_pred_burden_pearson": metrics["pred_global_vs_pred_burden_pearson"],
            "val_pred_resid_meso_vs_pred_global": metrics["pred_resid_meso_vs_pred_global"],
            "val_pred_resid_xylem_vs_pred_global": metrics["pred_resid_xylem_vs_pred_global"],
            "val_pred_resid_meso_vs_pred_burden": metrics["pred_resid_meso_vs_pred_burden"],
            "val_pred_resid_xylem_vs_pred_burden": metrics["pred_resid_xylem_vs_pred_burden"],
            "val_pred_resid_meso_vs_pred_resid_xylem": metrics["pred_resid_meso_vs_pred_resid_xylem"],

            "val_burden_ccc": metrics["burden_ccc"],
            "val_global_ccc": metrics["global_ccc"],
            "val_resid_meso_ccc": metrics["resid_meso_ccc"],
            "val_resid_xylem_ccc": metrics["resid_xylem_ccc"],

            "val_celltype_mean_ccc": metrics["celltype_mean_ccc"],
            "val_celltype_mean_rmse": metrics["celltype_mean_rmse"],
        }

        history.append(row)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={row['train_loss']:.6f} | "
            f"val_loss={row['val_loss']:.6f} | "
            f"decor={row['val_decor_loss']:.6f} | "
            f"burden_ccc={row['val_burden_ccc']:.4f} | "
            f"global_ccc={row['val_global_ccc']:.4f} | "
            f"resid_meso_ccc={row['val_resid_meso_ccc']:.4f} | "
            f"resid_xylem_ccc={row['val_resid_xylem_ccc']:.4f} | "
            f"celltype_mean_ccc={row['val_celltype_mean_ccc']:.4f} | "
            f"g_vs_b={row['val_pred_global_vs_pred_burden_pearson']:.4f}"
        )

        improved = (
            row["val_celltype_mean_ccc"] >
            best_val_celltype_mean_ccc + 1e-8
        ) or (
            abs(
                row["val_celltype_mean_ccc"] -
                best_val_celltype_mean_ccc
            ) <= 1e-8 and row["val_loss"] < best_val_loss
        )

        if improved:
            best_val_loss = row["val_loss"]
            best_val_celltype_mean_ccc = row["val_celltype_mean_ccc"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                model.state_dict(),
                os.path.join(OUT_DIR, "best_model.pt")
            )

            pred_df = meta_val.copy()
            pred_df["time_idx"] = val_stats["time_idx"]

            idx_to_time = {
                v: k
                for k, v in TIME_TO_INDEX.items()
            }

            pred_df["time_str"] = pred_df["time_idx"].map(idx_to_time)

            pred_df["pred_infection_burden"] = val_stats["pred_burden"]
            pred_df["true_infection_burden"] = val_stats["true_burden"]

            pred_df["pred_global_program_score"] = val_stats["pred_global"]
            pred_df["true_global_program_score"] = val_stats["true_global"]

            pred_df["pred_residual_meso_v5p2"] = val_stats["pred_resid_meso"]
            pred_df["true_residual_meso_v5p2"] = val_stats["true_resid_meso"]

            pred_df["pred_residual_xylem_v5p2"] = val_stats["pred_resid_xylem"]
            pred_df["true_residual_xylem_v5p2"] = val_stats["true_resid_xylem"]

            for i, ct in enumerate(celltypes):
                pred_df[f"pred_prop__{ct}"] = val_stats["pred_prop"][:, i]
                pred_df[f"true_prop__{ct}"] = val_stats["true_prop"][:, i]

            pred_df.to_csv(
                os.path.join(OUT_DIR, "best_val_predictions.csv"),
                index=False
            )

            with open(
                os.path.join(OUT_DIR, "best_val_metrics.json"),
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)

            celltype_metric_df = pd.DataFrame(metrics["celltype_metrics"])
            celltype_metric_df["method"] = ABLATION_NAME

            celltype_metric_df.to_csv(
                os.path.join(OUT_DIR, "best_celltype_metrics.csv"),
                index=False
            )

            time_celltype_metric_df = pd.DataFrame(
                metrics["time_celltype_metrics"]
            )

            time_celltype_metric_df["method"] = ABLATION_NAME

            time_celltype_metric_df.to_csv(
                os.path.join(OUT_DIR, "best_time_celltype_metrics.csv"),
                index=False
            )

            time_metric_df = pd.DataFrame(metrics["time_metrics"])
            time_metric_df["method"] = ABLATION_NAME

            time_metric_df.to_csv(
                os.path.join(OUT_DIR, "best_time_metrics.csv"),
                index=False
            )

        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"Best epoch = {best_epoch}"
            )
            break

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        os.path.join(OUT_DIR, "training_history.csv"),
        index=False
    )

    print("\nTraining finished.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Best val celltype_mean_ccc: {best_val_celltype_mean_ccc:.4f}")

    with open(
        os.path.join(OUT_DIR, "best_val_metrics.json"),
        "r",
        encoding="utf-8"
    ) as f:
        best_metrics = json.load(f)

    with open(
        os.path.join(OUT_DIR, "best_training_summary.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump({
            "ablation_name": ABLATION_NAME,
            "ablation_description": ABLATION_CFG["description"],

            "use_time_encoder": bool(USE_TIME_ENCODER),
            "use_celltype_weight": bool(USE_CELLTYPE_WEIGHT),
            "use_infection_auxiliary": bool(USE_INFECTION_AUXILIARY),

            "lambda_prop": float(LAMBDA_PROP),
            "lambda_burden": float(LAMBDA_BURDEN),
            "lambda_global": float(LAMBDA_GLOBAL),
            "lambda_resid_meso": float(LAMBDA_RESID_MESO),
            "lambda_resid_xylem": float(LAMBDA_RESID_XYLEM),
            "lambda_decor": float(LAMBDA_DECOR),

            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "best_val_celltype_mean_ccc": float(best_val_celltype_mean_ccc),
            "random_seed": int(RANDOM_SEED),

            "prop_weights": prop_weight_dict,
            "time_prop_weights": TIME_PROP_WEIGHTS,
        }, f, indent=2, ensure_ascii=False)

    print("\n[Best validation metrics]")
    print(f"burden_ccc = {best_metrics['burden_ccc']:.4f}")
    print(f"burden_pearson = {best_metrics['burden_pearson']:.4f}")
    print(f"burden_rmse = {best_metrics['burden_rmse']:.4f}")

    print(f"global_ccc = {best_metrics['global_ccc']:.4f}")
    print(f"global_pearson = {best_metrics['global_pearson']:.4f}")
    print(f"global_rmse = {best_metrics['global_rmse']:.4f}")

    print(f"resid_meso_ccc = {best_metrics['resid_meso_ccc']:.4f}")
    print(f"resid_meso_pearson = {best_metrics['resid_meso_pearson']:.4f}")
    print(f"resid_meso_rmse = {best_metrics['resid_meso_rmse']:.4f}")

    print(f"resid_xylem_ccc = {best_metrics['resid_xylem_ccc']:.4f}")
    print(f"resid_xylem_pearson = {best_metrics['resid_xylem_pearson']:.4f}")
    print(f"resid_xylem_rmse = {best_metrics['resid_xylem_rmse']:.4f}")

    print(f"prop_mse = {best_metrics['prop_mse']:.6f}")
    print(f"celltype_mean_ccc = {best_metrics['celltype_mean_ccc']:.4f}")
    print(f"celltype_mean_pearson = {best_metrics['celltype_mean_pearson']:.4f}")
    print(f"celltype_mean_rmse = {best_metrics['celltype_mean_rmse']:.4f}")

    print(
        "pred_global_vs_pred_burden_pearson = "
        f"{best_metrics['pred_global_vs_pred_burden_pearson']:.4f}"
    )

    print(
        "pred_resid_meso_vs_pred_global = "
        f"{best_metrics['pred_resid_meso_vs_pred_global']:.4f}"
    )

    print(
        "pred_resid_xylem_vs_pred_global = "
        f"{best_metrics['pred_resid_xylem_vs_pred_global']:.4f}"
    )

    print(
        "pred_resid_meso_vs_pred_burden = "
        f"{best_metrics['pred_resid_meso_vs_pred_burden']:.4f}"
    )

    print(
        "pred_resid_xylem_vs_pred_burden = "
        f"{best_metrics['pred_resid_xylem_vs_pred_burden']:.4f}"
    )


    if best_epoch < 0:
        raise RuntimeError("No valid validation checkpoint")
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_model.pt"), map_location=DEVICE))
    test_stats = eval_one_epoch(model, test_loader, loss_prop_fn, loss_burden_fn, loss_global_fn, DEVICE)
    tm = compute_metrics(**{k: test_stats[k] for k in (
        "pred_prop", "true_prop", "pred_burden", "true_burden", "pred_global", "true_global",
        "pred_resid_meso", "true_resid_meso", "pred_resid_xylem", "true_resid_xylem", "time_idx")}, celltypes=celltypes)
    pred_df = meta_test.copy()
    pred_df["time_idx"] = test_stats["time_idx"]
    for i, ct in enumerate(celltypes):
        pred_df[f"pred_prop__{ct}"] = test_stats["pred_prop"][:, i]
        pred_df[f"true_prop__{ct}"] = test_stats["true_prop"][:, i]
    for k in ("burden", "global", "resid_meso", "resid_xylem"):
        pred_df[f"pred_{k}"] = test_stats[f"pred_{k}"]
        pred_df[f"true_{k}"] = test_stats[f"true_{k}"]
    pred_df.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)
    with open(os.path.join(OUT_DIR, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(tm, f, indent=2, ensure_ascii=False)
    for k, filename in (("celltype_metrics", "test_celltype_metrics.csv"),
                        ("time_celltype_metrics", "test_time_celltype_metrics.csv"),
                        ("time_metrics", "test_time_metrics.csv")):
        pd.DataFrame(tm[k]).assign(method=ABLATION_NAME).to_csv(os.path.join(OUT_DIR, filename), index=False)
    print("[HELD-OUT TEST] macro CCC/Pearson/RMSE:", tm["celltype_mean_ccc"], tm["celltype_mean_pearson"], tm["celltype_mean_rmse"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--pseudo-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--ablation", choices=list(ABLATION_CONFIGS), default=ABLATION_NAME)
    parser.add_argument("--lambda-config", help="model_config.json from continuous-time full model")
    args = parser.parse_args()
    RANDOM_SEED, DATA_DIR, ABLATION_NAME = args.seed, args.pseudo_dir, args.ablation
    CELLTYPE_FILE = os.path.join(DATA_DIR, "celltypes_v2_residual.csv")
    ABLATION_CFG = ABLATION_CONFIGS[ABLATION_NAME]
    USE_TIME_ENCODER = ABLATION_CFG["use_time_encoder"]
    USE_CELLTYPE_WEIGHT = ABLATION_CFG["use_celltype_weight"]
    USE_INFECTION_AUXILIARY = ABLATION_CFG["use_infection_auxiliary"]
    LAMBDA_BURDEN, LAMBDA_GLOBAL, LAMBDA_RESID_MESO, LAMBDA_RESID_XYLEM, LAMBDA_DECOR = 0.3, 0.2, 0.3, 0.3, 0.1
    if args.lambda_config:
        with open(args.lambda_config, encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("time_encoding") != "continuous_hpi_div_48":
            raise ValueError("Use a continuous-time model configuration")
        q = cfg["selected_lambda_params"]
        LAMBDA_BURDEN, LAMBDA_GLOBAL = float(q["lambda_burden"]), float(q["lambda_global"])
        LAMBDA_RESID_MESO = LAMBDA_RESID_XYLEM = float(q["lambda_resid"])
        LAMBDA_DECOR = float(q["lambda_decor"])
    if not USE_INFECTION_AUXILIARY:
        LAMBDA_BURDEN = LAMBDA_GLOBAL = LAMBDA_RESID_MESO = LAMBDA_RESID_XYLEM = LAMBDA_DECOR = 0.0
    OUT_DIR = args.out_dir or os.path.join(ABLATION_BASE_OUT_DIR, ABLATION_NAME, f"seed_{RANDOM_SEED}")
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(RANDOM_SEED)
    main()
