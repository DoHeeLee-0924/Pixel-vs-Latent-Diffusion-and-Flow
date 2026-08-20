#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ============================================================
# 자동 생성 파일 — 직접 수정하지 말 것.
# 생성: make_center_v2_worker.py   원본: run_long_center_ddpm_generalized_v2.py
#
# 원본과 다른 점 (그리드 분할 병렬 실행용):
#   - EXPERIMENT_NAME 에 WORKER_TAG 를 붙여 모델 파일명 분리
#   - 결과 CSV / 완료 마커 분리 (같은 CSV 를 두 프로세스가 덮어쓰는 사고 방지)
#   - 담당 ratio 를 WORKER_RATIOS 환경변수로 지정
#   - 사전 점검(pre-check) 생략
# 하이퍼파라미터는 원본과 완전히 동일하다.
# ============================================================
"""Long-running experiment extracted from the original notebook.
Run from any directory by setting EXPERIMENT_ROOT to the project directory.
"""
import os, json, traceback
from datetime import datetime, timezone
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
try:
    from IPython.display import display
except Exception:
    def display(obj):
        print(obj)

# ===== Original notebook cell 2 =====
# ============================================================
# 0. 실행 옵션: Center_DDPM_Generalized strict 100k setting
# ============================================================
import os
from pathlib import Path
PROJECT_ROOT = Path(os.environ.get("EXPERIMENT_ROOT", Path.cwd())).expanduser().resolve()

RUN_GENERALIZED_EXPERIMENT = True
QUICK_MODE = False
RUN_HARD_DIGIT_BOOST_EXPERIMENT = False

SAVE_PATH = str(PROJECT_ROOT / "saved_models")
CACHE_PATH = str(PROJECT_ROOT / "eval_cache")
RESULT_PATH = str(PROJECT_ROOT / "experiment_results")
REPORT_OUT = str(PROJECT_ROOT / "report_outputs")
DATA_PATH = str(PROJECT_ROOT / "data")

os.makedirs(SAVE_PATH, exist_ok=True)
os.makedirs(CACHE_PATH, exist_ok=True)
os.makedirs(RESULT_PATH, exist_ok=True)
os.makedirs(REPORT_OUT, exist_ok=True)
os.makedirs(DATA_PATH, exist_ok=True)

CLF_PATH = f"{SAVE_PATH}/clf_unknown.pt"
UMAP_MODEL_PATH = f"{SAVE_PATH}/umap_model.joblib"

# ------------------------------------------------------------
# Strict experiment identity
# ------------------------------------------------------------
WORKER_TAG = os.environ.get("WORKER_TAG", "")
if not WORKER_TAG:
    raise SystemExit("WORKER_TAG 환경변수가 필요합니다 (예: WORKER_TAG=p3)")
EXPERIMENT_NAME = f"Center_DDPM_Generalized_100k_v2_{WORKER_TAG}"

# 기존 generalized_center_guidance_results.csv와 분리
GENERALIZED_RESULT_CSV = (
    f"{RESULT_PATH}/{EXPERIMENT_NAME}_results.csv"
)

HARD_DIGIT_RESULT_CSV = (
    f"{RESULT_PATH}/{EXPERIMENT_NAME}_hard_digit_results.csv"
)

# ------------------------------------------------------------
# Final generalized experiment setting
# ------------------------------------------------------------
_r = os.environ.get("WORKER_RATIOS", "")
if not _r:
    raise SystemExit("WORKER_RATIOS 환경변수가 필요합니다 (예: WORKER_RATIOS=0.3,0.2)")
RATIOS_FINAL = [round(float(x), 2) for x in _r.split(",")]
print("[WORKER] tag:", WORKER_TAG, "| 담당 ratios:", RATIOS_FINAL)
EXPERIMENT_SEEDS = [0, 42, 100, 777, 2026]
FINAL_LAMBDAS_WIDE = [0.2, 1.0, 2.0, 4.0, 6.0]

MAX_STEPS_FINAL = 100000
N_EVAL_PER_CLASS_FINAL = 100
N_PATHS_FINAL = 100
BATCH_SIZE_FINAL = 256

DDIM_STEPS_FINAL = 150
RF_NFE_FINAL = 80

# 기존 centerloss 계열과 맞추려면 radius_norm
# 더 안정적인 약한 guidance부터 확인하려면 plain으로 바꿔도 됨
GUIDANCE_MODE_FINAL = "radius_norm"

# 생성 샘플을 unknown으로 분리할 confidence threshold
UNKNOWN_THRESHOLD = 0.80

# UMAP cluster radius 기준
CLUSTER_RADIUS_QUANTILE = 0.90

print("EXPERIMENT_NAME:", EXPERIMENT_NAME)
print("RESULT CSV:", GENERALIZED_RESULT_CSV)
print("RUN_GENERALIZED_EXPERIMENT:", RUN_GENERALIZED_EXPERIMENT)
print("QUICK_MODE:", QUICK_MODE)
print("ratios:", RATIOS_FINAL)
print("seeds:", EXPERIMENT_SEEDS)
print("final_lambdas:", FINAL_LAMBDAS_WIDE)
print("max_steps:", MAX_STEPS_FINAL)
print("ddim_steps:", DDIM_STEPS_FINAL)
print("rf_nfe:", RF_NFE_FINAL)
print("n_eval_per_class:", N_EVAL_PER_CLASS_FINAL)
print("guidance_mode:", GUIDANCE_MODE_FINAL)

# ===== Original notebook cell 3 =====
# ============================================================
# 1. 라이브러리 및 기본 설정
# ============================================================

import os, time, math, random, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset

os.makedirs(SAVE_PATH, exist_ok=True)
os.makedirs(CACHE_PATH, exist_ok=True)
os.makedirs(RESULT_PATH, exist_ok=True)
os.makedirs(REPORT_OUT, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available. This notebook is designed for GPU execution.")

device = torch.device("cuda")
print("device:", device)

torch.backends.cudnn.benchmark = True

def set_experiment_seed(seed_value, deterministic=True):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

set_experiment_seed(42)

# ===== Original notebook cell 4 =====
# ============================================================
# 2. MNIST 데이터 로드
# ============================================================

tf = transforms.ToTensor()
train_set = datasets.MNIST(DATA_PATH, train=True, download=True, transform=tf)
test_set = datasets.MNIST(DATA_PATH, train=False, download=True, transform=tf)

dl_train_clf = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
dl_test_clf = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

print("train:", len(train_set), "test:", len(test_set))

# ===== Original notebook cell 5 =====
# ============================================================
# 3. Classifier 준비
# - 기존 clf_unknown.pt가 있으면 load
# - 없으면 간단히 MNIST classifier를 학습
# - unknown은 softmax confidence threshold로 분리
# ============================================================

class MNISTClassifierWithUnknown(nn.Module):
    def __init__(self, out_dim=11):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, out_dim)
        )
    def forward(self, x):
        return self.net(x)


def train_classifier_if_needed(clf_path=CLF_PATH, epochs=3, lr=1e-3):
    clf = MNISTClassifierWithUnknown(out_dim=11).to(device)

    if os.path.exists(clf_path):
        checkpoint = torch.load(clf_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        clf.load_state_dict(checkpoint)
        clf.eval()
        print("classifier loaded:", clf_path)
        return clf

    print("classifier file not found. Training a simple classifier...")
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)

    for ep in range(1, epochs + 1):
        clf.train()
        total_loss, total, correct = 0.0, 0, 0
        for x, y in dl_train_clf:
            x = x.to(device)
            y = y.to(device)
            logits = clf(x)
            loss = F.cross_entropy(logits[:, :10], y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)
            pred = logits[:, :10].argmax(1)
            correct += (pred == y).sum().item()
            total += x.size(0)
        print(f"epoch={ep}, loss={total_loss/total:.4f}, train_acc={correct/total*100:.2f}%")

    torch.save(clf.state_dict(), clf_path)
    print("classifier saved:", clf_path)
    clf.eval()
    return clf

clf = train_classifier_if_needed(CLF_PATH)
for p in clf.parameters():
    p.requires_grad = False

@torch.no_grad()
def minus11_to_01(x):
    return (x.clamp(-1, 1) + 1) / 2

@torch.no_grad()
def predict_generated_with_unknown_detail(x_gen, threshold=UNKNOWN_THRESHOLD):
    x01 = minus11_to_01(x_gen)
    logits = clf(x01)
    prob = torch.softmax(logits, dim=1)
    conf_0_9, pred_0_9 = prob[:, :10].max(dim=1)
    unknown_label = torch.full_like(pred_0_9, 10)
    final_pred = torch.where(conf_0_9 >= threshold, pred_0_9, unknown_label)
    return final_pred, conf_0_9, prob

# ===== Original notebook cell 6 =====
# ============================================================
# 4. UMAP latent space 준비
# - saved_models/umap_model.joblib, Z_train.npy 등이 있으면 load
# - 없으면 UMAP fit 후 저장
# ============================================================

import joblib
try:
    import umap
except ImportError:
    raise ImportError("umap-learn is required. Install with: pip install umap-learn")


def make_flat_numpy_dataset(ds):
    X, Y = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        X.append(x.view(-1).numpy())
        Y.append(y)
    return np.stack(X, axis=0), np.array(Y)

X_train_path = f"{SAVE_PATH}/X_train.npy"
y_train_path = f"{SAVE_PATH}/y_train.npy"
X_test_path = f"{SAVE_PATH}/X_test.npy"
y_test_path = f"{SAVE_PATH}/y_test.npy"
Z_train_path = f"{SAVE_PATH}/Z_train.npy"
Z_test_path = f"{SAVE_PATH}/Z_test.npy"
z_mu_path = f"{SAVE_PATH}/z_mu.npy"
z_std_path = f"{SAVE_PATH}/z_std.npy"

need_umap_fit = not all(os.path.exists(p) for p in [
    UMAP_MODEL_PATH, X_train_path, y_train_path, Z_train_path, Z_test_path, z_mu_path, z_std_path
])

if need_umap_fit:
    print("UMAP cache not found. Fitting UMAP...")
    X_train, y_train = make_flat_numpy_dataset(train_set)
    X_test, y_test = make_flat_numpy_dataset(test_set)

    umap_dim = 2
    umap_model = umap.UMAP(
        n_components=umap_dim,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42
    )

    t0 = time.time()
    Z_train = umap_model.fit_transform(X_train)
    Z_test = umap_model.transform(X_test)
    print("UMAP fit time:", time.time() - t0)

    z_mu = Z_train.mean(axis=0, keepdims=True)
    z_std = Z_train.std(axis=0, keepdims=True) + 1e-6

    joblib.dump(umap_model, UMAP_MODEL_PATH)
    np.save(X_train_path, X_train)
    np.save(y_train_path, y_train)
    np.save(X_test_path, X_test)
    np.save(y_test_path, y_test)
    np.save(Z_train_path, Z_train)
    np.save(Z_test_path, Z_test)
    np.save(z_mu_path, z_mu)
    np.save(z_std_path, z_std)
else:
    print("UMAP cache found. Loading UMAP...")
    umap_model = joblib.load(UMAP_MODEL_PATH)
    X_train = np.load(X_train_path)
    y_train = np.load(y_train_path)
    Z_train = np.load(Z_train_path)
    Z_test = np.load(Z_test_path)
    z_mu = np.load(z_mu_path)
    z_std = np.load(z_std_path)
    umap_dim = Z_train.shape[1]

Z_train_w = (Z_train - z_mu) / z_std
Z_test_w = (Z_test - z_mu) / z_std

Z_train_t = torch.tensor(Z_train_w, dtype=torch.float32)
Y_train_t = torch.tensor(y_train, dtype=torch.long)
ds_umap = TensorDataset(Z_train_t, Y_train_t)
dl_umap = DataLoader(ds_umap, batch_size=256, shuffle=True, num_workers=0, pin_memory=True)

print("UMAP dataset:", len(ds_umap), "latent dim:", umap_dim)

@torch.no_grad()
def umap_decode(z_w):
    z_np = z_w.detach().cpu().numpy()
    z_np = z_np * z_std + z_mu
    x_np = umap_model.inverse_transform(z_np)
    x_np = np.clip(x_np, 0, 1)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    x = x.view(-1, 1, 28, 28)
    return x * 2 - 1

# ===== Original notebook cell 7 =====
# ============================================================
# 5. 모델 및 sampling 함수 정의
# ============================================================

def sinusoidal_emb(t, dim=128):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / half)
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)

class CondMLP(nn.Module):
    def __init__(self, k, emb_dim=128, hidden=512):
        super().__init__()
        self.k = k
        self.yemb = nn.Embedding(10, emb_dim)
        self.temb = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim)
        )
        self.net = nn.Sequential(
            nn.Linear(k + emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, k)
        )

    def forward(self, z, t, y):
        emb = sinusoidal_emb(t, self.yemb.embedding_dim) + self.yemb(y)
        emb = self.temb(emb)
        inp = torch.cat([z, emb], dim=1)
        return self.net(inp)


def cosine_beta_schedule(T, s=0.008, device="cuda"):
    steps = T + 1
    x = torch.linspace(0, T, steps, device=device)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-4, 0.999)

T = 100
betas = cosine_beta_schedule(T, device=device)
alphas = 1 - betas
abar = torch.cumprod(alphas, dim=0)

def q_sample_vec(z0, t_idx, noise):
    a = abar[t_idx].view(-1, 1)
    return torch.sqrt(a) * z0 + torch.sqrt(1 - a) * noise

@torch.no_grad()
def ddim_sample_batch_vec(model, y, k, steps=150):
    model.eval()
    B = y.size(0)
    z = torch.randn(B, k, device=device)
    idx = torch.linspace(T - 1, 0, steps, device=device).long()

    for i in range(len(idx) - 1):
        ti = idx[i].item()
        tj = idx[i + 1].item()
        t = torch.full((B,), ti / (T - 1), device=device)
        eps = model(z, t, y)
        a_t = abar[ti]
        a_s = abar[tj]
        z0 = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        z = torch.sqrt(a_s) * z0 + torch.sqrt(1 - a_s) * eps

    return z


def rf_loss_vec(model, z1, y):
    B = z1.size(0)
    z0 = torch.randn_like(z1)
    t = torch.rand(B, device=device)
    zt = (1 - t).view(-1, 1) * z0 + t.view(-1, 1) * z1
    v_star = z1 - z0
    v_hat = model(zt, t, y)
    return F.mse_loss(v_hat, v_star)

@torch.no_grad()
def rf_sample_heun_batch_vec(model, y, k, nfe=80):
    model.eval()
    B = y.size(0)
    z = torch.randn(B, k, device=device)
    dt = 1.0 / nfe

    for i in range(nfe):
        t0 = torch.full((B,), i * dt, device=device)
        k1 = model(z, t0, y)
        z_e = z + dt * k1
        t1 = torch.full((B,), (i + 1) * dt, device=device)
        k2 = model(z_e, t1, y)
        z = z + 0.5 * dt * (k1 + k2)

    return z

# ===== Original notebook cell 8 =====
# ============================================================
# 6. UMAP class center / cluster 함수
# ============================================================

def compute_class_center_stats_w(Z_w, y_array, q=CLUSTER_RADIUS_QUANTILE):
    stats = {}

    for d in range(10):
        pts = Z_w[y_array == d]
        center = pts.mean(axis=0)
        dist = np.linalg.norm(pts - center, axis=1)
        radius = np.quantile(dist, q)
        stats[d] = {
            "center": center,
            "centroid": center,  # 기존 함수 호환용
            "radius": radius,
            "mean_dist": dist.mean(),
            "std_dist": dist.std()
        }

    centers = np.stack([stats[d]["center"] for d in range(10)], axis=0)
    radii = np.array([stats[d]["radius"] for d in range(10)])

    centers_t = torch.tensor(centers, dtype=torch.float32, device=device)
    radii_t = torch.tensor(radii, dtype=torch.float32, device=device)

    return stats, centers_t, radii_t


def compute_class_center_stats_from_indices(Z_w, y_array, indices, q=CLUSTER_RADIUS_QUANTILE):
    sub_Z = Z_w[indices]
    sub_y = y_array[indices]
    return compute_class_center_stats_w(sub_Z, sub_y, q=q)

cluster_stats, digit_centers_w, digit_radii_w = compute_class_center_stats_w(Z_train_w, y_train)

cluster_summary = pd.DataFrame([
    {
        "digit": d,
        "center_x": cluster_stats[d]["center"][0],
        "center_y": cluster_stats[d]["center"][1],
        "radius_90%": cluster_stats[d]["radius"],
        "mean_dist": cluster_stats[d]["mean_dist"],
        "std_dist": cluster_stats[d]["std_dist"],
    }
    for d in range(10)
])

display(cluster_summary.round(3))


def nearest_umap_cluster(z_original):
    centers_original = np.stack([cluster_stats[d]["center"] for d in range(10)], axis=0)
    centers_original = centers_original * z_std + z_mu
    dist = np.linalg.norm(z_original[:, None, :] - centers_original[None, :, :], axis=2)
    nearest = dist.argmin(axis=1)
    nearest_dist = dist.min(axis=1)
    return nearest, nearest_dist, dist


def make_reduced_umap_loader(Z_train_t, Y_train_t, ratio=1.0, batch_size=256, seed=42):
    rng = np.random.default_rng(seed)
    y_np = Y_train_t.numpy()
    indices = []

    for d in range(10):
        digit_idx = np.where(y_np == d)[0]
        n_keep = max(1, int(len(digit_idx) * ratio))
        selected = rng.choice(digit_idx, size=n_keep, replace=False)
        indices.extend(selected.tolist())

    indices = np.asarray(indices, dtype=np.int64)
    rng.shuffle(indices)

    ds_reduced = TensorDataset(Z_train_t[indices], Y_train_t[indices])
    generator = torch.Generator()
    generator.manual_seed(seed)

    dl_reduced = DataLoader(
        ds_reduced,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=generator
    )

    return dl_reduced, indices

# ===== Original notebook cell 9 =====
# ============================================================
# 7. UMAP center guidance loss
# ============================================================

def center_lambda_schedule(
    step,
    max_steps,
    final_lambda=1.0,
    start_ratio=0.40,
    end_ratio=0.60,
    final_ratio=0.90,
    warmup_base_ratio=0.20
):
    progress = step / max_steps
    base_lambda = final_lambda * warmup_base_ratio

    if progress < start_ratio:
        return 0.0
    elif progress < end_ratio:
        u = (progress - start_ratio) / (end_ratio - start_ratio)
        ramp = 0.5 - 0.5 * math.cos(math.pi * u)
        return base_lambda * ramp
    elif progress < final_ratio:
        return base_lambda
    else:
        return final_lambda


def center_guidance_loss(
    z0_hat,
    y,
    centers_t,
    radii_t=None,
    mode="plain",
    hard_digit_weight=None
):
    target_center = centers_t[y]

    if mode == "plain":
        loss_per_sample = ((z0_hat - target_center) ** 2).sum(dim=1)

    elif mode == "radius_norm":
        if radii_t is None:
            raise ValueError("radii_t is required for radius_norm mode.")
        target_radius = radii_t[y].clamp_min(1e-6).view(-1)
        dist = torch.norm(z0_hat - target_center, dim=1)
        loss_per_sample = (dist / target_radius) ** 2

    elif mode == "hard_digit_boost":
        loss_per_sample = ((z0_hat - target_center) ** 2).sum(dim=1)
        if hard_digit_weight is not None:
            weights = torch.ones_like(loss_per_sample)
            for digit, weight in hard_digit_weight.items():
                weights = torch.where(
                    y == int(digit),
                    torch.full_like(weights, float(weight)),
                    weights
                )
            loss_per_sample = loss_per_sample * weights

    else:
        raise ValueError("mode must be 'plain', 'radius_norm', or 'hard_digit_boost'.")

    return loss_per_sample.mean()

# ===== Original notebook cell 10 =====
# ============================================================
# 8. 학습 함수
# - train_ddpm_umap_generalized: DDPM_NoCenter / DDPM_CenterGuided 모두 지원
# - train_rf_umap_no_center: RF baseline
# ============================================================

def train_ddpm_umap_generalized(
    max_steps=100000,
    eval_every=20000,
    inverse_eval_every=50000,
    n_eval_per_class=100,
    ddim_steps=150,
    lr=2e-4,
    save_path=None,
    train_loader=None,
    centers_t=None,
    radii_t=None,
    use_center_guidance=False,
    final_lambda=1.0,
    guidance_mode="plain",
    hard_digit_weight=None,
    target_acc=0.95,
    use_inverse_eval=True
):
    k = umap_dim
    model = CondMLP(k=k, emb_dim=128, hidden=512).to(device)

    if save_path is not None and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
        model.eval()
        print(f"[LOAD] DDPM model loaded: {save_path}")
        return model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ema = EMA(model, decay=0.999)

    if train_loader is None:
        train_loader = dl_umap

    if use_center_guidance and centers_t is None:
        raise ValueError("centers_t is required when use_center_guidance=True.")

    it = iter(train_loader)
    train_time = 0.0

    for step in range(1, max_steps + 1):
        try:
            z, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            z, y = next(it)

        z = z.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        B = z.size(0)

        t0 = time.time()
        ti = torch.randint(0, T, (B,), device=device)
        t = ti.float() / (T - 1)
        eps = torch.randn_like(z)
        zt = q_sample_vec(z, ti, eps)

        eps_hat = model(zt, t, y)
        loss_ddpm = F.mse_loss(eps_hat, eps)

        loss_center = torch.tensor(0.0, device=device)
        lambda_center = 0.0

        if use_center_guidance:
            a = abar[ti].view(-1, 1)
            z0_hat = (zt - torch.sqrt(1 - a) * eps_hat) / torch.sqrt(a)

            loss_center = center_guidance_loss(
                z0_hat=z0_hat,
                y=y,
                centers_t=centers_t,
                radii_t=radii_t,
                mode=guidance_mode,
                hard_digit_weight=hard_digit_weight
            )

            lambda_center = center_lambda_schedule(
                step=step,
                max_steps=max_steps,
                final_lambda=final_lambda,
                start_ratio=0.40,
                end_ratio=0.60,
                final_ratio=0.90,
                warmup_base_ratio=0.20
            )

        loss = loss_ddpm + lambda_center * loss_center

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        ema.update(model)

        train_time += time.time() - t0

        if step % eval_every == 0:
            print(
                f"[DDPM] step={step} | "
                f"loss_ddpm={loss_ddpm.item():.4f} | "
                f"loss_center={loss_center.item():.4f} | "
                f"lambda={lambda_center:.4f} | "
                f"time={train_time:.1f}s"
            )

        if use_inverse_eval and step % inverse_eval_every == 0:
            model_ema = CondMLP(k=k, emb_dim=128, hidden=512).to(device)
            ema.copy_to(model_ema)
            model_ema.eval()

            acc = gen_clf_accuracy_umap(
                sample_batch_fn=lambda yb: ddim_sample_batch_vec(model_ema, yb, k=umap_dim, steps=ddim_steps),
                n_per_class=n_eval_per_class,
                batch=100
            ) * 100

            print(f"DDPM inverse accuracy = {acc:.2f}%")

            if save_path is not None:
                torch.save(model_ema.state_dict(), save_path)
                print(f"[SAVE] {save_path}")

            if acc >= target_acc * 100:
                print("Target accuracy reached.")
                return model_ema

    model_ema = CondMLP(k=k, emb_dim=128, hidden=512).to(device)
    ema.copy_to(model_ema)
    model_ema.eval()

    if save_path is not None:
        torch.save(model_ema.state_dict(), save_path)
        print(f"[SAVE] final model: {save_path}")

    return model_ema


def train_rf_umap_no_center(
    target_acc=0.95,
    max_steps=100000,
    eval_every=20000,
    inverse_eval_every=50000,
    n_eval_per_class=100,
    rf_nfe=80,
    lr=2e-4,
    use_inverse_eval=True,
    save_path=None,
    train_loader=None
):
    k = umap_dim
    model = CondMLP(k=k, emb_dim=128, hidden=512).to(device)

    if save_path is not None and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
        model.eval()
        print(f"[LOAD] RF model loaded: {save_path}")
        return model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    if train_loader is None:
        train_loader = dl_umap

    it = iter(train_loader)
    train_time = 0.0

    for step in range(1, max_steps + 1):
        try:
            z, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            z, y = next(it)

        z = z.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        t0 = time.time()
        loss = rf_loss_vec(model, z, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        train_time += time.time() - t0

        if step % eval_every == 0:
            print(f"[RF] step={step} | loss={loss.item():.4f} | time={train_time:.1f}s")

        if use_inverse_eval and step % inverse_eval_every == 0:
            acc = gen_clf_accuracy_umap(
                sample_batch_fn=lambda yb: rf_sample_heun_batch_vec(model, yb, k=umap_dim, nfe=rf_nfe),
                n_per_class=n_eval_per_class,
                batch=100
            ) * 100
            print(f"RF inverse accuracy = {acc:.2f}%")

            if save_path is not None:
                torch.save(model.state_dict(), save_path)
                print(f"[SAVE] {save_path}")

            if acc >= target_acc * 100:
                print("Target accuracy reached.")
                model.eval()
                return model

    if save_path is not None:
        torch.save(model.state_dict(), save_path)
        print(f"[SAVE] final RF model: {save_path}")

    model.eval()
    return model


@torch.no_grad()
def gen_clf_accuracy_umap(sample_batch_fn, n_per_class=50, batch=100):
    clf.eval()
    total, correct = 0, 0
    for digit in range(10):
        remain = n_per_class
        while remain > 0:
            b = min(batch, remain)
            y = torch.full((b,), digit, device=device, dtype=torch.long)
            z = sample_batch_fn(y)
            x = umap_decode(z)
            x01 = minus11_to_01(x)
            pred = clf(x01)[:, :10].argmax(1)
            correct += (pred == y).sum().item()
            total += b
            remain -= b
    return correct / total

# ===== Original notebook cell 11 =====
# ============================================================
# 9. 경로 분석 함수
# ============================================================

@torch.no_grad()
def ddim_sample_path_vec(model, y, k, steps=150, save_every=15):
    model.eval()
    B = y.size(0)
    z = torch.randn(B, k, device=device)
    path = []
    idx = torch.linspace(T - 1, 0, steps, device=device).long()

    for i in range(len(idx) - 1):
        if i % save_every == 0:
            path.append(z.detach().clone())
        ti = idx[i].item()
        tj = idx[i + 1].item()
        t = torch.full((B,), ti / (T - 1), device=device)
        eps = model(z, t, y)
        a_t = abar[ti]
        a_s = abar[tj]
        z0 = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        z = torch.sqrt(a_s) * z0 + torch.sqrt(1 - a_s) * eps

    path.append(z.detach().clone())
    return torch.stack(path, dim=0)

@torch.no_grad()
def rf_sample_path_vec(model, y, k, nfe=80, save_every=8):
    model.eval()
    B = y.size(0)
    z = torch.randn(B, k, device=device)
    path = []
    dt = 1.0 / nfe

    for i in range(nfe):
        if i % save_every == 0:
            path.append(z.detach().clone())
        t0 = torch.full((B,), i * dt, device=device)
        k1 = model(z, t0, y)
        z_e = z + dt * k1
        t1 = torch.full((B,), (i + 1) * dt, device=device)
        k2 = model(z_e, t1, y)
        z = z + 0.5 * dt * (k1 + k2)

    path.append(z.detach().clone())
    return torch.stack(path, dim=0)


def path_metrics_from_array(path_original, target_digit):
    T_path, B, _ = path_original.shape

    target_center_w = cluster_stats[target_digit]["center"]
    target_center = target_center_w * z_std.squeeze(0) + z_mu.squeeze(0)
    target_radius = cluster_stats[target_digit]["radius"] * float(np.mean(z_std))

    rows = []
    for i in range(B):
        p = path_original[:, i, :]
        segment_lengths = np.linalg.norm(p[1:] - p[:-1], axis=1)
        path_length = segment_lengths.sum()
        direct_distance = np.linalg.norm(p[-1] - p[0])
        tortuosity = path_length / (direct_distance + 1e-8)
        final_to_target = np.linalg.norm(p[-1] - target_center)
        start_to_target = np.linalg.norm(p[0] - target_center)
        improvement = start_to_target - final_to_target
        in_target_cluster = final_to_target <= target_radius

        rows.append({
            "target_digit": target_digit,
            "path_id": i,
            "path_length": path_length,
            "direct_distance": direct_distance,
            "tortuosity": tortuosity,
            "start_to_target": start_to_target,
            "final_to_target": final_to_target,
            "improvement_to_target": improvement,
            "in_target_cluster": in_target_cluster
        })

    return pd.DataFrame(rows)

@torch.no_grad()
def collect_generation_path_metrics(model, model_type="ddpm", n_paths=100, ddim_steps=150, rf_nfe=80):
    all_rows = []

    for digit in range(10):
        y = torch.full((n_paths,), digit, device=device, dtype=torch.long)

        if model_type == "ddpm":
            path_w = ddim_sample_path_vec(model, y, k=umap_dim, steps=ddim_steps)
        elif model_type == "rf":
            path_w = rf_sample_path_vec(model, y, k=umap_dim, nfe=rf_nfe)
        else:
            raise ValueError("model_type must be 'ddpm' or 'rf'.")

        path_original = path_w.detach().cpu().numpy() * z_std + z_mu
        digit_metrics = path_metrics_from_array(path_original, target_digit=digit)
        digit_metrics["model"] = model_type.upper()
        all_rows.append(digit_metrics)

    return pd.concat(all_rows, ignore_index=True)

# ===== Original notebook cell 12 =====
# ============================================================
# 10. 생성 품질 및 경로 평가 함수
# ============================================================

@torch.no_grad()
def evaluate_generated_quality_generalized(
    model,
    model_type,
    n_per_class=100,
    batch=100,
    threshold=UNKNOWN_THRESHOLD,
    ddim_steps=150,
    rf_nfe=80
):
    rows = []
    model.eval()
    clf.eval()

    for digit in range(10):
        remain = n_per_class
        while remain > 0:
            b = min(batch, remain)
            y = torch.full((b,), digit, device=device, dtype=torch.long)

            if model_type in ["ddpm", "DDPM_NoCenter", "DDPM_CenterGuided"]:
                z_w = ddim_sample_batch_vec(model, y, k=umap_dim, steps=ddim_steps)
            elif model_type in ["rf", "RF_NoCenter"]:
                z_w = rf_sample_heun_batch_vec(model, y, k=umap_dim, nfe=rf_nfe)
            else:
                raise ValueError("Unknown model_type")

            z_original = z_w.detach().cpu().numpy() * z_std + z_mu
            x_gen = umap_decode(z_w)

            final_pred, conf, prob = predict_generated_with_unknown_detail(x_gen, threshold=threshold)
            pred_np = final_pred.detach().cpu().numpy()
            conf_np = conf.detach().cpu().numpy()
            nearest, nearest_dist, _ = nearest_umap_cluster(z_original)

            for i in range(b):
                target_center_w = cluster_stats[digit]["center"]
                target_center = target_center_w * z_std.squeeze(0) + z_mu.squeeze(0)
                target_radius = cluster_stats[digit]["radius"] * float(np.mean(z_std))

                target_dist = np.linalg.norm(z_original[i] - target_center)
                in_target_cluster = target_dist <= target_radius

                if pred_np[i] == 10:
                    status = "unknown"
                elif pred_np[i] == digit:
                    status = "correct"
                else:
                    status = "wrong"

                rows.append({
                    "target_digit": digit,
                    "pred_digit": int(pred_np[i]),
                    "status": status,
                    "confidence": float(conf_np[i]),
                    "nearest_cluster": int(nearest[i]),
                    "nearest_cluster_dist": float(nearest_dist[i]),
                    "target_cluster_dist": float(target_dist),
                    "in_target_cluster": bool(in_target_cluster)
                })

            remain -= b

    df = pd.DataFrame(rows)
    summary = {
        "accuracy": (df["status"] == "correct").mean() * 100,
        "wrong_rate": (df["status"] == "wrong").mean() * 100,
        "unknown_rate": (df["status"] == "unknown").mean() * 100,
        "in_target_cluster_rate": df["in_target_cluster"].mean() * 100,
        "mean_confidence": df["confidence"].mean(),
        "mean_target_cluster_dist": df["target_cluster_dist"].mean(),
        "mean_nearest_cluster_dist": df["nearest_cluster_dist"].mean()
    }
    return summary, df

@torch.no_grad()
def evaluate_path_generalized(model, model_type, n_paths=100, ddim_steps=150, rf_nfe=80):
    if model_type in ["ddpm", "DDPM_NoCenter", "DDPM_CenterGuided"]:
        metrics = collect_generation_path_metrics(model, model_type="ddpm", n_paths=n_paths, ddim_steps=ddim_steps)
    elif model_type in ["rf", "RF_NoCenter"]:
        metrics = collect_generation_path_metrics(model, model_type="rf", n_paths=n_paths, rf_nfe=rf_nfe)
    else:
        raise ValueError("Unknown model_type")

    summary = {
        "mean_path_length": metrics["path_length"].mean(),
        "mean_tortuosity": metrics["tortuosity"].mean(),
        "mean_final_to_target": metrics["final_to_target"].mean(),
        "in_target_path_cluster_rate": metrics["in_target_cluster"].mean() * 100,
        "mean_improvement_to_target": metrics["improvement_to_target"].mean()
    }
    return summary, metrics

# ===== Original notebook cell 13 =====
# ============================================================
# 11. 일반화 실험 Runner: strict key version
# - max_steps, ddim_steps, rf_nfe, n_eval_per_class까지 key에 포함
# - 10k / 100k 결과 섞임 방지
# - CSV에 model_path 저장
# - CSV 기록 없이 model file만 남은 경우 orphan backup 후 재학습
# ============================================================

def make_generalized_key(
    model_name,
    ratio,
    seed,
    final_lambda,
    guidance_mode,
    max_steps,
    ddim_steps,
    rf_nfe,
    n_eval_per_class,
    experiment_name
):
    return (
        str(model_name),
        round(float(ratio), 3),
        int(seed),
        round(float(final_lambda), 4),
        str(guidance_mode),
        int(max_steps),
        int(ddim_steps),
        int(rf_nfe),
        int(n_eval_per_class),
        str(experiment_name)
    )


def load_generalized_completed_keys(result_csv):
    if not os.path.exists(result_csv):
        print("[INFO] Result CSV not found. Starting fresh:", result_csv)
        return pd.DataFrame(), set()

    df = pd.read_csv(result_csv)

    required_cols = {
        "model",
        "ratio",
        "seed",
        "final_lambda",
        "guidance_mode",
        "max_steps",
        "ddim_steps",
        "rf_nfe",
        "n_eval_per_class",
        "experiment_name"
    }

    if not required_cols.issubset(df.columns):
        backup = result_csv.replace(".csv", "_old_format_backup.csv")
        df.to_csv(backup, index=False, encoding="utf-8-sig")
        print("[WARN] Old-format CSV backed up:", backup)
        print("[WARN] This CSV does not contain strict experiment keys.")
        print("[INFO] Starting fresh to prevent 10k/100k result mixing.")
        return pd.DataFrame(), set()

    keys = {
        make_generalized_key(
            r.model,
            r.ratio,
            r.seed,
            r.final_lambda,
            r.guidance_mode,
            r.max_steps,
            r.ddim_steps,
            r.rf_nfe,
            r.n_eval_per_class,
            r.experiment_name
        )
        for r in df.itertuples()
    }

    print(f"[INFO] Loaded completed keys: {len(keys)} from {result_csv}")
    return df, keys


def save_generalized_rows(rows, result_csv):
    df = pd.DataFrame(rows)

    if len(df):
        df = (
            df
            .drop_duplicates(
                subset=[
                    "experiment_name",
                    "model",
                    "ratio",
                    "seed",
                    "final_lambda",
                    "guidance_mode",
                    "max_steps",
                    "ddim_steps",
                    "rf_nfe",
                    "n_eval_per_class"
                ],
                keep="last"
            )
            .sort_values(
                [
                    "experiment_name",
                    "ratio",
                    "seed",
                    "model",
                    "final_lambda"
                ],
                ascending=[True, False, True, True, True]
            )
            .reset_index(drop=True)
        )

    df.to_csv(result_csv, index=False, encoding="utf-8-sig")
    return df


def backup_orphan_model_if_needed(model_path, key_completed=False):
    """
    strict CSV 결과가 없는데 model file만 존재하면 partial/interrupted checkpoint일 수 있음.
    이 경우 train function이 파일을 load하고 바로 return하는 것을 막기 위해 backup 처리한다.
    """
    if key_completed:
        return

    if os.path.exists(model_path):
        base, ext = os.path.splitext(model_path)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = f"{base}_orphan_no_csv_{timestamp}{ext}"
        os.rename(model_path, backup_path)
        print("[WARN] Existing model file without strict CSV result was backed up.")
        print("       old:", model_path)
        print("       new:", backup_path)


def append_quality_and_path_summary(
    model,
    model_name,
    n_eval_per_class,
    n_paths,
    ddim_steps,
    rf_nfe
):
    quality_summary, _ = evaluate_generated_quality_generalized(
        model,
        model_type=model_name,
        n_per_class=n_eval_per_class,
        ddim_steps=ddim_steps,
        rf_nfe=rf_nfe
    )

    path_summary, _ = evaluate_path_generalized(
        model,
        model_type=model_name,
        n_paths=n_paths,
        ddim_steps=ddim_steps,
        rf_nfe=rf_nfe
    )

    return {**quality_summary, **path_summary}


def run_generalized_center_guidance_experiment(
    ratios,
    seeds,
    final_lambdas,
    guidance_mode="radius_norm",
    max_steps=100000,
    n_eval_per_class=100,
    n_paths=100,
    batch_size=256,
    skip_existing_train=True,
    result_csv=GENERALIZED_RESULT_CSV,
    hard_digit_weight=None,
    ddim_steps=150,
    rf_nfe=80,
    experiment_name=EXPERIMENT_NAME
):
    old_df, completed = load_generalized_completed_keys(result_csv)
    rows = old_df.to_dict("records") if len(old_df) else []

    for ratio in ratios:
        ratio = round(float(ratio), 2)
        ratio_tag = int(round(ratio * 100))

        for seed in seeds:
            set_experiment_seed(seed)

            train_loader_r, indices_r = make_reduced_umap_loader(
                Z_train_t,
                Y_train_t,
                ratio=ratio,
                batch_size=batch_size,
                seed=seed
            )

            center_stats_r, centers_r, radii_r = compute_class_center_stats_from_indices(
                Z_train_w,
                y_train,
                indices_r,
                q=CLUSTER_RADIUS_QUANTILE
            )

            n_train = len(indices_r)

            print("\n" + "=" * 100)
            print(f"ratio={ratio:.2f}, seed={seed}, n_train={n_train}")
            print(
                f"max_steps={max_steps}, ddim_steps={ddim_steps}, "
                f"rf_nfe={rf_nfe}, n_eval_per_class={n_eval_per_class}, "
                f"guidance_mode={guidance_mode}"
            )
            print("=" * 100)

            # ------------------------------------------------
            # A. RF_NoCenter
            # ------------------------------------------------
            model_name = "RF_NoCenter"
            final_lambda_value = 0.0
            model_guidance_mode = "none"

            key = make_generalized_key(
                model_name,
                ratio,
                seed,
                final_lambda_value,
                model_guidance_mode,
                max_steps,
                ddim_steps,
                rf_nfe,
                n_eval_per_class,
                experiment_name
            )

            rf_path = (
                f"{SAVE_PATH}/{experiment_name}_"
                f"rf_nocenter_ratio{ratio_tag}_seed{seed}_"
                f"steps{max_steps}_nfe{rf_nfe}.pt"
            )

            if key not in completed:
                backup_orphan_model_if_needed(rf_path, key_completed=False)

                set_experiment_seed(seed + 100000 + ratio_tag)
                rf_model = train_rf_umap_no_center(
                    target_acc=0.999,
                    max_steps=max_steps,
                    eval_every=max(10000, max_steps // 5),
                    inverse_eval_every=max(50000, max_steps // 2),
                    n_eval_per_class=n_eval_per_class,
                    rf_nfe=rf_nfe,
                    lr=2e-4,
                    use_inverse_eval=True,
                    save_path=rf_path,
                    train_loader=train_loader_r
                )

                result_summary = append_quality_and_path_summary(
                    rf_model,
                    model_name,
                    n_eval_per_class,
                    n_paths,
                    ddim_steps,
                    rf_nfe
                )

                rows.append({
                    "experiment_name": experiment_name,
                    "model": model_name,
                    "ratio": ratio,
                    "n_train": n_train,
                    "seed": seed,
                    "final_lambda": final_lambda_value,
                    "guidance_mode": model_guidance_mode,
                    "max_steps": max_steps,
                    "ddim_steps": ddim_steps,
                    "rf_nfe": rf_nfe,
                    "n_eval_per_class": n_eval_per_class,
                    "n_paths": n_paths,
                    "model_path": rf_path,
                    **result_summary
                })

                completed.add(key)
                save_generalized_rows(rows, result_csv)

            else:
                print(
                    f"[SKIP] {model_name} completed | "
                    f"ratio={ratio}, seed={seed}, "
                    f"max_steps={max_steps}, rf_nfe={rf_nfe}, "
                    f"n_eval_per_class={n_eval_per_class}"
                )

            # ------------------------------------------------
            # B. DDPM_NoCenter
            # ------------------------------------------------
            model_name = "DDPM_NoCenter"
            final_lambda_value = 0.0
            model_guidance_mode = "none"

            key = make_generalized_key(
                model_name,
                ratio,
                seed,
                final_lambda_value,
                model_guidance_mode,
                max_steps,
                ddim_steps,
                rf_nfe,
                n_eval_per_class,
                experiment_name
            )

            ddpm_no_path = (
                f"{SAVE_PATH}/{experiment_name}_"
                f"ddpm_nocenter_ratio{ratio_tag}_seed{seed}_"
                f"steps{max_steps}_ddim{ddim_steps}.pt"
            )

            if key not in completed:
                backup_orphan_model_if_needed(ddpm_no_path, key_completed=False)

                set_experiment_seed(seed + 200000 + ratio_tag)
                ddpm_no_model = train_ddpm_umap_generalized(
                    max_steps=max_steps,
                    eval_every=max(10000, max_steps // 5),
                    inverse_eval_every=max(50000, max_steps // 2),
                    n_eval_per_class=n_eval_per_class,
                    ddim_steps=ddim_steps,
                    lr=2e-4,
                    save_path=ddpm_no_path,
                    train_loader=train_loader_r,
                    centers_t=None,
                    radii_t=None,
                    use_center_guidance=False,
                    final_lambda=0.0,
                    guidance_mode="none",
                    hard_digit_weight=None,
                    target_acc=0.999,
                    use_inverse_eval=True
                )

                result_summary = append_quality_and_path_summary(
                    ddpm_no_model,
                    model_name,
                    n_eval_per_class,
                    n_paths,
                    ddim_steps,
                    rf_nfe
                )

                rows.append({
                    "experiment_name": experiment_name,
                    "model": model_name,
                    "ratio": ratio,
                    "n_train": n_train,
                    "seed": seed,
                    "final_lambda": final_lambda_value,
                    "guidance_mode": model_guidance_mode,
                    "max_steps": max_steps,
                    "ddim_steps": ddim_steps,
                    "rf_nfe": rf_nfe,
                    "n_eval_per_class": n_eval_per_class,
                    "n_paths": n_paths,
                    "model_path": ddpm_no_path,
                    **result_summary
                })

                completed.add(key)
                save_generalized_rows(rows, result_csv)

            else:
                print(
                    f"[SKIP] {model_name} completed | "
                    f"ratio={ratio}, seed={seed}, "
                    f"max_steps={max_steps}, ddim_steps={ddim_steps}, "
                    f"n_eval_per_class={n_eval_per_class}"
                )

            # ------------------------------------------------
            # C. DDPM_CenterGuided
            # ------------------------------------------------
            for final_lambda in final_lambdas:
                model_name = "DDPM_CenterGuided"

                key = make_generalized_key(
                    model_name,
                    ratio,
                    seed,
                    final_lambda,
                    guidance_mode,
                    max_steps,
                    ddim_steps,
                    rf_nfe,
                    n_eval_per_class,
                    experiment_name
                )

                lambda_tag = str(final_lambda).replace(".", "p")

                ddpm_center_path = (
                    f"{SAVE_PATH}/{experiment_name}_"
                    f"ddpm_centerguided_ratio{ratio_tag}_seed{seed}_"
                    f"lambda{lambda_tag}_{guidance_mode}_"
                    f"steps{max_steps}_ddim{ddim_steps}.pt"
                )

                if key in completed:
                    print(
                        f"[SKIP] {model_name} completed | "
                        f"ratio={ratio}, seed={seed}, "
                        f"lambda={final_lambda}, mode={guidance_mode}, "
                        f"max_steps={max_steps}, ddim_steps={ddim_steps}, "
                        f"n_eval_per_class={n_eval_per_class}"
                    )
                    continue

                backup_orphan_model_if_needed(ddpm_center_path, key_completed=False)

                set_experiment_seed(seed + 300000 + ratio_tag + int(final_lambda * 1000))
                ddpm_center_model = train_ddpm_umap_generalized(
                    max_steps=max_steps,
                    eval_every=max(10000, max_steps // 5),
                    inverse_eval_every=max(50000, max_steps // 2),
                    n_eval_per_class=n_eval_per_class,
                    ddim_steps=ddim_steps,
                    lr=2e-4,
                    save_path=ddpm_center_path,
                    train_loader=train_loader_r,
                    centers_t=centers_r,
                    radii_t=radii_r,
                    use_center_guidance=True,
                    final_lambda=final_lambda,
                    guidance_mode=guidance_mode,
                    hard_digit_weight=hard_digit_weight,
                    target_acc=0.999,
                    use_inverse_eval=True
                )

                result_summary = append_quality_and_path_summary(
                    ddpm_center_model,
                    model_name,
                    n_eval_per_class,
                    n_paths,
                    ddim_steps,
                    rf_nfe
                )

                rows.append({
                    "experiment_name": experiment_name,
                    "model": model_name,
                    "ratio": ratio,
                    "n_train": n_train,
                    "seed": seed,
                    "final_lambda": float(final_lambda),
                    "guidance_mode": guidance_mode,
                    "max_steps": max_steps,
                    "ddim_steps": ddim_steps,
                    "rf_nfe": rf_nfe,
                    "n_eval_per_class": n_eval_per_class,
                    "n_paths": n_paths,
                    "model_path": ddpm_center_path,
                    **result_summary
                })

                completed.add(key)
                save_generalized_rows(rows, result_csv)

                print(
                    f"[RESULT SAVED] ratio={ratio}, seed={seed}, "
                    f"lambda={final_lambda}, mode={guidance_mode}, "
                    f"max_steps={max_steps}"
                )

    return save_generalized_rows(rows, result_csv)

# ===== Original notebook cell 15 =====
# ============================================================
# Check old result CSV format
# ============================================================

old_csv_candidates = [
    f"{RESULT_PATH}/generalized_center_guidance_results.csv",
    f"{RESULT_PATH}/generalized_center_guidance_100k_results.csv",
    f"{RESULT_PATH}/Center_DDPM_Generalized_100k_v2_results.csv",
]

for csv_path in old_csv_candidates:
    print("\n" + "=" * 80)
    print("CSV:", csv_path)
    print("exists:", os.path.exists(csv_path))

    if os.path.exists(csv_path):
        temp_df = pd.read_csv(csv_path)
        print("columns:", list(temp_df.columns))
        print("rows:", len(temp_df))
        display(temp_df.head())

# ===== Original notebook cell 17 =====
# ============================================================
# Pre-check: saved model accuracy before generalized experiment
# ============================================================

@torch.no_grad()
def evaluate_saved_umap_model_accuracy(
    model_path,
    model_type,
    n_per_class=100,
    ddim_steps=150,
    rf_nfe=80,
    batch=100
):
    if not os.path.exists(model_path):
        print(f"[SKIP] model not found: {model_path}")
        return None

    model = CondMLP(k=umap_dim, emb_dim=128, hidden=512).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    if model_type.lower() == "ddpm":
        acc = gen_clf_accuracy_umap(
            sample_batch_fn=lambda yb: ddim_sample_batch_vec(
                model,
                yb,
                k=umap_dim,
                steps=ddim_steps
            ),
            n_per_class=n_per_class,
            batch=batch
        ) * 100

    elif model_type.lower() == "rf":
        acc = gen_clf_accuracy_umap(
            sample_batch_fn=lambda yb: rf_sample_heun_batch_vec(
                model,
                yb,
                k=umap_dim,
                nfe=rf_nfe
            ),
            n_per_class=n_per_class,
            batch=batch
        ) * 100

    else:
        raise ValueError("model_type must be 'ddpm' or 'rf'.")

    print(f"[PRE-CHECK] {model_type.upper()} | {model_path} | accuracy={acc:.2f}%")
    return acc


precheck_models = [
    {
        "name": "DDPM existing centerloss",
        "path": f"{SAVE_PATH}/ddpm_umap_centerloss.pt",
        "type": "ddpm"
    },
    {
        "name": "RF existing centerloss",
        "path": f"{SAVE_PATH}/rf_umap_centerloss.pt",
        "type": "rf"
    },
    {
        "name": "DDPM strict v2 NoCenter ratio100 seed0",
        "path": f"{SAVE_PATH}/{EXPERIMENT_NAME}_ddpm_nocenter_ratio100_seed0_steps{MAX_STEPS_FINAL}_ddim{DDIM_STEPS_FINAL}.pt",
        "type": "ddpm"
    },
    {
        "name": "RF strict v2 NoCenter ratio100 seed0",
        "path": f"{SAVE_PATH}/{EXPERIMENT_NAME}_rf_nocenter_ratio100_seed0_steps{MAX_STEPS_FINAL}_nfe{RF_NFE_FINAL}.pt",
        "type": "rf"
    },
]

precheck_models = []   # [WORKER] 시작 지연 방지를 위해 사전 점검 생략
precheck_rows = []

print("=" * 90)
print("Pre-check accuracy before generalized experiment")
print("=" * 90)

for item in precheck_models:
    acc = evaluate_saved_umap_model_accuracy(
        model_path=item["path"],
        model_type=item["type"],
        n_per_class=N_EVAL_PER_CLASS_FINAL,
        ddim_steps=DDIM_STEPS_FINAL,
        rf_nfe=RF_NFE_FINAL,
        batch=100
    )

    precheck_rows.append({
        "experiment_name": EXPERIMENT_NAME,
        "name": item["name"],
        "model_type": item["type"],
        "path": item["path"],
        "max_steps": MAX_STEPS_FINAL,
        "ddim_steps": DDIM_STEPS_FINAL,
        "rf_nfe": RF_NFE_FINAL,
        "n_eval_per_class": N_EVAL_PER_CLASS_FINAL,
        "accuracy": acc
    })

precheck_accuracy_df = pd.DataFrame(precheck_rows)
display(precheck_accuracy_df)

precheck_out = f"{RESULT_PATH}/{EXPERIMENT_NAME}_precheck_saved_model_accuracy.csv"
precheck_accuracy_df.to_csv(precheck_out, index=False, encoding="utf-8-sig")
print("saved:", precheck_out)

# ===== Original notebook cell 18 =====
# ============================================================
# 12. 일반화 실험 실행: strict 100k v2
# ============================================================

if RUN_GENERALIZED_EXPERIMENT:
    ratios = RATIOS_FINAL
    seeds = EXPERIMENT_SEEDS
    final_lambdas = FINAL_LAMBDAS_WIDE
    max_steps = MAX_STEPS_FINAL
    n_eval_per_class = N_EVAL_PER_CLASS_FINAL
    n_paths = N_PATHS_FINAL
    batch_size = BATCH_SIZE_FINAL
    ddim_steps = DDIM_STEPS_FINAL
    rf_nfe = RF_NFE_FINAL
    guidance_mode = GUIDANCE_MODE_FINAL

    print("EXPERIMENT_NAME:", EXPERIMENT_NAME)
    print("RESULT CSV:", GENERALIZED_RESULT_CSV)
    print("ratios:", ratios)
    print("seeds:", seeds)
    print("final_lambdas:", final_lambdas)
    print("max_steps:", max_steps)
    print("ddim_steps:", ddim_steps)
    print("rf_nfe:", rf_nfe)
    print("n_eval_per_class:", n_eval_per_class)
    print("guidance_mode:", guidance_mode)

    generalized_results = run_generalized_center_guidance_experiment(
        ratios=ratios,
        seeds=seeds,
        final_lambdas=final_lambdas,
        guidance_mode=guidance_mode,
        max_steps=max_steps,
        n_eval_per_class=n_eval_per_class,
        n_paths=n_paths,
        batch_size=batch_size,
        skip_existing_train=True,
        result_csv=GENERALIZED_RESULT_CSV,
        hard_digit_weight=None,
        ddim_steps=ddim_steps,
        rf_nfe=rf_nfe,
        experiment_name=EXPERIMENT_NAME
    )

    display(generalized_results.round(4))
else:
    print("RUN_GENERALIZED_EXPERIMENT=False")

# ===== Completion marker =====
marker_path = os.path.join(RESULT_PATH, f"center_ddpm_generalized_v2_{WORKER_TAG}.done.json")
os.makedirs(os.path.dirname(marker_path), exist_ok=True)
with open(marker_path, "w", encoding="utf-8") as f:
    json.dump({
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "script": os.path.basename(__file__),
        "experiment_root": str(PROJECT_ROOT),
    }, f, ensure_ascii=False, indent=2)
print("[COMPLETED]", marker_path, flush=True)
