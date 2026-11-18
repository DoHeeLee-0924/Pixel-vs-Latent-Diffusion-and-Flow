#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
import os

from pathlib import Path
PROJECT_ROOT = Path(os.environ.get("EXPERIMENT_ROOT", Path.cwd())).expanduser().resolve()
RUN_TRAIN_MAIN_MODELS = False
RUN_GENERATED_ANALYSIS = False
RUN_PATH_ANALYSIS = False
RUN_REDUCED_DATA_EXPERIMENTS = True
RUN_GENERALIZATION_STATISTICS = True

QUICK_MODE = False   # 먼저 True로 구조 확인 후, 최종 실험은 False

SAVE_PATH = str(PROJECT_ROOT / "saved_models")
CACHE_PATH = str(PROJECT_ROOT / "eval_cache")
RESULT_PATH = str(PROJECT_ROOT / "experiment_results")

# 모델 및 캐시 파일 경로
DDPM_CENTER_PATH = f"{SAVE_PATH}/ddpm_umap_centerloss.pt"
RF_NOCENTER_PATH = f"{SAVE_PATH}/rf_umap.pt"
CLF_PATH = f"{SAVE_PATH}/clf_unknown.pt"
UMAP_MODEL_PATH = f"{SAVE_PATH}/umap_model.joblib"

# 반복실험 설정
EXPERIMENT_SEEDS = [0, 42, 100, 777, 2026]
CONFIDENCE_LEVEL = 0.95


# ===== Original notebook cell 4 =====
import os, time, math, random, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, TensorDataset, ConcatDataset

os.makedirs(SAVE_PATH, exist_ok=True)
os.makedirs(CACHE_PATH, exist_ok=True)
os.makedirs(RESULT_PATH, exist_ok=True)

assert torch.cuda.is_available(), "CUDA not available"
device = torch.device("cuda")
print("device:", device)

torch.backends.cudnn.benchmark = True

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


# ===== Original notebook cell 6 =====
tf = transforms.ToTensor()

train_set = datasets.MNIST("./data", train=True, download=True, transform=tf)
test_set = datasets.MNIST("./data", train=False, download=True, transform=tf)

dl_clf_test = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

print("train:", len(train_set), "test:", len(test_set))


# ===== Original notebook cell 8 =====
class MNISTClassifierWithUnknown(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, 11)  # 0~9 + 미분류
        )

    def forward(self, x):
        return self.net(x)

if not os.path.exists(CLF_PATH):
    raise FileNotFoundError(
        f"분류기 파일을 찾을 수 없습니다: {CLF_PATH}\n"
        "기존 실험에서 생성한 clf_unknown.pt 파일을 "
        "현재 노트북 기준 saved_models 폴더에 넣어주세요."
    )

clf = MNISTClassifierWithUnknown().to(device)
checkpoint = torch.load(CLF_PATH, map_location=device)

# state_dict 자체 또는 checkpoint 딕셔너리 형식 모두 지원
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]

clf.load_state_dict(checkpoint)
clf.eval()

for param in clf.parameters():
    param.requires_grad = False

print("classifier loaded:", CLF_PATH)


# ===== Original notebook cell 10 =====
import joblib
import umap

def make_flat_numpy_dataset(ds):
    X, Y = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        X.append(x.view(-1).numpy())
        Y.append(y)
    return np.stack(X, axis=0), np.array(Y)

X_train_path = f"{SAVE_PATH}/X_train.npy"
y_train_path = f"{SAVE_PATH}/y_train.npy"
Z_train_path = f"{SAVE_PATH}/Z_train.npy"
Z_test_path = f"{SAVE_PATH}/Z_test.npy"
z_mu_path = f"{SAVE_PATH}/z_mu.npy"
z_std_path = f"{SAVE_PATH}/z_std.npy"

need_umap_fit = not all(os.path.exists(p) for p in [UMAP_MODEL_PATH, Z_train_path, Z_test_path, z_mu_path, z_std_path, y_train_path])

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
    np.save(Z_train_path, Z_train)
    np.save(Z_test_path, Z_test)
    np.save(z_mu_path, z_mu)
    np.save(z_std_path, z_std)
else:
    print("UMAP cache found. Loading UMAP...")
    umap_model = joblib.load(UMAP_MODEL_PATH)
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


# ===== Original notebook cell 12 =====
def sinusoidal_emb(t, dim=128):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device).float() / (half - 1))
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

@torch.no_grad()
def minus11_to_01(x):
    return (x.clamp(-1, 1) + 1) / 2

@torch.no_grad()
def umap_decode(z_w):
    z_np = z_w.detach().cpu().numpy()
    z_np = z_np * z_std + z_mu
    x_np = umap_model.inverse_transform(z_np)
    x_np = np.clip(x_np, 0, 1)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    x = x.view(-1, 1, 28, 28)
    return x * 2 - 1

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
            pred = clf(x01).argmax(1)
            correct += (pred == y).sum().item()
            total += b
            remain -= b

    return correct / total


# ===== Original notebook cell 14 =====
def compute_digit_centers_w(Z_w, y_array):
    centers = []
    for d in range(10):
        centers.append(Z_w[y_array == d].mean(axis=0))
    centers = np.stack(centers, axis=0)
    return torch.tensor(centers, dtype=torch.float32, device=device)

digit_centers_w = compute_digit_centers_w(Z_train_w, y_train)

def compute_digit_centers_from_indices(Z_w, y_array, indices):
    sub_Z = Z_w[indices]
    sub_y = y_array[indices]
    return compute_digit_centers_w(sub_Z, sub_y)

def cosine_center_weight(
    step,
    max_steps,
    base_weight=0.05,
    start_ratio=0.40,
    end_ratio=0.60,
    final_ratio=0.90,
    final_mult=10.0
):
    progress = step / max_steps
    if progress < start_ratio:
        w = 0.0
    elif progress < end_ratio:
        u = (progress - start_ratio) / (end_ratio - start_ratio)
        ramp = 0.5 - 0.5 * math.cos(math.pi * u)
        w = base_weight * ramp
    else:
        w = base_weight
    if progress >= final_ratio:
        w *= final_mult
    return w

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


# ===== Original notebook cell 16 =====
def train_ddpm_umap_only(
    target_acc=0.90,
    max_steps=300000,
    eval_every=10000,
    inverse_eval_every=50000,
    n_eval_per_class=50,
    ddim_steps=150,
    lr=2e-4,
    use_inverse_eval=True,
    save_path=DDPM_CENTER_PATH,
    train_loader=None,
    center_tensor=None,
    use_center_loss=True,
    center_base_weight=0.05,
    center_final_mult=10.0
):
    k = umap_dim
    ddpm = CondMLP(k=k, emb_dim=128, hidden=512).to(device)

    if os.path.exists(save_path):
        ddpm.load_state_dict(torch.load(save_path, map_location=device))
        print(f"loaded existing DDPM model: {save_path}")

    opt = torch.optim.AdamW(ddpm.parameters(), lr=lr, weight_decay=1e-4)
    ema = EMA(ddpm, decay=0.999)

    if train_loader is None:
        train_loader = dl_umap
    if center_tensor is None:
        center_tensor = digit_centers_w

    it = iter(train_loader)
    train_time = 0.0
    train_path_ddpm = []
    fixed_y = torch.arange(10, device=device).long()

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

        eps_hat = ddpm(zt, t, y)
        loss_ddpm = F.mse_loss(eps_hat, eps)
        loss_center = torch.tensor(0.0, device=device)
        lambda_center = 0.0

        if use_center_loss:
            a = abar[ti].view(-1, 1)
            z0_hat = (zt - torch.sqrt(1 - a) * eps_hat) / torch.sqrt(a)
            target_center = center_tensor[y]
            loss_center = F.mse_loss(z0_hat, target_center)
            lambda_center = cosine_center_weight(
                step,
                max_steps,
                base_weight=center_base_weight,
                start_ratio=0.40,
                end_ratio=0.60,
                final_ratio=0.90,
                final_mult=center_final_mult
            )

        loss = loss_ddpm + lambda_center * loss_center

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=1.0)
        opt.step()
        ema.update(ddpm)
        train_time += time.time() - t0

        if step % 2000 == 0:
            ddpm_ema_temp = CondMLP(k=k, emb_dim=128, hidden=512).to(device)
            ema.copy_to(ddpm_ema_temp)
            z_ddpm = ddim_sample_batch_vec(ddpm_ema_temp, fixed_y, k=k, steps=ddim_steps)
            train_path_ddpm.append((step, z_ddpm.detach().cpu()))

        if step % eval_every == 0:
            print("")
            print(f"[DDPM] Step {step}")
            print(f"loss_ddpm={loss_ddpm.item():.4f}, loss_center={loss_center.item():.4f}, lambda={lambda_center:.4f}")
            print(f"train_time_ddpm={train_time:.1f}s")

        if use_inverse_eval and step % inverse_eval_every == 0:
            ddpm_ema = CondMLP(k=k, emb_dim=128, hidden=512).to(device)
            ema.copy_to(ddpm_ema)
            print("")
            print("Running DDPM inverse accuracy evaluation...")
            acc = gen_clf_accuracy_umap(
                sample_batch_fn=lambda yb: ddim_sample_batch_vec(ddpm_ema, yb, k=k, steps=ddim_steps),
                n_per_class=n_eval_per_class,
                batch=100
            )
            print(f"DDPM-UMAP acc={acc*100:.2f}%")
            torch.save(ddpm_ema.state_dict(), save_path)
            print(f"DDPM saved: {save_path}")

            if acc >= target_acc:
                print("")
                print("DDPM reached target accuracy.")
                ddpm_ema.eval()
                return ddpm_ema, train_path_ddpm

    ddpm_ema = CondMLP(k=k, emb_dim=128, hidden=512).to(device)
    ema.copy_to(ddpm_ema)
    torch.save(ddpm_ema.state_dict(), save_path)
    print("")
    print(f"DDPM saved: {save_path}")
    ddpm_ema.eval()
    return ddpm_ema, train_path_ddpm


def train_rf_umap_no_center(
    target_acc=0.90,
    max_steps=300000,
    eval_every=10000,
    inverse_eval_every=50000,
    n_eval_per_class=50,
    rf_nfe=80,
    lr=2e-4,
    use_inverse_eval=True,
    save_path=RF_NOCENTER_PATH,
    train_loader=None
):
    k = umap_dim
    rf = CondMLP(k=k, emb_dim=128, hidden=512).to(device)

    if os.path.exists(save_path):
        rf.load_state_dict(torch.load(save_path, map_location=device))
        print(f"loaded existing RF model: {save_path}")

    opt = torch.optim.AdamW(rf.parameters(), lr=lr, weight_decay=1e-4)

    if train_loader is None:
        train_loader = dl_umap

    it = iter(train_loader)
    train_time = 0.0
    train_path_rf = []
    fixed_y = torch.arange(10, device=device).long()

    for step in range(1, max_steps + 1):
        try:
            z, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            z, y = next(it)

        z = z.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        t0 = time.time()
        loss = rf_loss_vec(rf, z, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rf.parameters(), max_norm=1.0)
        opt.step()
        train_time += time.time() - t0

        if step % 2000 == 0:
            z_rf = rf_sample_heun_batch_vec(rf, fixed_y, k=k, nfe=rf_nfe)
            train_path_rf.append((step, z_rf.detach().cpu()))

        if step % eval_every == 0:
            print("")
            print(f"[RF NoCenter] Step {step}")
            print(f"loss_rf={loss.item():.4f}")
            print(f"train_time_rf={train_time:.1f}s")

        if use_inverse_eval and step % inverse_eval_every == 0:
            print("")
            print("Running RF inverse accuracy evaluation...")
            acc = gen_clf_accuracy_umap(
                sample_batch_fn=lambda yb: rf_sample_heun_batch_vec(rf, yb, k=k, nfe=rf_nfe),
                n_per_class=n_eval_per_class,
                batch=100
            )
            print(f"RF-UMAP NoCenter acc={acc*100:.2f}%")
            torch.save(rf.state_dict(), save_path)
            print(f"RF saved: {save_path}")

            if acc >= target_acc:
                print("")
                print("RF reached target accuracy.")
                rf.eval()
                return rf, train_path_rf

    torch.save(rf.state_dict(), save_path)
    print("")
    print(f"RF saved: {save_path}")
    rf.eval()
    return rf, train_path_rf


# ===== Original notebook cell 18 =====
if RUN_TRAIN_MAIN_MODELS:
    ddpm_umap, train_path_ddpm = train_ddpm_umap_only(
        target_acc=0.90,
        max_steps=300000,
        eval_every=10000,
        inverse_eval_every=50000,
        n_eval_per_class=50,
        ddim_steps=150,
        lr=2e-4,
        use_inverse_eval=True,
        save_path=DDPM_CENTER_PATH,
        use_center_loss=True,
        center_base_weight=0.05,
        center_final_mult=10.0
    )

    rf_umap, train_path_rf = train_rf_umap_no_center(
        target_acc=0.90,
        max_steps=300000,
        eval_every=10000,
        inverse_eval_every=50000,
        n_eval_per_class=50,
        rf_nfe=80,
        lr=2e-4,
        use_inverse_eval=True,
        save_path=RF_NOCENTER_PATH
    )
else:
    ddpm_umap = CondMLP(k=umap_dim, emb_dim=128, hidden=512).to(device)
    ddpm_umap.load_state_dict(torch.load(DDPM_CENTER_PATH, map_location=device))
    ddpm_umap.eval()

    rf_umap = CondMLP(k=umap_dim, emb_dim=128, hidden=512).to(device)
    rf_umap.load_state_dict(torch.load(RF_NOCENTER_PATH, map_location=device))
    rf_umap.eval()

    print("saved DDPM(center) / RF(no-center) models loaded")


# ===== Original notebook cell 20 =====
# acc_ddpm = gen_clf_accuracy_umap(
#     sample_batch_fn=lambda yb: ddim_sample_batch_vec(ddpm_umap, yb, k=umap_dim, steps=150),
#     n_per_class=50,
#     batch=100
# )

# acc_rf = gen_clf_accuracy_umap(
#     sample_batch_fn=lambda yb: rf_sample_heun_batch_vec(rf_umap, yb, k=umap_dim, nfe=80),
#     n_per_class=50,
#     batch=100
# )

# print(f"Final DDPM-CenterLoss UMAP acc: {acc_ddpm*100:.2f}%")
# print(f"Final RF-NoCenter UMAP acc: {acc_rf*100:.2f}%")


# ===== Original notebook cell 22 =====
def compute_umap_cluster_stats(Z_train, y_train, q=0.90):
    stats = {}
    for digit in range(10):
        points = Z_train[y_train == digit]
        centroid = points.mean(axis=0)
        dist = np.linalg.norm(points - centroid, axis=1)
        radius = np.quantile(dist, q)
        stats[digit] = {
            "centroid": centroid,
            "radius": radius,
            "mean_dist": dist.mean(),
            "std_dist": dist.std()
        }
    return stats

cluster_stats = compute_umap_cluster_stats(Z_train, y_train, q=0.90)
cluster_summary = pd.DataFrame([
    {
        "digit": d,
        "centroid_x": cluster_stats[d]["centroid"][0],
        "centroid_y": cluster_stats[d]["centroid"][1],
        "radius_90%": cluster_stats[d]["radius"],
        "mean_dist": cluster_stats[d]["mean_dist"],
        "std_dist": cluster_stats[d]["std_dist"]
    }
    for d in range(10)
])
display(cluster_summary.round(3))

label_names = [str(i) for i in range(10)] + ["미분류"]

@torch.no_grad()
def predict_generated_with_unknown_detail(x_gen, threshold=0.80):
    x01 = minus11_to_01(x_gen)
    logits = clf(x01)
    prob = torch.softmax(logits, dim=1)
    conf_0_9, pred_0_9 = prob[:, :10].max(dim=1)
    unknown_label = torch.full_like(pred_0_9, 10)
    final_pred = torch.where(conf_0_9 >= threshold, pred_0_9, unknown_label)
    return final_pred, conf_0_9, prob

def nearest_umap_cluster(z_original):
    centroids = np.stack([cluster_stats[d]["centroid"] for d in range(10)], axis=0)
    dist = np.linalg.norm(z_original[:, None, :] - centroids[None, :, :], axis=2)
    nearest = dist.argmin(axis=1)
    nearest_dist = dist.min(axis=1)
    return nearest, nearest_dist, dist


# ===== Original notebook cell 24 =====
@torch.no_grad()
def collect_generated_umap_analysis(
    model,
    model_type="ddpm",
    n_per_class=500,
    batch=100,
    threshold=0.80,
    ddim_steps=150,
    rf_nfe=80
):
    rows = []
    all_z = []
    all_x = []
    clf.eval()
    model.eval()

    for digit in range(10):
        remain = n_per_class
        while remain > 0:
            b = min(batch, remain)
            y = torch.full((b,), digit, device=device, dtype=torch.long)

            if model_type == "ddpm":
                z_w = ddim_sample_batch_vec(model, y, k=umap_dim, steps=ddim_steps)
            elif model_type == "rf":
                z_w = rf_sample_heun_batch_vec(model, y, k=umap_dim, nfe=rf_nfe)
            else:
                raise ValueError("model_type must be 'ddpm' or 'rf'")

            z_original = z_w.detach().cpu().numpy() * z_std + z_mu
            x_gen = umap_decode(z_w)
            final_pred, conf, prob = predict_generated_with_unknown_detail(x_gen, threshold=threshold)
            pred_np = final_pred.detach().cpu().numpy()
            conf_np = conf.detach().cpu().numpy()
            nearest, nearest_dist, all_dist = nearest_umap_cluster(z_original)

            for i in range(b):
                target_centroid = cluster_stats[digit]["centroid"]
                target_radius = cluster_stats[digit]["radius"]
                target_dist = np.linalg.norm(z_original[i] - target_centroid)
                in_target_cluster = target_dist <= target_radius

                if pred_np[i] == 10:
                    status = "unknown"
                elif pred_np[i] == digit:
                    status = "correct"
                else:
                    status = "wrong"

                rows.append({
                    "model": model_type.upper(),
                    "target_digit": digit,
                    "pred_digit": int(pred_np[i]),
                    "pred_label": label_names[int(pred_np[i])],
                    "confidence": float(conf_np[i]),
                    "umap_x": float(z_original[i, 0]),
                    "umap_y": float(z_original[i, 1]),
                    "nearest_cluster": int(nearest[i]),
                    "nearest_cluster_dist": float(nearest_dist[i]),
                    "target_cluster_dist": float(target_dist),
                    "target_radius_90%": float(target_radius),
                    "in_target_cluster": bool(in_target_cluster),
                    "status": status
                })

            all_z.append(z_original)
            all_x.append(x_gen.detach().cpu())
            remain -= b

    return pd.DataFrame(rows), np.vstack(all_z), torch.cat(all_x, dim=0)

analysis_cache = f"{CACHE_PATH}/generated_umap_analysis.pkl"

if RUN_GENERATED_ANALYSIS or not os.path.exists(analysis_cache):
    print("Generating fresh UMAP analysis. This may take a long time...")
    ddpm_umap_df, ddpm_z_all, ddpm_x_all = collect_generated_umap_analysis(
        ddpm_umap,
        model_type="ddpm",
        n_per_class=500,
        batch=100,
        threshold=0.80,
        ddim_steps=150
    )
    rf_umap_df, rf_z_all, rf_x_all = collect_generated_umap_analysis(
        rf_umap,
        model_type="rf",
        n_per_class=500,
        batch=100,
        threshold=0.80,
        rf_nfe=80
    )
    all_umap_df = pd.concat([ddpm_umap_df, rf_umap_df], ignore_index=True)
    with open(analysis_cache, "wb") as f:
        pickle.dump({
            "ddpm_umap_df": ddpm_umap_df,
            "rf_umap_df": rf_umap_df,
            "all_umap_df": all_umap_df
        }, f)
    print("analysis cache saved:", analysis_cache)
else:
    with open(analysis_cache, "rb") as f:
        obj = pickle.load(f)
    ddpm_umap_df = obj["ddpm_umap_df"]
    rf_umap_df = obj["rf_umap_df"]
    all_umap_df = obj["all_umap_df"]
    print("analysis cache loaded:", analysis_cache)

display(all_umap_df.head())


# ===== Original notebook cell 26 =====
def summarize_umap_position_quality(df):
    summary = (
        df.groupby(["model", "target_digit"])
        .agg(
            n=("target_digit", "size"),
            accuracy=("status", lambda x: (x == "correct").mean() * 100),
            wrong_rate=("status", lambda x: (x == "wrong").mean() * 100),
            unknown_rate=("status", lambda x: (x == "unknown").mean() * 100),
            in_target_cluster_rate=("in_target_cluster", lambda x: x.mean() * 100),
            mean_confidence=("confidence", "mean"),
            mean_target_cluster_dist=("target_cluster_dist", "mean"),
            mean_nearest_cluster_dist=("nearest_cluster_dist", "mean")
        )
        .reset_index()
    )
    return summary

umap_quality_summary = summarize_umap_position_quality(all_umap_df)
display(umap_quality_summary.round(2))

hard_digits = [5, 8, 9]
hard_digit_summary = umap_quality_summary[umap_quality_summary["target_digit"].isin(hard_digits)].copy()
display(hard_digit_summary.round(2))


# ===== Original notebook cell 28 =====
def summarize_wrong_nearest_cluster(df):
    wrong_df = df[df["status"].isin(["wrong", "unknown"])].copy()
    summary = (
        wrong_df.groupby(["model", "target_digit", "nearest_cluster"])
        .size()
        .reset_index(name="count")
    )
    total = (
        wrong_df.groupby(["model", "target_digit"])
        .size()
        .reset_index(name="total_error")
    )
    summary = summary.merge(total, on=["model", "target_digit"], how="left")
    summary["error_share_%"] = summary["count"] / summary["total_error"] * 100
    summary = summary.sort_values(
        ["model", "target_digit", "error_share_%"],
        ascending=[True, True, False]
    )
    return summary

wrong_cluster_summary = summarize_wrong_nearest_cluster(all_umap_df)
display(wrong_cluster_summary.round(2))

display(
    wrong_cluster_summary[wrong_cluster_summary["target_digit"].isin([5, 8, 9])].round(2)
)


# ===== Original notebook cell 30 =====
def plot_umap_status_distribution(df, model_name="RF", digit=5, n_real=10000):
    idx = np.random.choice(len(Z_train), size=min(n_real, len(Z_train)), replace=False)
    sub = df[(df["model"] == model_name.upper()) & (df["target_digit"] == digit)].copy()

    plt.figure(figsize=(10, 8))
    sc = plt.scatter(Z_train[idx, 0], Z_train[idx, 1], c=y_train[idx], cmap="tab10", s=5, alpha=0.18)

    centroid = cluster_stats[digit]["centroid"]
    radius = cluster_stats[digit]["radius"]
    circle = plt.Circle(centroid, radius, fill=False, linewidth=2, linestyle="--", label=f"Target cluster radius 90%: {digit}")
    plt.gca().add_patch(circle)

    status_marker = {"correct": "o", "wrong": "x", "unknown": "^"}
    for status in ["correct", "wrong", "unknown"]:
        ssub = sub[sub["status"] == status]
        if len(ssub) == 0:
            continue
        plt.scatter(ssub["umap_x"], ssub["umap_y"], s=55, marker=status_marker[status], label=f"{status} ({len(ssub)})", alpha=0.85)

    plt.scatter(centroid[0], centroid[1], s=200, marker="*", edgecolors="black", label=f"Target centroid {digit}")
    plt.colorbar(sc, ticks=range(10), label="Real MNIST digit")
    plt.title(f"{model_name.upper()} generated digit {digit}: correct / wrong / unknown")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()

for d in [5, 8, 9]:
    plot_umap_status_distribution(ddpm_umap_df, model_name="DDPM", digit=d)
    plot_umap_status_distribution(rf_umap_df, model_name="RF", digit=d)


# ===== Original notebook cell 32 =====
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
    target_centroid = cluster_stats[target_digit]["centroid"]
    target_radius = cluster_stats[target_digit]["radius"]
    rows = []

    for i in range(B):
        p = path_original[:, i, :]
        segment_lengths = np.linalg.norm(p[1:] - p[:-1], axis=1)
        path_length = segment_lengths.sum()
        direct_distance = np.linalg.norm(p[-1] - p[0])
        tortuosity = path_length / (direct_distance + 1e-8)
        final_to_target = np.linalg.norm(p[-1] - target_centroid)
        start_to_target = np.linalg.norm(p[0] - target_centroid)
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
def collect_generation_path_metrics(model, model_type="ddpm", n_paths=100, ddim_steps=150, rf_nfe=80, save_every_ddpm=15, save_every_rf=8):
    all_rows = []
    for digit in range(10):
        y = torch.full((n_paths,), digit, device=device, dtype=torch.long)
        if model_type == "ddpm":
            path_w = ddim_sample_path_vec(model, y, k=umap_dim, steps=ddim_steps, save_every=save_every_ddpm)
        elif model_type == "rf":
            path_w = rf_sample_path_vec(model, y, k=umap_dim, nfe=rf_nfe, save_every=save_every_rf)
        else:
            raise ValueError("model_type must be 'ddpm' or 'rf'")

        path_original = path_w.detach().cpu().numpy() * z_std + z_mu
        digit_metrics = path_metrics_from_array(path_original, target_digit=digit)
        digit_metrics["model"] = model_type.upper()
        all_rows.append(digit_metrics)

    return pd.concat(all_rows, ignore_index=True)

path_cache = f"{CACHE_PATH}/path_metrics.pkl"

if RUN_PATH_ANALYSIS or not os.path.exists(path_cache):
    print("Generating fresh path metrics. This may take a long time...")
    ddpm_path_metrics = collect_generation_path_metrics(ddpm_umap, model_type="ddpm", n_paths=100, ddim_steps=150)
    rf_path_metrics = collect_generation_path_metrics(rf_umap, model_type="rf", n_paths=100, rf_nfe=80)
    all_path_metrics = pd.concat([ddpm_path_metrics, rf_path_metrics], ignore_index=True)
    with open(path_cache, "wb") as f:
        pickle.dump({
            "ddpm_path_metrics": ddpm_path_metrics,
            "rf_path_metrics": rf_path_metrics,
            "all_path_metrics": all_path_metrics
        }, f)
    print("path cache saved:", path_cache)
else:
    with open(path_cache, "rb") as f:
        obj = pickle.load(f)
    ddpm_path_metrics = obj["ddpm_path_metrics"]
    rf_path_metrics = obj["rf_path_metrics"]
    all_path_metrics = obj["all_path_metrics"]
    print("path cache loaded:", path_cache)


# ===== Original notebook cell 34 =====
path_summary = (
    all_path_metrics
    .groupby(["model", "target_digit"])
    .agg(
        mean_path_length=("path_length", "mean"),
        mean_direct_distance=("direct_distance", "mean"),
        mean_tortuosity=("tortuosity", "mean"),
        mean_final_to_target=("final_to_target", "mean"),
        in_target_cluster_rate=("in_target_cluster", lambda x: x.mean() * 100),
        mean_improvement_to_target=("improvement_to_target", "mean")
    )
    .reset_index()
)

display(path_summary.round(2))

model_path_compare = (
    all_path_metrics
    .groupby("model")
    .agg(
        mean_path_length=("path_length", "mean"),
        mean_tortuosity=("tortuosity", "mean"),
        mean_final_to_target=("final_to_target", "mean"),
        in_target_cluster_rate=("in_target_cluster", lambda x: x.mean() * 100),
        mean_improvement_to_target=("improvement_to_target", "mean")
    )
    .reset_index()
)

display(model_path_compare.round(2))


# ===== Original notebook cell 36 =====
from scipy import stats

@torch.no_grad()
def evaluate_accuracy_for_experiment(model, model_type, n_eval_per_class=100, ddim_steps=150, rf_nfe=80):
    if model_type == "ddpm":
        return gen_clf_accuracy_umap(
            sample_batch_fn=lambda yb: ddim_sample_batch_vec(model, yb, k=umap_dim, steps=ddim_steps),
            n_per_class=n_eval_per_class,
            batch=100
        ) * 100
    if model_type == "rf":
        return gen_clf_accuracy_umap(
            sample_batch_fn=lambda yb: rf_sample_heun_batch_vec(model, yb, k=umap_dim, nfe=rf_nfe),
            n_per_class=n_eval_per_class,
            batch=100
        ) * 100
    raise ValueError("model_type must be 'ddpm' or 'rf'")

@torch.no_grad()
def evaluate_path_geometry_for_experiment(model, model_type, n_paths=100, ddim_steps=150, rf_nfe=80):
    if model_type == "ddpm":
        metrics = collect_generation_path_metrics(model, model_type="ddpm", n_paths=n_paths, ddim_steps=ddim_steps)
    elif model_type == "rf":
        metrics = collect_generation_path_metrics(model, model_type="rf", n_paths=n_paths, rf_nfe=rf_nfe)
    else:
        raise ValueError("model_type must be 'ddpm' or 'rf'")
    return {
        "mean_path_length": float(metrics["path_length"].mean()),
        "mean_tortuosity": float(metrics["tortuosity"].mean()),
        "mean_final_to_target": float(metrics["final_to_target"].mean()),
        "in_target_cluster_rate": float(metrics["in_target_cluster"].mean() * 100),
        "mean_improvement_to_target": float(metrics["improvement_to_target"].mean())
    }

# 이 CSV 가 만들어질 당시의 본실험 설정. 컬럼이 없는 구형 CSV 를 마이그레이션할 때만 쓴다.
LEGACY_MAX_STEPS = 100000
LEGACY_N_EVAL_PER_CLASS = 100


def make_condition_key(model, ratio, base_weight, final_mult, seed,
                       max_steps, n_eval_per_class):
    """완료 판정 키.

    ★ max_steps / n_eval_per_class 가 반드시 들어가야 한다.
      예전 키에는 둘 다 빠져 있어서, 7/24 QUICK_MODE(max_steps=10000,
      n_eval_per_class=20) 결과 24행이 100k 결과로 오인되어 재학습이
      영구히 skip 되는 사고가 났다 (fix_stale_quick10k.py 참고).
    """
    return (
        str(model), round(float(ratio), 3), round(float(base_weight), 6),
        round(float(final_mult), 6), int(seed),
        int(max_steps), int(n_eval_per_class)
    )


def load_completed_result_keys(result_csv):
    if not os.path.exists(result_csv):
        return pd.DataFrame(), set()
    old_df = pd.read_csv(result_csv)
    required = {"model", "ratio", "center_base_weight", "center_final_mult", "seed"}
    if not required.issubset(old_df.columns):
        backup = result_csv.replace('.csv', '_legacy_backup.csv')
        old_df.to_csv(backup, index=False)
        print("기존 단일-seed CSV를 백업하고 반복실험 CSV를 새로 시작합니다:", backup)
        return pd.DataFrame(), set()

    # 구형 CSV 마이그레이션: 키 컬럼이 없다고 결과를 버리면 수일치 계산이 날아간다.
    # 값을 채워 넣되, 무엇을 가정했는지 반드시 눈에 띄게 남긴다.
    for col, val in (("max_steps", LEGACY_MAX_STEPS),
                     ("n_eval_per_class", LEGACY_N_EVAL_PER_CLASS)):
        if col not in old_df.columns:
            print(f"[MIGRATE] CSV 에 '{col}' 컬럼이 없어 기존 {len(old_df)}행을 "
                  f"{col}={val} 로 간주합니다. 이 값이 사실과 다르면 해당 행을 "
                  f"먼저 정리하세요: {result_csv}")
            old_df[col] = val

    keys = {
        make_condition_key(r.model, r.ratio, r.center_base_weight, r.center_final_mult,
                           r.seed, r.max_steps, r.n_eval_per_class)
        for r in old_df.itertuples()
    }
    return old_df, keys

def save_experiment_rows(rows, result_csv):
    result_df = pd.DataFrame(rows)
    if len(result_df):
        result_df = (result_df
            .drop_duplicates(subset=["model", "ratio", "center_base_weight", "center_final_mult", "seed",
                                     "max_steps", "n_eval_per_class"], keep="last")
            .sort_values(["ratio", "model", "final_effective_lambda", "seed"], ascending=[False, True, True, True])
            .reset_index(drop=True))
    result_df.to_csv(result_csv, index=False, encoding="utf-8-sig")
    return result_df

def run_repeated_generalization_experiments(
    ratios, seeds, base_weight, effective_lambdas,
    max_steps=100000, n_eval_per_class=100, n_paths_for_geometry=100,
    batch_size=256, skip_existing_train=True, result_csv=None
):
    """ratio × seed × model/lambda 반복실험. 중단 후 재실행 가능."""
    if result_csv is None:
        result_csv = f"{RESULT_PATH}/generalization_repeated_results.csv"
    final_mult_settings = [float(lam) / float(base_weight) for lam in effective_lambdas]
    old_df, completed = load_completed_result_keys(result_csv)
    rows = old_df.to_dict("records") if len(old_df) else []

    for ratio in ratios:
        ratio = round(float(ratio), 2)
        ratio_tag = int(round(ratio * 100))
        for seed in seeds:
            set_experiment_seed(seed)
            train_loader_r, idx_r = make_reduced_umap_loader(
                Z_train_t, Y_train_t, ratio=ratio, batch_size=batch_size, seed=seed
            )
            center_r = compute_digit_centers_from_indices(Z_train_w, y_train, idx_r)
            print("\n" + "=" * 80)
            print(f"ratio={ratio:.2f}, seed={seed}, n_train={len(idx_r)}")
            print("=" * 80)

            # RF baseline
            rf_key = make_condition_key("RF_NoCenter", ratio, 0.0, 0.0, seed,
                                        max_steps, n_eval_per_class)
            if rf_key not in completed:
                rf_path = f"{SAVE_PATH}/gen_rf_ratio{ratio_tag}_seed{seed}.pt"
                if skip_existing_train and os.path.exists(rf_path):
                    rf_model = CondMLP(k=umap_dim, emb_dim=128, hidden=512).to(device)
                    rf_model.load_state_dict(torch.load(rf_path, map_location=device)); rf_model.eval()
                else:
                    set_experiment_seed(seed + 100000 + ratio_tag)
                    rf_model, _ = train_rf_umap_no_center(
                        target_acc=0.999, max_steps=max_steps,
                        eval_every=max(10000, max_steps // 5),
                        inverse_eval_every=max(25000, max_steps // 2),
                        n_eval_per_class=n_eval_per_class, rf_nfe=80, lr=2e-4,
                        use_inverse_eval=True, save_path=rf_path, train_loader=train_loader_r
                    )
                set_experiment_seed(seed + 200000 + ratio_tag)
                acc = evaluate_accuracy_for_experiment(rf_model, "rf", n_eval_per_class=n_eval_per_class, rf_nfe=80)
                geom = evaluate_path_geometry_for_experiment(rf_model, "rf", n_paths=n_paths_for_geometry, rf_nfe=80)
                rows.append({"model":"RF_NoCenter", "ratio":ratio, "n_train":len(idx_r), "seed":seed,
                             "center_base_weight":0.0, "center_final_mult":0.0, "final_effective_lambda":0.0,
                             "max_steps":int(max_steps), "n_eval_per_class":int(n_eval_per_class),
                             "accuracy":acc, **geom})
                completed.add(rf_key); save_experiment_rows(rows, result_csv)
            else:
                print("[SKIP] RF completed")

            # DDPM fine lambda grid
            for effective_lambda, final_mult in zip(effective_lambdas, final_mult_settings):
                key = make_condition_key("DDPM_Center", ratio, base_weight, final_mult, seed,
                                         max_steps, n_eval_per_class)
                if key in completed:
                    print(f"[SKIP] DDPM lambda={effective_lambda:.2f}")
                    continue
                lam_tag = str(round(float(effective_lambda), 3)).replace('.', 'p')
                path = f"{SAVE_PATH}/gen_ddpm_ratio{ratio_tag}_seed{seed}_lam{lam_tag}.pt"
                if skip_existing_train and os.path.exists(path):
                    model = CondMLP(k=umap_dim, emb_dim=128, hidden=512).to(device)
                    model.load_state_dict(torch.load(path, map_location=device)); model.eval()
                else:
                    # 같은 seed/ratio에서 lambda별 초기화와 데이터 순서를 동일하게 맞춤
                    set_experiment_seed(seed + 300000 + ratio_tag)
                    train_loader_r, _ = make_reduced_umap_loader(
                        Z_train_t, Y_train_t, ratio=ratio, batch_size=batch_size, seed=seed
                    )
                    model, _ = train_ddpm_umap_only(
                        target_acc=0.999, max_steps=max_steps,
                        eval_every=max(10000, max_steps // 5),
                        inverse_eval_every=max(25000, max_steps // 2),
                        n_eval_per_class=n_eval_per_class, ddim_steps=150, lr=2e-4,
                        use_inverse_eval=True, save_path=path, train_loader=train_loader_r,
                        center_tensor=center_r, use_center_loss=True,
                        center_base_weight=base_weight, center_final_mult=final_mult
                    )
                set_experiment_seed(seed + 400000 + ratio_tag)
                acc = evaluate_accuracy_for_experiment(model, "ddpm", n_eval_per_class=n_eval_per_class, ddim_steps=150)
                geom = evaluate_path_geometry_for_experiment(model, "ddpm", n_paths=n_paths_for_geometry, ddim_steps=150)
                rows.append({"model":"DDPM_Center", "ratio":ratio, "n_train":len(idx_r), "seed":seed,
                             "center_base_weight":float(base_weight), "center_final_mult":float(final_mult),
                             "final_effective_lambda":float(effective_lambda),
                             "max_steps":int(max_steps), "n_eval_per_class":int(n_eval_per_class),
                             "accuracy":acc, **geom})
                completed.add(key); save_experiment_rows(rows, result_csv)
                print(f"saved DDPM ratio={ratio:.2f}, seed={seed}, lambda={effective_lambda:.2f}")
    return save_experiment_rows(rows, result_csv)


# ===== Original notebook cell 38 =====
WORKER_TAG = os.environ.get("WORKER_TAG", "")
_r = os.environ.get("WORKER_RATIOS", "")
if not WORKER_TAG or not _r:
    raise SystemExit("WORKER_TAG / WORKER_RATIOS 환경변수가 필요합니다 "
                     "(예: WORKER_TAG=r10 WORKER_RATIOS=1.0)")
WORKER_RATIOS_LIST = [round(float(x), 1) for x in _r.split(",")]
print("[WORKER] tag:", WORKER_TAG, "| 담당 ratios:", WORKER_RATIOS_LIST, flush=True)

# 워커별 CSV 분리 (동시 쓰기로 서로 덮어쓰는 것을 막는다)
GENERALIZATION_RESULT_CSV = f"{RESULT_PATH}/generalization_repeated_results_{WORKER_TAG}.csv"

if RUN_REDUCED_DATA_EXPERIMENTS:
    BASE_WEIGHT = 0.20
    if QUICK_MODE:
        # 코드/저장 구조 확인용: 약식 실행
        ratios = [1.0, 0.5, 0.1]
        seeds = [0, 42]
        effective_lambdas = [1.2, 1.5, 1.8]
        max_steps = 10000
        n_eval_per_class = 20
        n_paths_for_geometry = 10
    else:
        # 최종 일반화 실험: 100%~10%, 5 seeds, lambda=1.0~2.0 세밀 탐색
        ratios = WORKER_RATIOS_LIST   # ← WORKER_RATIOS 환경변수로 지정
        seeds = EXPERIMENT_SEEDS
        effective_lambdas = [1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0]
        max_steps = 100000
        n_eval_per_class = 100
        n_paths_for_geometry = 100

    print("반복 일반화 실험 설정")
    print("ratios:", ratios)
    print("seeds:", seeds)
    print("effective lambdas:", effective_lambdas)
    print("예상 학습 모델 수:", len(ratios) * len(seeds) * (1 + len(effective_lambdas)))
    print("결과 CSV:", GENERALIZATION_RESULT_CSV)

    repeated_results = run_repeated_generalization_experiments(
        ratios=ratios, seeds=seeds, base_weight=BASE_WEIGHT,
        effective_lambdas=effective_lambdas, max_steps=max_steps,
        n_eval_per_class=n_eval_per_class,
        n_paths_for_geometry=n_paths_for_geometry,
        batch_size=256, skip_existing_train=True,
        result_csv=GENERALIZATION_RESULT_CSV
    )
    display(repeated_results.round(4))
else:
    print("RUN_REDUCED_DATA_EXPERIMENTS=False")


# ===== Completion marker =====
marker_path = os.path.join(RESULT_PATH, "reduced_lambda_experiments.done.json")
os.makedirs(os.path.dirname(marker_path), exist_ok=True)
with open(marker_path, "w", encoding="utf-8") as f:
    json.dump({
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "script": os.path.basename(__file__),
        "experiment_root": str(PROJECT_ROOT),
    }, f, ensure_ascii=False, indent=2)
print("[COMPLETED]", marker_path, flush=True)
