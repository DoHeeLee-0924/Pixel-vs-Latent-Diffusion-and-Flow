# ============================================================
# 0. 프로젝트 경로 및 실행 옵션
# ============================================================
import os
from pathlib import Path

DEFAULT_PROJECT_ROOT = Path("/home/ldh3122/SCLAB_2026FW")
PROJECT_ROOT = Path(
    os.environ.get("EXPERIMENT_ROOT", str(DEFAULT_PROJECT_ROOT))
).expanduser().resolve()

SAVE_DIR = PROJECT_ROOT / "saved_models"
CACHE_DIR = PROJECT_ROOT / "eval_cache"
RESULT_DIR = PROJECT_ROOT / "experiment_results"
REPORT_DIR = PROJECT_ROOT / "report_outputs"
DATA_DIR = PROJECT_ROOT / "data"
for d in [SAVE_DIR, CACHE_DIR, RESULT_DIR, REPORT_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SAVE_PATH = str(SAVE_DIR)
CACHE_PATH = str(CACHE_DIR)
RESULT_PATH = str(RESULT_DIR)
DATA_PATH = str(DATA_DIR)

CLF_PATH = f"{SAVE_PATH}/clf_unknown.pt"
UMAP_MODEL_PATH = f"{SAVE_PATH}/umap_model.joblib"

# ------------------------------------------------------------
# 실험 정체성 (기존 실험과 완전 분리)
# ------------------------------------------------------------
EXPERIMENT_NAME = "RadiusHinge_Center_v1"
RESULT_CSV = f"{RESULT_PATH}/{EXPERIMENT_NAME}_results.csv"

# ------------------------------------------------------------
# 실행 스위치
#   PILOT : 소규모 검증 (ratio 1.0, seed 1개, 30k step)
#   FULL  : 본 실험 — 백그라운드 두 작업이 끝난 뒤에 켤 것
# ------------------------------------------------------------
RUN_PILOT = False
RUN_FULL = True
# ↑ 본 실험(FULL) 용으로 스위치를 뒤집었다. 원본 노트북은 파일럿 설정 그대로다.
#   → RATIOS=[1.0,0.5,0.2], SEEDS=[0,42,100], MAX_STEPS=100000,
#     N_EVAL_PER_CLASS=100, N_GEN_FOR_DIVERSITY=500  (아래 else 분기)
#
# ── 조건을 줄이고 싶으면 여기만 손대면 된다 (파일럿 결과 보고 가지치기) ──
#   RADIUS_QUANTILES 를 [0.5, 0.9] 로 줄이면  90 → 54 모델 (약 24시간)
#   LAMBDA_BY_MODE["hinge"] 를 [0.1] 로 줄이면 90 → 54 모델
#   둘 다 하면                                 90 → 36 모델 (약 16시간)

# ------------------------------------------------------------
# 실험 설계
# ------------------------------------------------------------
# 비교 대상:
#   - "none"        : center loss 없음 (하한 baseline)
#   - "mse"         : 기존 방식 (항상 당김) — 현재 코드와 동일
#   - "hinge"       : 제안 방식 (반경 밖으로 나간 만큼만 당김)
CENTER_MODES = ["none", "mse", "hinge"]

# hinge 반경 분위수 sweep. 0.3 은 제안값, 0.9 는 최소개입.
RADIUS_QUANTILES = [0.3, 0.5, 0.7, 0.9]

# 거리 정의: "euclidean"(원) 또는 "mahalanobis"(타원)
# 측정 결과 축비가 대부분 1.25~1.57 로 완만해 기본은 euclidean.
# 숫자 1 만 축비 3.31 로 예외적이므로 비교용으로 mahalanobis 도 지원.
DISTANCE_MODES = ["euclidean"]

# lambda: 학습 진행도 스케줄 대신 고정값 + 짧은 warmup 만 사용.
# (hinge 가 샘플별 개입 여부를 결정하므로 스케줄로 세기를 조절할 필요가 줄어든다.
#  다만 학습 초반 z0_hat 이 아직 무의미할 때 당기면 분포 학습을 방해하므로
#  warmup 구간은 유지한다.)
#
# ★ 주의: lambda 스케일은 center_mode 간 직접 비교가 불가능하다.
#   hinge 는 (excess / r)^2 로 반경 정규화하므로 1/r^2 만큼 증폭된다.
#   digit 5, q=0.5 (r=0.246) 기준 d = 2r 지점에서 실측한 gradient 크기:
#       mse   lambda=1.0  ->  |grad| = 0.49
#       hinge lambda=1.0  ->  |grad| = 8.15     (약 16배)
#   따라서 "hinge lambda=1.0 vs mse lambda=1.0" 은 공정한 비교가 아니다.
#   모드별로 다른 lambda 를 주어 세기를 맞춘다.
LAMBDA_BY_MODE = {
    "mse": [1.0],
    "hinge": [0.1, 1.0],   # 0.1 이 대략 mse lambda=1.0 과 비슷한 세기
}
LAMBDA_WARMUP_START = 0.40   # 이 진행률 전까지는 lambda = 0
LAMBDA_WARMUP_END = 0.60     # 이 진행률에 도달하면 lambda = 최대

if RUN_PILOT and not RUN_FULL:
    RATIOS = [1.0]
    SEEDS = [0]
    MAX_STEPS = 30000
    N_EVAL_PER_CLASS = 50
    N_GEN_FOR_DIVERSITY = 300
else:
    RATIOS = [1.0, 0.5, 0.2]
    SEEDS = [0, 42, 100]
    MAX_STEPS = 100000
    N_EVAL_PER_CLASS = 100
    N_GEN_FOR_DIVERSITY = 500

DDIM_STEPS = 150
BATCH_SIZE = 256
UNKNOWN_THRESHOLD = 0.80
EVAL_RADIUS_QUANTILE = 0.90   # 평가용 in_target_cluster 기준 (기존과 동일하게 유지)

print("EXPERIMENT_NAME :", EXPERIMENT_NAME)
print("RESULT CSV      :", RESULT_CSV)
print("RUN_PILOT/FULL  :", RUN_PILOT, "/", RUN_FULL)
print("center modes    :", CENTER_MODES)
print("radius quantiles:", RADIUS_QUANTILES)
print("distance modes  :", DISTANCE_MODES)
print("ratios / seeds  :", RATIOS, "/", SEEDS)
print("max_steps       :", MAX_STEPS)

n_per_block = 0
if "none" in CENTER_MODES:
    n_per_block += 1
if "mse" in CENTER_MODES:
    n_per_block += len(LAMBDA_BY_MODE["mse"])
if "hinge" in CENTER_MODES:
    n_per_block += (len(LAMBDA_BY_MODE["hinge"]) * len(RADIUS_QUANTILES)
                    * len(DISTANCE_MODES))
print("lambda by mode  :", LAMBDA_BY_MODE)
print("예상 학습 모델 수:", len(RATIOS) * len(SEEDS) * n_per_block)

# ============================================================
# 1. 라이브러리 및 기본 설정
# ============================================================
import time, math, random, json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
from IPython.display import display

if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available. GPU 환경에서 실행하세요.")

device = torch.device("cuda")
print("device:", device, "| GPU:", torch.cuda.device_count())

torch.backends.cudnn.benchmark = True


def set_experiment_seed(seed_value, deterministic=True):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


set_experiment_seed(42)

# ============================================================
# 2. MNIST 및 분류기
# ============================================================
tf = transforms.ToTensor()
train_set = datasets.MNIST(DATA_PATH, train=True, download=True, transform=tf)
test_set = datasets.MNIST(DATA_PATH, train=False, download=True, transform=tf)
print("train:", len(train_set), "test:", len(test_set))


class MNISTClassifierWithUnknown(nn.Module):
    def __init__(self, out_dim=11):
        super().__init__()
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


if not os.path.exists(CLF_PATH):
    raise FileNotFoundError(f"분류기가 없습니다: {CLF_PATH}")

clf = MNISTClassifierWithUnknown(out_dim=11).to(device)
_ckpt = torch.load(CLF_PATH, map_location=device)
if isinstance(_ckpt, dict) and "model_state_dict" in _ckpt:
    _ckpt = _ckpt["model_state_dict"]
clf.load_state_dict(_ckpt)
clf.eval()
for p in clf.parameters():
    p.requires_grad = False
print("classifier loaded:", CLF_PATH)


@torch.no_grad()
def minus11_to_01(x):
    return (x.clamp(-1, 1) + 1) / 2


@torch.no_grad()
def predict_with_unknown(x_gen, threshold=UNKNOWN_THRESHOLD):
    logits = clf(minus11_to_01(x_gen))
    prob = torch.softmax(logits, dim=1)
    conf, pred = prob[:, :10].max(dim=1)
    final = torch.where(conf >= threshold, pred, torch.full_like(pred, 10))
    return final, conf

# ============================================================
# 3. UMAP latent 로드 (기존 캐시 재사용 — 새로 fit 하지 않음)
# ============================================================
import joblib
import umap  # noqa: F401  (joblib 역직렬화에 필요)

X_train_path = f"{SAVE_PATH}/X_train.npy"
y_train_path = f"{SAVE_PATH}/y_train.npy"
Z_train_path = f"{SAVE_PATH}/Z_train.npy"
z_mu_path = f"{SAVE_PATH}/z_mu.npy"
z_std_path = f"{SAVE_PATH}/z_std.npy"

_needed = [UMAP_MODEL_PATH, y_train_path, Z_train_path, z_mu_path, z_std_path]
_missing = [p for p in _needed if not os.path.exists(p)]
if _missing:
    raise FileNotFoundError(
        "UMAP 캐시가 없습니다. 기존 노트북에서 먼저 생성하세요:\n  "
        + "\n  ".join(_missing)
    )

umap_model = joblib.load(UMAP_MODEL_PATH)
y_train = np.load(y_train_path)
Z_train = np.load(Z_train_path)
z_mu = np.load(z_mu_path)
z_std = np.load(z_std_path)
umap_dim = Z_train.shape[1]

Z_train_w = (Z_train - z_mu) / z_std
Z_train_t = torch.tensor(Z_train_w, dtype=torch.float32)
Y_train_t = torch.tensor(y_train, dtype=torch.long)

print("UMAP dataset:", len(Z_train_t), "| latent dim:", umap_dim)


@torch.no_grad()
def umap_decode(z_w):
    z_np = z_w.detach().cpu().numpy() * z_std + z_mu
    x_np = np.clip(umap_model.inverse_transform(z_np), 0, 1)
    x = torch.tensor(x_np, dtype=torch.float32, device=device).view(-1, 1, 28, 28)
    return x * 2 - 1

# ============================================================
# 4. 모델 / DDPM 샘플링
# ============================================================
# NOTE: sinusoidal_emb 의 분모는 (half - 1) 로, 기존
#       run_long_reduced_lambda_experiments.py 와 동일하게 맞춘다.
#       (그래야 이 노트북 결과를 generalization_repeated_results.csv 와
#        직접 비교할 수 있다. v2 스크립트는 half 를 쓰므로 서로 다름.)
def sinusoidal_emb(t, dim=128):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, device=t.device).float() / (half - 1)
    )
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
        self.yemb = nn.Embedding(10, emb_dim)
        self.temb = nn.Sequential(
            nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        self.net = nn.Sequential(
            nn.Linear(k + emb_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, k)
        )

    def forward(self, z, t, y):
        emb = self.temb(sinusoidal_emb(t, self.yemb.embedding_dim) + self.yemb(y))
        return self.net(torch.cat([z, emb], dim=1))


def cosine_beta_schedule(T, s=0.008, device="cuda"):
    x = torch.linspace(0, T, T + 1, device=device)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    return (1 - (ac[1:] / ac[:-1])).clamp(1e-4, 0.999)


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
        ti, tj = idx[i].item(), idx[i + 1].item()
        t = torch.full((B,), ti / (T - 1), device=device)
        eps = model(z, t, y)
        a_t, a_s = abar[ti], abar[tj]
        z0 = (z - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        z = torch.sqrt(a_s) * z0 + torch.sqrt(1 - a_s) * eps
    return z

# ============================================================
# 5. 클래스별 중심 / 반경 / 공분산
# ============================================================
def compute_class_stats(Z_w, y_array, indices=None, quantile=0.90, distance_mode="euclidean"):
    """클래스별 중심, 반경(quantile), 공분산 역행렬을 계산한다.

    반환되는 radius 는 distance_mode 에 대응하는 거리의 quantile 이므로
    euclidean 이면 유클리드 거리, mahalanobis 면 마할라노비스 거리 기준이다.
    """
    if indices is not None:
        Z_w = Z_w[indices]
        y_array = y_array[indices]

    centers, radii, invcovs = [], [], []
    per_digit = {}

    for d in range(10):
        pts = Z_w[y_array == d]
        c = pts.mean(axis=0)
        diff = pts - c

        cov = np.cov(diff.T)
        cov = np.atleast_2d(cov)
        # 수치 안정화: 축이 극도로 납작한 경우 대비
        cov = cov + np.eye(cov.shape[0]) * 1e-6
        inv = np.linalg.inv(cov)

        if distance_mode == "euclidean":
            dist = np.linalg.norm(diff, axis=1)
        elif distance_mode == "mahalanobis":
            dist = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv, diff))
        else:
            raise ValueError("distance_mode must be 'euclidean' or 'mahalanobis'")

        r = float(np.quantile(dist, quantile))
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]

        centers.append(c)
        radii.append(r)
        invcovs.append(inv)
        per_digit[d] = {
            "center": c,
            "radius": r,
            "n": len(pts),
            "axis_ratio": float(np.sqrt(ev[0] / max(ev[-1], 1e-12))),
            "mean_dist": float(dist.mean()),
        }

    centers_t = torch.tensor(np.stack(centers), dtype=torch.float32, device=device)
    radii_t = torch.tensor(np.array(radii), dtype=torch.float32, device=device)
    invcov_t = torch.tensor(np.stack(invcovs), dtype=torch.float32, device=device)
    return per_digit, centers_t, radii_t, invcov_t


# 전체 데이터 기준 요약 (q 별 반경이 얼마나 달라지는지 확인)
_rows = []
for q in RADIUS_QUANTILES + [0.90]:
    st, _, _, _ = compute_class_stats(Z_train_w, y_train, quantile=q)
    for d in range(10):
        _rows.append({"quantile": q, "digit": d,
                      "radius": round(st[d]["radius"], 4),
                      "axis_ratio": round(st[d]["axis_ratio"], 2)})

radius_table = (
    pd.DataFrame(_rows)
    .pivot_table(index="digit", columns="quantile", values="radius")
    .round(4)
)
axis_ratio = pd.DataFrame(_rows).groupby("digit").axis_ratio.first()
radius_table["axis_ratio"] = axis_ratio
print("클래스별 반경 (분위수별) 및 타원 축비")
display(radius_table)

# ============================================================
# 6. center loss 정의
# ============================================================
def batched_distance(z0_hat, y, centers_t, invcov_t=None, distance_mode="euclidean"):
    diff = z0_hat - centers_t[y]
    if distance_mode == "euclidean":
        return torch.norm(diff, dim=1)
    if distance_mode == "mahalanobis":
        M = invcov_t[y]                                  # (B, k, k)
        quad = torch.einsum("bi,bij,bj->b", diff, M, diff)
        return torch.sqrt(quad.clamp_min(1e-12))
    raise ValueError("distance_mode must be 'euclidean' or 'mahalanobis'")


def center_loss_fn(z0_hat, y, centers_t, radii_t=None, invcov_t=None,
                   center_mode="hinge", distance_mode="euclidean"):
    """center_mode:
         none  : 0
         mse    : 기존 방식 — 항상 중심으로 당김
         hinge  : 반경 밖으로 벗어난 만큼만 당김 (반경 안쪽 gradient = 0)
    """
    if center_mode == "none":
        return torch.tensor(0.0, device=z0_hat.device), 0.0

    if center_mode == "mse":
        loss = F.mse_loss(z0_hat, centers_t[y])
        return loss, 1.0

    if center_mode == "hinge":
        if radii_t is None:
            raise ValueError("hinge 모드에는 radii_t 가 필요합니다.")
        d = batched_distance(z0_hat, y, centers_t, invcov_t, distance_mode)
        r = radii_t[y].clamp_min(1e-6)
        excess = torch.clamp(d - r, min=0.0)
        active = (excess > 0).float().mean().item()      # 실제로 힘을 받은 비율
        return ((excess / r) ** 2).mean(), active

    raise ValueError("center_mode must be 'none', 'mse', or 'hinge'")


def lambda_warmup(step, max_steps, lambda_max,
                  start_ratio=LAMBDA_WARMUP_START, end_ratio=LAMBDA_WARMUP_END):
    """진행도 기반 스케줄은 warmup 에만 쓴다.

    학습 초반에는 z0_hat 이 아직 무의미해서 그때 당기면 분포 학습 자체를 방해한다.
    warmup 이후에는 고정값이며, 세기 조절은 hinge 가 샘플별로 담당한다.
    (기존 cosine_center_weight 의 final_mult 급증 구간은 제거)
    """
    p = step / max_steps
    if p < start_ratio:
        return 0.0
    if p < end_ratio:
        u = (p - start_ratio) / (end_ratio - start_ratio)
        return lambda_max * (0.5 - 0.5 * math.cos(math.pi * u))
    return lambda_max

# ============================================================
# 7. DDPM 학습 (radius-hinge center loss 지원)
# ============================================================
def make_reduced_loader(ratio=1.0, batch_size=256, seed=42):
    rng = np.random.default_rng(seed)
    y_np = Y_train_t.numpy()
    idx = []
    for d in range(10):
        di = np.where(y_np == d)[0]
        idx.extend(rng.choice(di, size=max(1, int(len(di) * ratio)), replace=False).tolist())
    idx = np.asarray(idx, dtype=np.int64)
    rng.shuffle(idx)

    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(TensorDataset(Z_train_t[idx], Y_train_t[idx]),
                    batch_size=batch_size, shuffle=True, num_workers=0,
                    pin_memory=True, generator=g)
    return dl, idx


def train_ddpm_hinge(max_steps, train_loader, save_path,
                     centers_t=None, radii_t=None, invcov_t=None,
                     center_mode="none", distance_mode="euclidean",
                     lambda_max=1.0, lr=2e-4, log_every=None):
    k = umap_dim
    model = CondMLP(k=k, emb_dim=128, hidden=512).to(device)

    if save_path is not None and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
        model.eval()
        print(f"[LOAD] {os.path.basename(save_path)}")
        return model, float("nan")   # 반환 형태를 학습 경로와 통일

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ema = EMA(model, decay=0.999)
    log_every = log_every or max(1, max_steps // 5)

    it = iter(train_loader)
    t_train = 0.0
    active_hist = []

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
        lam = 0.0
        active = 0.0

        if center_mode != "none":
            a = abar[ti].view(-1, 1)
            z0_hat = (zt - torch.sqrt(1 - a) * eps_hat) / torch.sqrt(a)
            loss_center, active = center_loss_fn(
                z0_hat, y, centers_t, radii_t, invcov_t,
                center_mode=center_mode, distance_mode=distance_mode
            )
            lam = lambda_warmup(step, max_steps, lambda_max)
            active_hist.append(active)

        loss = loss_ddpm + lam * loss_center

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        ema.update(model)
        t_train += time.time() - t0

        if step % log_every == 0:
            print(f"  step={step:>7} | ddpm={loss_ddpm.item():.4f} "
                  f"| center={loss_center.item():.4f} | lambda={lam:.3f} "
                  f"| active={active*100:5.1f}% | {t_train:.0f}s")

    model_ema = CondMLP(k=k, emb_dim=128, hidden=512).to(device)
    ema.copy_to(model_ema)
    model_ema.eval()
    if save_path is not None:
        torch.save(model_ema.state_dict(), save_path)
        print(f"  [SAVE] {os.path.basename(save_path)}")

    mean_active = float(np.mean(active_hist)) if active_hist else 0.0
    return model_ema, mean_active

# ============================================================
# 8. 평가: 정확도 + 다양성
# ============================================================
from sklearn.neighbors import NearestNeighbors

# 평가용 반경은 기존과 동일하게 90% 로 고정 (조건 간 비교 기준을 통일)
eval_stats, eval_centers, eval_radii, _ = compute_class_stats(
    Z_train_w, y_train, quantile=EVAL_RADIUS_QUANTILE, distance_mode="euclidean"
)


@torch.no_grad()
def sample_latents(model, digit, n, batch=100):
    out = []
    remain = n
    while remain > 0:
        b = min(batch, remain)
        y = torch.full((b,), digit, device=device, dtype=torch.long)
        out.append(ddim_sample_batch_vec(model, y, k=umap_dim, steps=DDIM_STEPS))
        remain -= b
    return torch.cat(out, dim=0)


def diversity_for_digit(z_gen_w, digit, k=5):
    """생성 latent(whitened)와 실제 latent 분포를 비교한다."""
    gen = z_gen_w.detach().cpu().numpy()
    real = Z_train_w[y_train == digit]

    cov_g = np.atleast_2d(np.cov(gen.T)) + np.eye(gen.shape[1]) * 1e-12
    cov_r = np.atleast_2d(np.cov(real.T)) + np.eye(real.shape[1]) * 1e-12
    area = float(np.sqrt(max(np.linalg.det(cov_g), 0) / max(np.linalg.det(cov_r), 1e-30)))
    std_ratio = float(np.mean(gen.std(axis=0) / (real.std(axis=0) + 1e-12)))

    # coverage: 실제 샘플의 k-NN 반경 안에 생성 샘플이 하나라도 있는 비율
    sub = real if len(real) <= 3000 else real[
        np.random.default_rng(0).choice(len(real), 3000, replace=False)
    ]
    nn_r = NearestNeighbors(n_neighbors=k + 1).fit(sub)
    d_rr, _ = nn_r.kneighbors(sub)
    radii_knn = d_rr[:, k]
    nn_g = NearestNeighbors(n_neighbors=1).fit(gen)
    d_rg, _ = nn_g.kneighbors(sub)
    coverage = float((d_rg[:, 0] <= radii_knn).mean())

    # 생성 샘플끼리의 최근접거리 (붕괴하면 작아짐)
    nn_gg = NearestNeighbors(n_neighbors=2).fit(gen)
    d_gg, _ = nn_gg.kneighbors(gen)
    nn_ratio = float(d_gg[:, 1].mean() / (d_rr[:, 1].mean() + 1e-12))

    return {"cov_area_ratio": area, "std_ratio": std_ratio,
            "coverage": coverage, "mean_nn_dist_ratio": nn_ratio}


@torch.no_grad()
def evaluate_model(model, n_eval_per_class=100, n_div=300):
    rows, div_rows = [], []

    for digit in range(10):
        n = max(n_eval_per_class, n_div)
        z_w = sample_latents(model, digit, n)

        # umap_decode(inverse_transform) 는 CPU 바운드로 이 평가의 병목이다.
        # 다양성 지표는 latent 만으로 계산하므로, 분류에 필요한 만큼만 디코드한다.
        # (전량 디코드 대비 n_div/n_eval_per_class 배 절약)
        x = umap_decode(z_w[:n_eval_per_class])
        pred, conf = predict_with_unknown(x)

        pred_np = pred.cpu().numpy()
        z_eval = z_w[:n_eval_per_class].cpu().numpy()
        c = eval_stats[digit]["center"]
        r = eval_stats[digit]["radius"]
        dist = np.linalg.norm(z_eval - c, axis=1)

        for i in range(n_eval_per_class):
            status = ("unknown" if pred_np[i] == 10
                      else "correct" if pred_np[i] == digit else "wrong")
            rows.append({"target_digit": digit, "status": status,
                         "in_target_cluster": bool(dist[i] <= r),
                         "dist_over_radius": float(dist[i] / r)})

        d = diversity_for_digit(z_w[:n_div], digit)
        d["target_digit"] = digit
        div_rows.append(d)

    df = pd.DataFrame(rows)
    dv = pd.DataFrame(div_rows)
    summary = {
        "accuracy": (df.status == "correct").mean() * 100,
        "wrong_rate": (df.status == "wrong").mean() * 100,
        "unknown_rate": (df.status == "unknown").mean() * 100,
        "in_target_cluster_rate": df.in_target_cluster.mean() * 100,
        "mean_dist_over_radius": df.dist_over_radius.mean(),
        "cov_area_ratio": dv.cov_area_ratio.mean(),
        "std_ratio": dv.std_ratio.mean(),
        "coverage": dv.coverage.mean(),
        "mean_nn_dist_ratio": dv.mean_nn_dist_ratio.mean(),
    }
    return summary, df, dv

# ============================================================
# 9. 실험 러너 (strict key)
# ============================================================
KEY_COLS = ["experiment_name", "center_mode", "distance_mode", "radius_quantile",
            "lambda_max", "ratio", "seed", "max_steps", "ddim_steps", "n_eval_per_class"]


def make_key(row):
    return (
        str(row["experiment_name"]), str(row["center_mode"]), str(row["distance_mode"]),
        round(float(row["radius_quantile"]), 4), round(float(row["lambda_max"]), 4),
        round(float(row["ratio"]), 3), int(row["seed"]), int(row["max_steps"]),
        int(row["ddim_steps"]), int(row["n_eval_per_class"]),
    )


def load_done(result_csv):
    if not os.path.exists(result_csv):
        return pd.DataFrame(), set()
    df = pd.read_csv(result_csv)
    if not set(KEY_COLS).issubset(df.columns):
        print("[WARN] 키 컬럼이 없는 구형 CSV. 새로 시작합니다.")
        return pd.DataFrame(), set()
    return df, {make_key(r) for _, r in df.iterrows()}


def model_filename(center_mode, distance_mode, q, lam, ratio, seed, max_steps):
    tag = int(round(ratio * 100))
    if center_mode == "none":
        stem = f"{EXPERIMENT_NAME}_none_ratio{tag}_seed{seed}_steps{max_steps}"
    elif center_mode == "mse":
        stem = f"{EXPERIMENT_NAME}_mse_lam{lam}_ratio{tag}_seed{seed}_steps{max_steps}"
    else:
        stem = (f"{EXPERIMENT_NAME}_hinge_{distance_mode}_q{int(q*100)}"
                f"_lam{lam}_ratio{tag}_seed{seed}_steps{max_steps}")
    return f"{SAVE_PATH}/{stem.replace('.', 'p')}.pt"


def build_conditions():
    conds = []
    for ratio in RATIOS:
        for seed in SEEDS:
            if "none" in CENTER_MODES:
                conds.append(dict(center_mode="none", distance_mode="euclidean",
                                  radius_quantile=0.0, lambda_max=0.0,
                                  ratio=ratio, seed=seed))
            if "mse" in CENTER_MODES:
                for lam in LAMBDA_BY_MODE["mse"]:
                    conds.append(dict(center_mode="mse", distance_mode="euclidean",
                                      radius_quantile=0.0, lambda_max=lam,
                                      ratio=ratio, seed=seed))
            if "hinge" in CENTER_MODES:
                for dm in DISTANCE_MODES:
                    for q in RADIUS_QUANTILES:
                        for lam in LAMBDA_BY_MODE["hinge"]:
                            conds.append(dict(center_mode="hinge", distance_mode=dm,
                                              radius_quantile=q, lambda_max=lam,
                                              ratio=ratio, seed=seed))
    return conds


def run_experiment(result_csv=RESULT_CSV, max_steps=None, n_eval=None, n_div=None):
    max_steps = max_steps or MAX_STEPS
    n_eval = n_eval or N_EVAL_PER_CLASS
    n_div = n_div or N_GEN_FOR_DIVERSITY

    old_df, done = load_done(result_csv)
    rows = old_df.to_dict("records") if len(old_df) else []
    conds = build_conditions()
    print(f"총 조건 {len(conds)}개 | 이미 완료 {len(done)}개\n")

    for i, cd in enumerate(conds, 1):
        row = dict(cd)
        row.update(experiment_name=EXPERIMENT_NAME, max_steps=max_steps,
                   ddim_steps=DDIM_STEPS, n_eval_per_class=n_eval)
        key = make_key(row)

        detail = ""
        if cd["center_mode"] == "hinge":
            detail = f"/{cd['distance_mode']}/q={cd['radius_quantile']:g}"
        label = (f"[{i}/{len(conds)}] {cd['center_mode']}{detail}"
                 f" ratio={cd['ratio']} seed={cd['seed']}")
        if key in done:
            print(f"{label}  [SKIP]")
            continue
        print("=" * 88)
        print(label)

        set_experiment_seed(cd["seed"])
        loader, idx = make_reduced_loader(cd["ratio"], BATCH_SIZE, cd["seed"])

        # 중심/반경은 반드시 '학습에 쓰인 부분집합'으로만 계산한다 (정보 누출 방지)
        q_for_stats = cd["radius_quantile"] if cd["center_mode"] == "hinge" else 0.90
        _, centers_t, radii_t, invcov_t = compute_class_stats(
            Z_train_w, y_train, indices=idx,
            quantile=q_for_stats, distance_mode=cd["distance_mode"]
        )

        path = model_filename(cd["center_mode"], cd["distance_mode"], cd["radius_quantile"],
                              cd["lambda_max"], cd["ratio"], cd["seed"], max_steps)

        set_experiment_seed(cd["seed"] + 12345)
        t0 = time.time()
        out = train_ddpm_hinge(
            max_steps=max_steps, train_loader=loader, save_path=path,
            centers_t=centers_t, radii_t=radii_t, invcov_t=invcov_t,
            center_mode=cd["center_mode"], distance_mode=cd["distance_mode"],
            lambda_max=cd["lambda_max"],
        )
        model, mean_active = out
        train_sec = time.time() - t0

        summary, _, _ = evaluate_model(model, n_eval_per_class=n_eval, n_div=n_div)
        row.update(summary)
        row.update(n_train=len(idx), model_path=path,
                   mean_active_ratio=mean_active, train_seconds=round(train_sec, 1))

        rows.append(row)
        done.add(key)
        pd.DataFrame(rows).to_csv(result_csv, index=False, encoding="utf-8-sig")
        print(f"  → acc={summary['accuracy']:.1f}%  "
              f"cov_area={summary['cov_area_ratio']:.3f}  "
              f"coverage={summary['coverage']:.3f}  "
              f"in_cluster={summary['in_target_cluster_rate']:.1f}%")

    return pd.DataFrame(rows)

# ============================================================
# 10. 실험 실행
# ============================================================
if RUN_PILOT or RUN_FULL:
    results = run_experiment()
    display(results.round(4))
else:
    results = pd.read_csv(RESULT_CSV) if os.path.exists(RESULT_CSV) else pd.DataFrame()
    print("RUN_PILOT / RUN_FULL 이 모두 False 입니다. 기존 결과만 로드합니다.")
    if len(results):
        display(results.round(4))

# ============================================================
# 11. 정확도 vs 다양성 trade-off
# ============================================================
# ★ 같은 CSV 에 파일럿(30k step / n_eval=50) 과 본실험(100k step / n_eval=100)
#   결과가 함께 쌓인다. cond_label 에는 max_steps 가 없으므로 필터 없이
#   groupby 하면 학습량이 다른 행이 한 그룹으로 평균되어 결론이 오염된다.
#   현재 스위치가 가리키는 MAX_STEPS 행만 골라서 본다.
if len(results):
    _sel = results[results.max_steps == MAX_STEPS].copy()
    print(f"분석 대상: max_steps={MAX_STEPS} → {len(_sel)}행 "
          f"(CSV 전체 {len(results)}행)")
    if len(_sel) == 0:
        print(f"  [WARN] max_steps={MAX_STEPS} 인 행이 없습니다. "
              f"CSV 에 있는 값: {sorted(results.max_steps.unique())}")
else:
    _sel = results

if len(_sel):
    def cond_label(r):
        if r.center_mode == "none":
            return "none"
        if r.center_mode == "mse":
            return f"mse (기존) lam={r.lambda_max:g}"
        return f"hinge q={r.radius_quantile:g} lam={r.lambda_max:g}"

    df = _sel.copy()
    df["condition"] = df.apply(cond_label, axis=1)

    agg = (df.groupby("condition")
             .agg(n=("accuracy", "size"),
                  accuracy=("accuracy", "mean"),
                  unknown=("unknown_rate", "mean"),
                  in_cluster=("in_target_cluster_rate", "mean"),
                  cov_area=("cov_area_ratio", "mean"),
                  coverage=("coverage", "mean"),
                  nn_ratio=("mean_nn_dist_ratio", "mean"),
                  active=("mean_active_ratio", "mean"))
             .round(3))
    print("조건별 요약")
    display(agg)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

    ax[0].scatter(df.cov_area_ratio, df.accuracy, s=90)
    for _, r in df.iterrows():
        ax[0].annotate(r.condition, (r.cov_area_ratio, r.accuracy),
                       fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax[0].axvline(1.0, ls="--", c="gray", lw=1)
    ax[0].set_xlabel("cov_area_ratio  (1.0 = 실제 분포와 같은 퍼짐)")
    ax[0].set_ylabel("accuracy (%)")
    ax[0].set_title(f"정확도 vs 분포 퍼짐  (왼쪽으로 갈수록 붕괴) | {MAX_STEPS} step")
    ax[0].grid(alpha=0.3)

    ax[1].scatter(df.coverage, df.accuracy, s=90, c="tab:orange")
    for _, r in df.iterrows():
        ax[1].annotate(r.condition, (r.coverage, r.accuracy),
                       fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax[1].set_xlabel("coverage  (실제 분포를 얼마나 덮는가)")
    ax[1].set_ylabel("accuracy (%)")
    ax[1].set_title(f"정확도 vs 커버리지 | {MAX_STEPS} step")
    ax[1].grid(alpha=0.3)

    plt.tight_layout()
    # 백그라운드 실행 대비: 화면 출력과 별개로 파일로도 남긴다.
    # step 수를 파일명에 넣어 파일럿/본실험 그림이 서로 덮어쓰지 않게 한다.
    _fig_path = f"{RESULT_PATH}/{EXPERIMENT_NAME}_tradeoff_steps{MAX_STEPS}.png"
    plt.savefig(_fig_path, dpi=140, bbox_inches="tight")
    print("[FIG SAVED]", _fig_path)
    plt.show()
else:
    print("결과가 없습니다. 먼저 실험을 실행하세요.")

# ============================================================
# 12. 생성 분포 시각화 — 조건별로 실제 분포와 겹쳐 보기
# ============================================================
def plot_generated_vs_real(model, digit=5, n=400, title=""):
    z_w = sample_latents(model, digit, n)
    gen = z_w.cpu().numpy() * z_std + z_mu

    idx = np.random.default_rng(0).choice(len(Z_train), 12000, replace=False)
    plt.figure(figsize=(8.5, 7))
    plt.scatter(Z_train[idx, 0], Z_train[idx, 1], c=y_train[idx],
                cmap="tab10", s=5, alpha=0.15)
    plt.scatter(gen[:, 0], gen[:, 1], s=18, c="black", alpha=0.75,
                label=f"generated {digit} (n={n})")

    c = eval_stats[digit]["center"] * z_std.squeeze(0) + z_mu.squeeze(0)
    r = eval_stats[digit]["radius"] * float(np.mean(z_std))
    plt.gca().add_patch(plt.Circle(c, r, fill=False, ls="--", lw=2,
                                   label="radius 90%"))
    plt.scatter(*c, s=220, marker="*", edgecolors="black", c="red",
                label="centroid", zorder=5)
    plt.title(title or f"generated digit {digit}")
    plt.xlabel("UMAP-1"); plt.ylabel("UMAP-2")
    plt.legend(); plt.grid(alpha=0.2)
    plt.tight_layout(); plt.show()


# 사용 예: 학습이 끝난 뒤 조건별 모델을 불러와 비교
#
# for _, r in results.iterrows():
#     m = CondMLP(k=umap_dim, emb_dim=128, hidden=512).to(device)
#     m.load_state_dict(torch.load(r.model_path, map_location=device)); m.eval()
#     plot_generated_vs_real(m, digit=5, title=f"{r.center_mode} q={r.radius_quantile:g}")
print("plot_generated_vs_real() 준비 완료")
