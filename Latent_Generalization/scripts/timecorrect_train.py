# Snapshot of gm/train.py; adds startup-inclusive timing for comparison with step-based runs.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""공용 학습 루프. Diffusion 과 Flow Matching 이 **이 함수 하나를 공유한다**.

두 방법이 다른 것은 `method.training_loss(net, x, y)` 한 줄뿐이다. 옵티마이저,
LR 스케줄, EMA, grad clip, AMP, 배치 순서, 시드, 로깅 주기가 전부 같은 코드에서
나오므로 "학습 설정이 달라서 이겼다" 는 반박이 원천적으로 불가능하다.

기록하는 것
    step, 누적 wall-clock, loss(이동평균), it/s
    → 같은 **업데이트 수**, 같은 **벽시계 시간** 두 축에서 각각 비교할 수 있다.
      (OT 커플링처럼 업데이트 수엔 안 잡히고 시간엔 잡히는 비용이 있기 때문)
"""
import time

import pandas as pd
import torch

from gm.utils import EMA, human, save_ckpt


def lr_at(step, base_lr, warmup):
    return base_lr * min(1.0, (step + 1) / max(warmup, 1))


def _log(*a, **k):
    """★ flush 한다. 기본 `print` 를 쓰면 파일로 리다이렉트할 때 stdout 이 블록
    버퍼링(8KB)이라 진행 줄이 ~19,000 step 마다 뭉쳐 나온다 — 긴 학습에서 발산을
    제때 못 본다 (2026-09-23 전역PCA run 에서 실측)."""
    print(*a, **{**k, "flush": True})


def train(net, method, batches, steps, out_prefix, lr=2e-4, warmup=None, batch=128,
          p_uncond=0.1, ema_decay=0.9999, grad_clip=1.0, log_every=200,
          ckpt_steps=(), ckpt_hours=(), cfg=None, amp=True, guide=None, log=_log,
          max_seconds=None, ckpt_every_sec=None, exclude_startup=True):
    """max_seconds 를 주면 **벽시계 학습시간**으로 멈춘다 (steps 는 상한으로만 쓰임).
    ckpt_every_sec 를 주면 그 간격마다 `_m{분:04d}.pt` 로 저장한다. 시간 기준이라
    픽셀·잠재의 시간 해상도가 같다 (step 기준이면 잠재가 더 촘촘해진다).

    ★ 시간 모드에서는 warmup 을 명시해야 한다. 기본식 min(5000, steps//20) 은 steps 에
      묶여 있어서, 상한용 큰 steps 를 넣으면 기존 run 과 warmup 이 달라진다."""
    dev = next(net.parameters()).device
    warmup = warmup if warmup is not None else min(5000, max(steps // 20, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    ema = EMA(net, ema_decay)
    rows, run, t_start, t_pause = [], None, time.perf_counter(), 0.0
    ckpt_steps = sorted(set(list(ckpt_steps) + ([] if max_seconds else [steps])))
    hours_left = sorted(ckpt_hours)
    next_tick = ckpt_every_sec
    dtype = torch.bfloat16 if amp else torch.float32
    net.train()

    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, warmup)
        x, y = batches()
        with torch.autocast("cuda", dtype=dtype, enabled=amp):
            loss = method.training_loss(net, x, y, p_uncond=p_uncond,
                                        guide=guide, step=step, max_steps=steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        opt.step()
        ema.update(net, step)

        l = loss.item()
        if step == 0 and max_seconds is not None and exclude_startup:
            # 첫 step 은 cuDNN autotune·CUDA 초기화로 수십 초가 걸린다 (MNIST 실측 27s).
            # 기준시간이 15분인 경우 3% 라, 시간 모드에서는 prep 처럼 따로 적고 시계를 0 에서 시작
            startup_seconds = time.perf_counter() - t_start
            t_start = time.perf_counter()
            log(f"  [시작비용] 첫 step {startup_seconds:.1f}s — 학습시간에서 제외")
            if cfg is not None:
                cfg["startup_seconds"] = round(startup_seconds, 1)
        run = l if run is None else 0.98 * run + 0.02 * l
        if (step + 1) % log_every == 0 or step == 0:
            el = time.perf_counter() - t_start - t_pause
            rows.append(dict(step=step + 1, seconds=round(el, 2), loss=round(run, 5),
                             it_per_s=round((step + 1) / el, 2), grad_norm=round(float(gn), 3),
                             lr=round(lr_at(step, lr, warmup), 7),
                             lam=round(getattr(method, "last_lam", 0.0), 3)))
            log(f"  step {step+1:>7d}/{steps}  loss {run:.4f}  {(step+1)/el:5.1f} it/s  "
                f"{human(el)}  eta {human((steps-step-1)/max((step+1)/el,1e-9))}")

        el = time.perf_counter() - t_start - t_pause
        hit_h = hours_left and el >= hours_left[0] * 3600
        hit_t = next_tick is not None and el >= next_tick
        done_t = max_seconds is not None and el >= max_seconds
        if (step + 1) in ckpt_steps or hit_h or hit_t or done_t:
            t0 = time.perf_counter()
            tags = []
            if hit_h:
                tags.append(f"h{hours_left.pop(0):g}")
            if hit_t or done_t:
                # 이름은 '예정된 눈금(분)' 으로 붙인다. 실제 초는 체크포인트 안 seconds 에 있다
                mark = next_tick if hit_t else max_seconds
                tags.append(f"m{round(mark / 60):04d}")
                while next_tick is not None and el >= next_tick:
                    next_tick += ckpt_every_sec
            if (step + 1) in ckpt_steps:
                tags.append(f"s{step+1}")
            for tag in dict.fromkeys(tags):
                save_ckpt(f"{out_prefix}_{tag}.pt", net, ema, cfg, step + 1, el)
                log(f"  [ckpt] {out_prefix}_{tag}.pt  step {step+1}  ({human(el)})")
            pd.DataFrame(rows).to_csv(f"{out_prefix}_trainlog.csv", index=False)
            t_pause += time.perf_counter() - t0          # 저장 시간은 학습시간에서 뺀다
            if done_t:
                log(f"  [시간 상한] {human(el)} ≥ {human(max_seconds)} — 종료")
                break

    el = time.perf_counter() - t_start - t_pause
    pd.DataFrame(rows).to_csv(f"{out_prefix}_trainlog.csv", index=False)
    return ema, el, pd.DataFrame(rows)
