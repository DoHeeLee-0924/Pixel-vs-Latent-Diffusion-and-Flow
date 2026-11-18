#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Center DDPM v2 결과 요약 + 보고서 그림 생성 (노트북 없이 단독 실행).

뷰어 노트북은 Jupyter 로 열어둔 채 저장하면 디스크의 수정이 덮어써진다.
이 스크립트는 그런 사고와 무관하게 병합 CSV 에서 같은 표/그림을 만든다.

  python3 report_center_v2_figures.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(ROOT, "experiment_results")
OUT = os.path.join(ROOT, "report_outputs")
os.makedirs(OUT, exist_ok=True)

MERGED = os.path.join(RD, "Center_DDPM_Generalized_100k_v2_merged_results.csv")
MAIN = os.path.join(RD, "Center_DDPM_Generalized_100k_v2_results.csv")

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "DejaVu Sans"      # 그림 텍스트는 전부 영문


def load():
    """병합본 우선. 없으면 main + 워커 CSV 를 즉석에서 합친다."""
    if os.path.exists(MERGED):
        d = pd.read_csv(MERGED)
        print(f"[LOAD] 병합본 {len(d)}행  ({os.path.basename(MERGED)})")
        return d
    parts = [pd.read_csv(MAIN)]
    parts += [pd.read_csv(f) for f in
              sorted(glob.glob(os.path.join(RD, "Center_DDPM_Generalized_100k_v2_p?_results.csv")))]
    d = pd.concat(parts, ignore_index=True)
    key = ["model", "ratio", "seed", "final_lambda", "guidance_mode",
           "max_steps", "ddim_steps", "rf_nfe", "n_eval_per_class"]
    d = d.drop_duplicates(subset=key, keep="last")
    print(f"[LOAD] 병합본이 없어 즉석 병합: {len(d)}행 "
          f"(merge_center_v2_results.py --apply 권장)")
    return d


def check(d):
    n = d[d.model == "DDPM_CenterGuided"].pivot_table(
        index="ratio", columns="final_lambda", values="accuracy", aggfunc="size")
    bad = (n != 5).sum().sum()
    print(f"\n[CHECK] ratio×lambda 셀 {n.size}개 중 seed 5개가 아닌 셀: {bad}개")
    if bad:
        print(n.to_string())
        print("  ↑ seed 가 모자란 셀이 있으면 그 선은 신뢰할 수 없습니다.")
    return bad == 0


def model_summary(d):
    g = (d.groupby("model")
           .agg(n=("accuracy", "size"), accuracy=("accuracy", "mean"),
                wrong=("wrong_rate", "mean"), unknown=("unknown_rate", "mean"),
                in_cluster=("in_target_cluster_rate", "mean"),
                path_len=("mean_path_length", "mean"),
                tortuosity=("mean_tortuosity", "mean"))
           .round(2))
    print("\n=== 모델별 전체 평균 ===")
    print(g.to_string())
    g.to_csv(os.path.join(RD, "Center_DDPM_Generalized_100k_v2_model_summary.csv"),
             encoding="utf-8-sig")
    return g


def improvement(d):
    """DDPM_CenterGuided − DDPM_NoCenter (같은 ratio/seed 끼리 짝지어 차이)."""
    keys = ["ratio", "seed"]
    base = (d[d.model == "DDPM_NoCenter"][keys + ["accuracy", "unknown_rate",
                                                  "mean_tortuosity"]]
            .rename(columns={"accuracy": "b_acc", "unknown_rate": "b_unk",
                             "mean_tortuosity": "b_tort"}))
    gd = d[d.model == "DDPM_CenterGuided"]
    rf = (d[d.model == "RF_NoCenter"][keys + ["mean_tortuosity"]]
          .rename(columns={"mean_tortuosity": "rf_tort"}))

    c = gd.merge(base, on=keys, how="left").merge(rf, on=keys, how="left")
    c["accuracy_gain"] = c.accuracy - c.b_acc
    c["unknown_reduction"] = c.b_unk - c.unknown_rate
    c["tortuosity_reduction"] = c.b_tort - c.mean_tortuosity
    c["tortuosity_gap_to_rf"] = c.mean_tortuosity - c.rf_tort

    s = (c.groupby(["ratio", "final_lambda"])
           .agg(accuracy_gain=("accuracy_gain", "mean"),
                unknown_reduction=("unknown_reduction", "mean"),
                tortuosity_reduction=("tortuosity_reduction", "mean"),
                tortuosity_gap_to_rf=("tortuosity_gap_to_rf", "mean"),
                n=("seed", "count"))
           .reset_index())
    print("\n=== accuracy gain (CenterGuided − NoCenter, %p) ===")
    print(s.pivot(index="ratio", columns="final_lambda", values="accuracy_gain")
           .round(1).sort_index(ascending=False).to_string())
    s.to_csv(os.path.join(RD, "Center_DDPM_Generalized_100k_v2_improvement_summary.csv"),
             index=False, encoding="utf-8-sig")
    return s


def plot_by_lambda(s, col, ylabel, title, fname):
    plt.figure(figsize=(10, 6))
    for ratio, sub in s.groupby("ratio"):
        sub = sub.sort_values("final_lambda")
        plt.plot(sub.final_lambda, sub[col], marker="o", linewidth=2,
                 label=f"Data ratio {int(round(ratio * 100))}%")
    plt.xlabel("Final effective lambda")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=9)
    plt.tight_layout()
    p = os.path.join(OUT, fname)
    plt.savefig(p, dpi=200, bbox_inches="tight")
    plt.close()
    print("  saved:", p)


def main():
    d = load()
    check(d)
    model_summary(d)
    s = improvement(d)

    print("\n=== 그림 ===")
    plot_by_lambda(s, "accuracy_gain", "Accuracy gain over DDPM NoCenter (%)",
                   "Effect of UMAP Center Guidance on DDPM Accuracy",
                   "fig_accuracy_gain_center_guidance.png")
    plot_by_lambda(s, "unknown_reduction", "Unknown rate reduction (%)",
                   "Effect of UMAP Center Guidance on Unknown Rate",
                   "fig_unknown_reduction_center_guidance.png")
    plot_by_lambda(s, "tortuosity_reduction", "Tortuosity reduction",
                   "Effect of UMAP Center Guidance on DDPM Path Stability",
                   "fig_tortuosity_reduction_center_guidance.png")
    plot_by_lambda(s, "tortuosity_gap_to_rf", "Tortuosity gap to RF",
                   "Path Geometry Gap Between Center-guided DDPM and RF",
                   "fig_tortuosity_gap_to_rf.png")


if __name__ == "__main__":
    main()
