# archive — 과거 실험 노트북 (2026.08.05 정리)

현재 연구(UMAP latent + Center Guidance)로 이어지는 계보상의 과거 노트북들입니다.
**기록 보존용**이며, 정본은 프로젝트 최상위에 있습니다.

## 경로 앵커 셀

이동으로 상대경로가 깨지지 않도록, 각 노트북 **맨 앞에 경로 앵커 셀 1개만 추가**했습니다.
기존 셀은 코드·출력 모두 원본 그대로입니다.

```python
DEFAULT_PROJECT_ROOT = Path("/home/ldh3122/SCLAB_2026FW")
PROJECT_ROOT = Path(os.environ.get("EXPERIMENT_ROOT", str(DEFAULT_PROJECT_ROOT))).resolve()
os.chdir(PROJECT_ROOT)
```

이 셀을 먼저 실행하면 작업 디렉토리가 프로젝트 루트로 돌아가므로,
기존 셀의 `./data`, `./saved_models`, `./eval_cache`, `./experiment_results`,
`./report_outputs` 가 **이동 전과 완전히 동일하게** 동작합니다.
다른 서버/경로에서는 `EXPERIMENT_ROOT` 환경변수로 덮어쓰면 됩니다.

## 계보

| 폴더 | 시기 | 주제 | 개수 |
|---|---|---|---|
| `01_2026-02~04_pca_ae/` | 2/19~4/4 | 원본 이미지 · PCA · AutoEncoder latent + DDPM/Rectified-Flow | 13 |
| `02_2026-04~06_umap_ddpm/` | 4/30~6/4 | **UMAP latent**로 전환 + DDPM/RF | 5 |
| `03_2026-06~07_center_loss/` | 6/30~7/30 | **Center Loss** 도입 | 5 |
| `04_2026-07_center_guidance/` | 7/29~7/30 | **Center Guidance (generalized)** | 5 |

## 최상위에 남은 정본

2026-09-17 정리로 루트에 있던 노트북은 `notebooks/` 아래로 옮겨졌다 (경로 앵커 셀은 그대로 동작).
아래 표에서 `2026.06.10.ipynb` · `Center_DDPM_Generalized_v2_results_viewer_fixed.ipynb` ·
`INR_sine_activation.ipynb` 는 그 뒤 `archive/2026FW/04_old_notebooks/` 로 내려갔다.

| 파일 | 역할 |
|---|---|
| `2026.06.10.ipynb` | B그룹(UMAP+DDPM/RF) 정본 |
| `2026.07.16_final report.ipynb` | C그룹(Center Loss) 리포트 정본 |
| `2026.07.30_results_viewer_fixed.ipynb` | C그룹 결과 확인 정본 (경로 수정본) |
| `Center_DDPM_Generalized_v2_results_viewer_fixed.ipynb` | D그룹(Center Guidance) 정본 |
| `INR_sine_activation.ipynb` | 독립 주제 (INR sine activation) |

## 미해결 항목

- `04_2026-07_center_guidance/2026.07.30_3.ipynb` 는 `Center_DDPM_Generalized.ipynb` 와
  19셀 중 17셀이 동일하지만, **`train_ddpm_umap_generalized` 와 `make_generalized_key`
  두 함수의 내부 구현이 다릅니다.** 최상위 `run_long_center_ddpm_generalized_v2.py`
  (현재 백그라운드 실행 중)에도 같은 이름의 함수가 있으므로, 셋을 비교해
  어느 쪽이 최신 로직인지 확정해야 합니다.

- `INR_sine_activation.ipynb` 는 `./model_save/sine.weights.h5` 를 참조하는데
  해당 디렉토리가 프로젝트에 없습니다 (이번 정리와 무관한 기존 상태).

## 함께 정리된 것

- `_trash_20260805/` — 중복 노트북 6개 + 최상위 `.ipynb_checkpoints/` (64MB).
  출력까지 상위 파일에 100% 보존됨을 셀 단위로 검증 후 격리.
  **2026-09-17 삭제됨** (`docs/CLEANUP_20260917.md`).
