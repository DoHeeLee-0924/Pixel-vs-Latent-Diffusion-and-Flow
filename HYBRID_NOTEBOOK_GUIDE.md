# Hybrid 실행 구조

## 1. 장시간 실험 실행

```bash
chmod +x run_hybrid_background.sh

# 2026.07.30 노트북의 축소 데이터 + lambda 반복실험
./run_hybrid_background.sh reduced 0 /home/USER/PROJECT

# Center DDPM strict v2 일반화 실험
./run_hybrid_background.sh center 0 /home/USER/PROJECT
```

`/home/USER/PROJECT`는 기존 `saved_models`, `eval_cache`, `experiment_results`, `report_outputs`, `data` 폴더가 위치한 프로젝트 루트입니다.

## 2. 진행 상태 확인

```bash
tail -f /home/USER/PROJECT/logs/reduced_lambda_experiments_*.log
tail -f /home/USER/PROJECT/logs/center_ddpm_generalized_v2_*.log
nvidia-smi
```

## 3. 완료 후 결과 확인

- `2026.07.30_results_viewer.ipynb`
- `Center_DDPM_Generalized_v2_results_viewer.ipynb`

노트북을 프로젝트 루트에서 열거나 첫 설정 셀에서 `EXPERIMENT_ROOT` 환경변수를 지정한 뒤 위에서부터 실행합니다.
완료되면 다음 표시 파일이 생성됩니다.

- `experiment_results/reduced_lambda_experiments.done.json`
- `experiment_results/center_ddpm_generalized_v2.done.json`

결과 확인용 노트북은 이 완료 표시와 CSV 존재 여부를 확인한 뒤, 기존 표·통계·그래프 셀을 그대로 실행합니다.
