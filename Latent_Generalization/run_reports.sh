#!/usr/bin/env bash
# 노트북 5종을 실행해 출력을 채운다 (in-place).
#
#   ./run_reports.sh              # 전부
#   ./run_reports.sh report_final.ipynb
#
# build_reports.py 가 노트북의 '소스' 를 만들고, 이 스크립트가 '출력' 을 채운다.
# 노트북을 손으로 고치면 다음 build 때 덮어쓰이므로, 내용 수정은 build_reports.py 에서.
set -u
HERE=/home/ldh3122/SCLAB_2026FW/Latent_Generalization
PY="/home/ldh3122/anaconda3/envs/이도희/bin/python"
cd "$HERE" || exit 1

# ★ 목록을 손으로 적지 않는다 — 2026-09-22 에 report_ceilings.ipynb 를 새로 만들고
#   이 줄을 안 고쳐서 그 노트북만 실행에서 빠졌다. glob 으로 잡고, report_final 은
#   다른 노트북이 만든 값을 참조하므로 **맨 마지막**에 둔다.
NBS=${*:-"$(ls report_*.ipynb | grep -v report_final) report_final.ipynb"}
for nb in $NBS; do
  [ -f "$nb" ] || { echo "[SKIP] $nb 없음"; continue; }
  echo "[RUN ] $nb"
  # ★ MPLBACKEND=Agg 를 주면 커널이 inline 백엔드를 못 써서 그림이 노트북에 안 남는다
  #   (2026-09-17 첫 실행에서 노트북 5종 전부 그림 0장). 커널 기본값(inline)을 쓴다.
  env -u MPLBACKEND LG_ROOT="$HERE" \
    "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=1800 "$nb" \
      > "logs/nbconvert_${nb%.ipynb}.log" 2>&1 \
    && echo "[DONE] $nb" \
    || { echo "[FAIL] $nb — logs/nbconvert_${nb%.ipynb}.log 확인"; tail -15 "logs/nbconvert_${nb%.ipynb}.log"; continue; }
  # ★ html/ 도 같이 갱신한다 — 2026-09-22 까지 이 단계가 스크립트에 없어서 손으로
  #   만들었고, 노트북만 다시 돌린 날에는 html 이 옛 숫자로 남아 있었다.
  "$PY" -m jupyter nbconvert --to html --output-dir html "$nb" \
      >> "logs/nbconvert_${nb%.ipynb}.log" 2>&1 \
    && echo "[HTML] html/${nb%.ipynb}.html" \
    || echo "[FAIL] html/${nb%.ipynb}.html"
done
