#!/bin/bash
# 노트북 → PDF.  사용: scripts/nb2pdf.sh <노트북> <출력.pdf> [--with-code]
# xelatex·Chrome 이 없는 환경이라 nbconvert(HTML) + weasyprint 로 간다.
set -e
NB=$1; OUT=$2; WITH_CODE=$3
PY=/home/ldh3122/anaconda3/envs/이도희/bin/python
TMP=$(mktemp -d)
NOINPUT="--no-input"; [ "$WITH_CODE" = "--with-code" ] && NOINPUT=""
$PY -m jupyter nbconvert --to html $NOINPUT --template basic \
    --output "$TMP/body.html" "$NB" 2>&1 | grep -E "Writing" || true
WITH_CODE=$WITH_CODE $PY - "$TMP" "$OUT" <<'PYEOF'
import io, os, re, sys
TMP, OUT = sys.argv[1], sys.argv[2]
code = os.environ.get("WITH_CODE") == "--with-code"
body = io.open(f"{TMP}/body.html", encoding="utf-8").read()
body = re.sub(r'<a class="anchor-link"[^>]*>.*?</a>', '', body, flags=re.S).replace("¶", "")
CSS = """
@page { size: A4 landscape; margin: 14mm 13mm 16mm 13mm;
        @bottom-center { content: counter(page); font-size: 8pt; color: #8a8882; } }
@page :first { @bottom-center { content: ""; } }
* { box-sizing: border-box; }
body { font-family: "Noto Sans CJK KR","Noto Sans CJK JP",sans-serif;
       font-size: 9.6pt; line-height: 1.52; color: #0b0b0b; margin: 0; }
h1 { font-size: 20pt; margin: 18pt 0 8pt; padding-bottom: 5pt;
     border-bottom: 2px solid #2a78d6; break-before: page; }
h1:first-of-type { break-before: avoid; }
h2 { font-size: 14pt; margin: 15pt 0 6pt; color: #16365c; }
h3 { font-size: 11.4pt; margin: 11pt 0 4pt; color: #52514e; }
h4 { font-size: 10pt; margin: 9pt 0 3pt; }
p, li { orphans: 3; widows: 3; }
blockquote { border-left: 3px solid #eb6834; background: #fdf4ef;
             margin: 8pt 0; padding: 6pt 10pt; }
table { border-collapse: collapse; margin: 8pt 0; font-size: 8.6pt; break-inside: avoid; }
th { background: #eef3fa; border-bottom: 1.4px solid #2a78d6;
     padding: 3.4pt 7pt; text-align: left; font-weight: 600; }
td { border-bottom: 0.6px solid #e6e5df; padding: 3pt 7pt; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.4pt;
       background: #f3f2ee; padding: 0.5pt 2.5pt; border-radius: 2px; }
pre { background: #f7f6f2; border-left: 2.5px solid #cfcec7; padding: 6pt 9pt;
      font-size: 8.2pt; line-height: 1.38; white-space: pre-wrap;
      overflow-wrap: break-word; break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; height: auto; display: block; margin: 7pt auto; }
figure { margin: 8pt 0; break-inside: avoid; }
figcaption { font-size: 8pt; color: #52514e; text-align: center; }
.jp-RenderedImage, .output_png { break-inside: avoid; text-align: center; }
hr { border: none; border-top: 1px solid #e6e5df; margin: 12pt 0; }
.jp-OutputArea-output { break-inside: avoid; }
.jp-RenderedText { font-size: 8pt; }
.dataframe { font-size: 8pt; }
"""
CODE_CSS = """
/* 입력 셀 — 출력과 구분되게 */
.jp-InputArea, .jp-Cell-inputWrapper { break-inside: avoid; margin: 7pt 0 3pt; }
.jp-InputArea-editor, .highlight, .input_area {
    background: #f4f7fb !important; border-left: 3px solid #2a78d6;
    border-radius: 0 3px 3px 0; padding: 5pt 8pt; }
.jp-InputArea-editor pre, .highlight pre {
    background: none !important; border: none; padding: 0; margin: 0;
    font-size: 7.6pt; line-height: 1.34; }
.jp-InputPrompt, .jp-OutputPrompt, .prompt { display: none; }
.jp-OutputArea { margin-left: 0; }
"""
html = ('<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
        '<title>잠재공간 생성모델 전체 결과 보고서</title>'
        f'<style>{CSS}{CODE_CSS if code else ""}</style></head><body>{body}</body></html>')
io.open(f"{TMP}/print.html","w",encoding="utf-8").write(html)
from weasyprint import HTML
HTML(f"{TMP}/print.html").write_pdf(OUT)
from pypdf import PdfReader
print(f"{OUT}  {len(PdfReader(OUT).pages)}쪽  {os.path.getsize(OUT)/1e6:.2f}MB"
      f"  (코드 {'포함' if code else '숨김'})")
PYEOF
rm -rf "$TMP"
