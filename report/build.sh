#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build
xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build main.tex
cp .build/main.pdf main.pdf
