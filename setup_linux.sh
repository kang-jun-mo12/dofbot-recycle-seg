#!/usr/bin/env bash
# Linux 설치:  bash setup_linux.sh      (Python 3.10 ~ 3.12, 최신 NVIDIA 드라이버)
set -e
[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python
$PY -m pip install --upgrade pip
# RTX 50 시리즈(Blackwell)는 CUDA 12.8 이상 빌드가 필요합니다
$PY -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
$PY -m pip install -r requirements.txt
$PY -m pip install -U transformers
$PY scripts/00_check_env.py
echo
echo "다음: SAM 3를 쓰려면  .venv/bin/hf auth login   (Hugging Face 읽기 토큰 붙여넣기)"
