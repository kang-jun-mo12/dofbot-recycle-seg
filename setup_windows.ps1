# Windows 설치 (PowerShell에서 저장소 폴더로 이동한 뒤):  powershell -ExecutionPolicy Bypass -File setup_windows.ps1
# Python 3.10 ~ 3.12 와 최신 NVIDIA 드라이버가 필요합니다.
$ErrorActionPreference = "Stop"
if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
# RTX 50 시리즈(5070 Ti 등, Blackwell)는 CUDA 12.8 이상 빌드가 필요합니다
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pip install -U transformers
& $py scripts\00_check_env.py
Write-Host ""
Write-Host "다음: SAM 3를 쓰려면  .\.venv\Scripts\hf.exe auth login   (Hugging Face 읽기 토큰 붙여넣기)"
