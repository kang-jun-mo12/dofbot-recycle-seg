#!/usr/bin/env python3
"""0단계: 설치 확인. GPU, PyTorch(CUDA), transformers(SAM 3 / SAM 2), ultralytics, Hugging Face 로그인."""
import importlib


def ver(mod):
    try:
        return importlib.import_module(mod).__version__
    except Exception as e:  # noqa: BLE001
        return f"없음 ({e.__class__.__name__})"


def main():
    import torch
    print("PyTorch      :", torch.__version__, "| CUDA build:", torch.version.cuda)
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print("GPU          :", torch.cuda.get_device_name(0), f"(sm_{cap[0]}{cap[1]})",
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
        x = torch.randn(256, 256, device="cuda")
        print("GPU 연산 시험 :", "OK" if float((x @ x).sum()) == float((x @ x).sum()) else "?")
    else:
        print("GPU          : 안 보임!  → RTX 50 시리즈는 CUDA 12.8 이상 빌드 PyTorch가 필요합니다 (setup 스크립트 참고)")
    print("transformers :", ver("transformers"))
    for name in ("Sam3Model", "Sam2Model", "AutoModelForZeroShotObjectDetection"):
        try:
            getattr(importlib.import_module("transformers"), name)
            print(f"  {name:36s} OK")
        except AttributeError:
            print(f"  {name:36s} 없음 → pip install -U transformers")
    print("ultralytics  :", ver("ultralytics"))
    print("opencv       :", ver("cv2"))
    try:
        from huggingface_hub import whoami
        print("Hugging Face :", "로그인됨 -", whoami().get("name"))
    except Exception:  # noqa: BLE001
        print("Hugging Face : 로그인 안 됨 → SAM 3를 쓰려면 `hf auth login` (README 0단계)")
    try:
        from huggingface_hub import model_info
        model_info("facebook/sam3")
        print("SAM 3 접근   : 가능")
    except Exception as e:  # noqa: BLE001
        print("SAM 3 접근   : 불가 (", e.__class__.__name__, ") → 승인받은 계정으로 `hf auth login` 했는지 확인 "
              "(급하면 --backend dino_sam2)")


if __name__ == "__main__":
    main()
