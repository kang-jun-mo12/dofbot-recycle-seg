#!/usr/bin/env python3
"""4단계: YOLO11-seg 학습 (ultralytics).

GPU 메모리에 맞춰 알아서 돌도록 기본값을 잡았습니다.
  --batch auto (기본): GPU 메모리의 70%를 쓰는 batch를 ultralytics가 계산. 숫자를 주면 그대로 씀
  --vram-cap 0.95 (기본): Windows는 VRAM이 모자라면 오류 없이 시스템 RAM을 빌려 써서 학습이 6~25배 느려짐.
                         상한을 걸어 두면 대신 메모리 부족이 나고, ultralytics가 첫 epoch에서 batch를 줄여 다시 시도함
  GTX 16 시리즈는 ultralytics가 AMP(혼합 정밀도)를 끄므로 fp32 → 메모리를 2배쯤 씀 (RTX 20 이상은 AMP 켜짐)

참고 (실측, 학습용 1000장):
  GTX 1650 SUPER 4GB: yolo11s-seg 640 → batch 4 / 960 → batch 2 / 1280 → batch 1 (비추천)
  RTX 5060 Laptop 8GB, RTX 5070 Ti 16GB: 기본값(960, batch auto) 그대로

결과: runs/segment/<name>/weights/best.pt  (가장 좋은 모델)

예)  python scripts/04_train.py                                  # yolo11s-seg, 960, 150 epoch
     python scripts/04_train.py --imgsz 1280 --name s1280        # 더 큰 입력 (자세 구분이 약할 때)
     python scripts/04_train.py --model yolo11m-seg.pt --name m  # 더 크고 정확한 모델
     python scripts/04_train.py --imgsz 640 --batch 4 --name gtx1650   # 4GB GPU
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.common import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "datasets" / "dofbot_seg" / "data.yaml"))
    ap.add_argument("--model", default="yolo11s-seg.pt", help="yolo11n/s/m/l/x-seg.pt (처음 실행 때 자동 다운로드)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", default="auto", help="auto = GPU 메모리 70%%에 맞춤, 또는 숫자 (예: 8)")
    ap.add_argument("--vram-cap", type=float, default=0.95,
                    help="GPU 메모리 중 이 비율까지만 씀 (Windows에서 시스템 RAM으로 넘쳐 느려지는 것 방지). 0이면 끔")
    ap.add_argument("--patience", type=int, default=15, help="이만큼 epoch 동안 val 점수가 좋아지지 않으면 조기 종료")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="dofbot_seg")
    ap.add_argument("--device", default=None, help="예: 0 (첫 GPU), cpu")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} 가 없습니다. 3단계(03_build_dataset.py)를 먼저 하세요.")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB")
        if a.vram_cap > 0:
            torch.cuda.set_per_process_memory_fraction(a.vram_cap)
    else:
        print("경고: GPU(CUDA)가 안 보입니다. CPU 학습은 매우 느립니다.")
    batch = 0.70 if a.batch == "auto" else (float(a.batch) if "." in a.batch else int(a.batch))

    model = YOLO(a.model)
    model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=batch, patience=a.patience,
                workers=a.workers, project=str(ROOT / "runs" / "segment"), name=a.name, exist_ok=True,
                device=a.device,
                # 판 위 물체: 좌우·상하 뒤집기는 괜찮고(종류·자세 그대로), 색은 조명 변화에 대비해 조금만 흔듦
                fliplr=0.5, flipud=0.5, degrees=10, hsv_h=0.01, hsv_s=0.5, hsv_v=0.4, close_mosaic=15)
    best = ROOT / "runs" / "segment" / a.name / "weights" / "best.pt"
    print(f"\n학습 끝. 모델: {best}")
    m = YOLO(str(best))
    import yaml
    splits = ["val"] + (["test"] if "test" in yaml.safe_load(Path(a.data).read_text(encoding="utf-8")) else [])
    data_rel = Path(a.data).resolve()
    data_rel = data_rel.relative_to(ROOT).as_posix() if data_rel.is_relative_to(ROOT) else a.data   # PC 경로가 남지 않게
    summary = {"model": a.model, "imgsz": a.imgsz, "data": data_rel}
    for split in splits:
        r = m.val(data=a.data, imgsz=a.imgsz, split=split, project=str(ROOT / "runs" / "segment"),
                  name=f"{a.name}_{split}", exist_ok=True)
        names = r.names
        per_class = {names[int(c)]: round(float(r.seg.maps[int(c)]), 4) for c in r.seg.ap_class_index}
        summary[split] = {"mask_map50_95": round(float(r.seg.map), 4), "mask_map50": round(float(r.seg.map50), 4),
                          "box_map50_95": round(float(r.box.map), 4), "per_class_mask_map50_95": per_class}
        print(f"\n[{split}] mask mAP50-95 = {r.seg.map:.3f}, mAP50 = {r.seg.map50:.3f}")
        print("클래스별 mask mAP50-95:")
        for n, v in per_class.items():
            print(f"  {n:16s} {v:.3f}")
    import json
    out = ROOT / "runs" / "segment" / a.name / "eval.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"평가 요약 -> {out}  (혼동 행렬: runs/segment/{a.name}_<split>/confusion_matrix.png)")
    print("다음: python scripts/05_predict.py --model", best, "--images data/images --vis")


if __name__ == "__main__":
    main()
