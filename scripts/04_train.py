#!/usr/bin/env python3
"""4단계: YOLO11-seg 학습 (ultralytics).

기본값은 RTX 5070 Ti(16 GB) 기준입니다. 물체가 작아서 입력 크기를 크게(1280) 잡았습니다.
메모리가 부족하다는 오류가 나면 --batch 를 줄이세요.

결과: runs/segment/<name>/weights/best.pt  (가장 좋은 모델)

예)  python scripts/04_train.py                          # yolo11s-seg, 150 epoch
     python scripts/04_train.py --model yolo11m-seg.pt  # 더 크고 정확한 모델
     python scripts/04_train.py --model yolo11n-seg.pt --name nano   # 노트북 CPU용 작은 모델
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.common import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "datasets" / "dofbot_seg" / "data.yaml"))
    ap.add_argument("--model", default="yolo11s-seg.pt", help="yolo11n/s/m/l/x-seg.pt (처음 실행 때 자동 다운로드)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=40, help="이만큼 좋아지지 않으면 조기 종료")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="dofbot_seg")
    ap.add_argument("--device", default=None, help="예: 0 (첫 GPU), cpu")
    a = ap.parse_args()

    from ultralytics import YOLO
    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} 가 없습니다. 3단계(03_build_dataset.py)를 먼저 하세요.")
    model = YOLO(a.model)
    model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, patience=a.patience,
                workers=a.workers, project=str(ROOT / "runs" / "segment"), name=a.name, exist_ok=True,
                device=a.device,
                # 판 위 물체: 좌우·상하 뒤집기는 괜찮고(종류·자세 그대로), 색은 조명 변화에 대비해 조금만 흔듦
                fliplr=0.5, flipud=0.5, degrees=10, hsv_h=0.01, hsv_s=0.5, hsv_v=0.4, close_mosaic=15)
    best = ROOT / "runs" / "segment" / a.name / "weights" / "best.pt"
    print(f"\n학습 끝. 모델: {best}")
    m = YOLO(str(best))
    r = m.val(data=a.data, imgsz=a.imgsz, split="val", project=str(ROOT / "runs" / "segment"),
              name=a.name + "_val", exist_ok=True)
    try:
        print(f"val mask mAP50-95 = {r.seg.map:.3f}, mAP50 = {r.seg.map50:.3f}")
    except AttributeError:
        pass
    print("다음: python scripts/05_predict.py --model", best, "--images data/images --vis")


if __name__ == "__main__":
    main()
