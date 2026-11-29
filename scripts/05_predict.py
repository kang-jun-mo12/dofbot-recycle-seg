#!/usr/bin/env python3
"""5단계: 학습한 YOLO-seg로 예측.

용도 두 가지
  --vis      : outputs/predict/ 에 결과 그림 저장 (성능 눈으로 확인)
  --prelabel : 새로 찍은 사진에 초벌 라벨(JSON)을 붙임 → 2단계처럼 검수 → 3·4단계로 다시 학습
               (이미 JSON이 있는 사진은 건너뜀. 덮어쓰려면 --overwrite)

예)  python scripts/05_predict.py --images data/images --vis           # 저장소에 든 최종 모델 (models/dofbot_seg.pt)
     python scripts/05_predict.py --images data/new --prelabel
     python scripts/05_predict.py --model runs/segment/dofbot_seg/weights/best.pt --vis   # 직접 학습한 모델
     python scripts/05_predict.py --model runs/segment/crop1280/weights/best.pt --crop --vis   # 판 자르기로 학습한 모델

판 자르기(03c_crop_board.py)로 학습한 모델은 --crop 을 줘야 합니다: 판 밖 가리기 → 판 영역으로 자르기 → 예측 →
결과 좌표에 자른 위치를 더해 원본 좌표로 되돌립니다. 저장되는 JSON·그림은 늘 원본 사진 좌표입니다.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import board_crop_box, load_board, mask_outside  # noqa: E402
from dofbot_seg.common import (ROOT, draw_shapes, ensure_dir, json_path_for, list_images, load_classes,  # noqa: E402
                               write_labelme)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "dofbot_seg.pt"), help="기본: 저장소에 든 최종 모델")
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--imgsz", type=int, default=None, help="안 주면 모델을 학습한 크기 그대로")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--prelabel", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-mask", action="store_true", help="판 밖을 가리지 않음 (03에서 --no-mask로 만든 모델일 때)")
    ap.add_argument("--crop", action="store_true", help="판 영역만 잘라 넣음 (03c_crop_board.py 데이터로 학습한 모델일 때)")
    a = ap.parse_args()
    if not (a.vis or a.prelabel):
        a.vis = True

    from ultralytics import YOLO
    model = YOLO(a.model)
    if a.imgsz is None:
        a.imgsz = int(model.overrides.get("imgsz", 960))   # 학습 때와 같은 크기로 예측해야 정확함
    print(f"입력 크기 {a.imgsz}")
    names = [c["name"] for c in load_classes()]
    out_dir = ensure_dir(ROOT / "outputs" / "predict") if a.vis else None
    imgs = list_images(a.images)
    board = None if a.no_mask else load_board()
    if a.crop and board is None:
        raise SystemExit("--crop 은 --no-mask 와 같이 쓸 수 없습니다.")
    x0, y0, x1, y1 = board_crop_box(board) if a.crop else (0, 0, None, None)
    for i, p in enumerate(imgs, 1):
        src = cv2.imread(str(p))
        inp = src if board is None else mask_outside(src, board)   # 학습 때와 똑같이 판 밖을 가림
        r = model.predict(inp[y0:y1, x0:x1], imgsz=a.imgsz, conf=a.conf, retina_masks=True, verbose=False)[0]
        H, W = src.shape[:2]
        shapes = []
        if r.masks is not None:
            for poly, c, s in zip(r.masks.xy, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if len(poly) >= 3:
                    shapes.append({"label": r.names[int(c)], "points": (np.asarray(poly) + [x0, y0]).tolist(), "score": s,
                                   "source": "auto:yolo"})
        if a.prelabel and (a.overwrite or not json_path_for(p).exists()):
            write_labelme(p, shapes, H, W, extra={"auto_backend": "yolo", "model": str(a.model), "reviewed": False})
        if out_dir:
            vis = draw_shapes(src, shapes, names)
            cv2.imwrite(str(Path(out_dir) / p.name), cv2.resize(vis, (W // 2, H // 2)))
        print(f"[{i}/{len(imgs)}] {p.name}: {len(shapes)} objects")
    if out_dir:
        print(f"그림 -> {out_dir}")


if __name__ == "__main__":
    main()
