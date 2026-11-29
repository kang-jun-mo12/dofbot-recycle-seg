#!/usr/bin/env python3
"""5단계: 학습한 YOLO-seg로 예측.

용도 두 가지
  --vis      : outputs/predict/ 에 결과 그림 저장 (성능 눈으로 확인)
  --prelabel : 새로 찍은 사진에 초벌 라벨(JSON)을 붙임 → 2단계처럼 검수 → 3·4단계로 다시 학습
               (이미 JSON이 있는 사진은 건너뜀. 덮어쓰려면 --overwrite)

예)  python scripts/05_predict.py --model runs/segment/dofbot_seg/weights/best.pt --images data/images --vis
     python scripts/05_predict.py --model runs/segment/dofbot_seg/weights/best.pt --images data/new --prelabel
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import load_board, mask_outside  # noqa: E402
from dofbot_seg.common import (ROOT, draw_shapes, ensure_dir, json_path_for, list_images, load_classes,  # noqa: E402
                               write_labelme)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / "segment" / "dofbot_seg" / "weights" / "best.pt"))
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--imgsz", type=int, default=None, help="안 주면 모델을 학습한 크기 그대로")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--prelabel", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-mask", action="store_true", help="판 밖을 가리지 않음 (03에서 --no-mask로 만든 모델일 때)")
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
    for i, p in enumerate(imgs, 1):
        src = cv2.imread(str(p))
        inp = src if board is None else mask_outside(src, board)   # 학습 때와 똑같이 판 밖을 가림
        r = model.predict(inp, imgsz=a.imgsz, conf=a.conf, retina_masks=True, verbose=False)[0]
        H, W = r.orig_shape
        shapes = []
        if r.masks is not None:
            for poly, c, s in zip(r.masks.xy, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if len(poly) >= 3:
                    shapes.append({"label": r.names[int(c)], "points": np.asarray(poly).tolist(), "score": s,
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
