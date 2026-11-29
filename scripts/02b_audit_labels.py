#!/usr/bin/env python3
"""2-b단계(선택): 학습한 모델로 라벨 점검 — 사람이 다시 볼 라벨과 모델 약점 목록 만들기.

라벨(LabelMe JSON)마다 모델 예측과 마스크를 비교해 의심스러운 것을 골라 냅니다.
  label_partial : 같은 클래스 예측이 라벨을 감싸고 더 큼 → 라벨이 물체 일부만 감쌌을 가능성 (SAM 부분 마스크)
  pred_split    : 라벨이 예측을 감싸고 더 큼 → 모델이 물체를 쪼개서 일부만 잡음 (라벨은 맞음, 모델 약점)
  mismatch      : 같은 클래스 예측과 겹침이 애매함
  class         : 겹치는 예측의 클래스가 라벨과 다름 → 라벨 클래스가 틀렸거나 모델이 틀림 (사람이 판단)
  missed        : 겹치는 예측이 없음
결과
  outputs/label_audit.csv        사진, 물체 번호, 라벨, 문제, 예측, 신뢰도, IoU  (X-AnyLabeling에서 이 사진들만 열어 고치면 됨)
  outputs/label_audit_skip.txt   label_partial 조각 '사진#물체번호' → 03b_synthesize.py --skip-pieces (합성 재료에서 뺌)
  outputs/label_audit_hard.txt   pred_split·class·missed 조각 → 03b_synthesize.py --boost-pieces (합성에 더 자주 씀)

예)  python scripts/02b_audit_labels.py --model models/dofbot_seg.pt
     python scripts/02b_audit_labels.py --model runs/segment/crop1280/weights/best.pt --crop
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import board_crop_box, load_board, mask_outside  # noqa: E402
from dofbot_seg.common import ROOT, ensure_dir, json_path_for, list_images, read_labelme  # noqa: E402


def overlap(ga, gb, pa, pb):
    """(마스크, 상자) 두 개의 교집합 픽셀 수. 상자가 안 겹치면 0 (전체 사진을 다 보지 않아 빠름)"""
    x0, y0 = max(gb[0], pb[0]), max(gb[1], pb[1])
    x1, y1 = min(gb[2], pb[2]), min(gb[3], pb[3])
    if x0 >= x1 or y0 >= y1:
        return 0
    return int(np.logical_and(ga[y0:y1, x0:x1], pa[y0:y1, x0:x1]).sum())


def bbox(m):
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, 0, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--crop", action="store_true", help="판 자르기(03c)로 학습한 모델일 때")
    ap.add_argument("--imgsz", type=int, default=None, help="안 주면 모델을 학습한 크기")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--partial-iou", type=float, default=0.75, help="같은 클래스 예측과 IoU가 이보다 낮으면 의심")
    ap.add_argument("--only-train", default=None,
                    help="데이터셋 폴더를 주면 그 val/test 사진은 빼고 봄")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)
    imgsz = a.imgsz or int(model.overrides.get("imgsz", 960))
    board = load_board()
    x0, y0, x1, y1 = board_crop_box(board) if a.crop else (0, 0, None, None)
    held = set()
    if a.only_train:
        for f in ("val_images.txt", "test_images.txt"):
            p = Path(a.only_train) / f
            if p.exists():
                held |= set(p.read_text(encoding="utf-8").split())
    imgs = [p for p in list_images(a.images) if json_path_for(p).exists() and p.name not in held]
    rows, skip, hard = [], [], []
    for i, p in enumerate(imgs, 1):
        src = cv2.imread(str(p))
        H, W = src.shape[:2]
        r = model.predict(mask_outside(src, board)[y0:y1, x0:x1], imgsz=imgsz, conf=a.conf, retina_masks=True,
                          verbose=False)[0]
        preds = []                                                   # (클래스, 신뢰도, 마스크, 상자, 넓이)
        if r.masks is not None:
            for mk, c, s in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                full = np.zeros((H, W), bool)
                full[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]] = mk
                preds.append((r.names[int(c)], s, full, bbox(full), int(full.sum())))
        for si, sh in enumerate(read_labelme(json_path_for(p))["shapes"]):
            gm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(gm, [np.asarray(sh["points"], np.int32)], 1)
            gm = gm.astype(bool)
            gb, ga = bbox(gm), int(gm.sum())
            cand = []                                                # (IoU, 클래스, 신뢰도, 라벨 중 겹친 비율, 예측 중 겹친 비율)
            for n, s, m, pb, pa in preds:
                inter = overlap(gm, gb, m, pb)
                if inter:
                    cand.append((inter / max(1, ga + pa - inter), n, s, inter / max(1, ga), inter / max(1, pa)))
            same = [c for c in cand if c[1] == sh["label"]]
            best_same = max(same, default=None)
            if best_same and best_same[0] >= a.partial_iou:
                continue
            best = max(cand, default=None)
            if best_same and best_same[0] >= 0.2:
                iou, pred, conf, g_in, p_in = best_same
                issue = "label_partial" if g_in >= 0.9 and p_in < 0.85 else \
                        "pred_split" if p_in >= 0.9 and g_in < 0.85 else "mismatch"
            elif best and best[0] >= 0.3:
                iou, pred, conf = best[:3]
                issue = "class"
            else:
                issue, pred, conf, iou = "missed", "", 0.0, best[0] if best else 0.0
            rows.append([p.name, si, sh["label"], issue, pred, f"{conf:.2f}", f"{iou:.2f}"])
            (skip if issue == "label_partial" else hard if issue != "mismatch" else []).append(f"{p.name}#{si}")
        if i % 50 == 0:
            print(f"  {i}/{len(imgs)}")
    out = ensure_dir(a.out)
    with open(Path(out) / "label_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "shape_index", "label", "issue", "pred", "conf", "iou"])
        w.writerows(rows)
    for fname, lst in (("label_audit_skip.txt", skip), ("label_audit_hard.txt", hard)):
        (Path(out) / fname).write_text("\n".join(lst) + ("\n" if lst else ""), encoding="utf-8")
    print(f"사진 {len(imgs)}장 점검: 의심 라벨 {len(rows)}개 {dict(Counter(r[3] for r in rows))}")
    print(f"  클래스별: {dict(Counter(r[2] for r in rows))}")
    print(f"-> {Path(out) / 'label_audit.csv'}")
    print(f"   합성 재료에서 뺄 조각 {len(skip)}개 -> label_audit_skip.txt,  더 자주 쓸 조각 {len(hard)}개 -> label_audit_hard.txt")


if __name__ == "__main__":
    main()
