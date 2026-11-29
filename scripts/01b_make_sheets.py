#!/usr/bin/env python3
"""1-b단계: 클래스 분류용 '확인 시트' 만들기 (SAM 3는 영역만, 클래스는 Claude가 정함).

사진마다 그림 한 장:
  위   = 판 전체 모습 + 물체 번호 (자세·주변 맥락 확인용)
  아래 = 물체마다 확대한 조각 + 번호 (노란 선 = SAM 3 마스크 경계)

결과: outputs/sheets/<사진이름>.jpg, outputs/sheets/manifest.json

--reuse 를 주면, 바로 앞 사진에서 이미 분류된 물체와 마스크가 거의 같은(IoU ≥ 0.85) 물체는
그 클래스를 그대로 물려받고 시트에서 회색 'R'로 표시합니다. (연속 촬영이라 대부분 그대로라 분류할 양이 크게 줄어듦)

예)  python scripts/01b_make_sheets.py --limit 10
     python scripts/01b_make_sheets.py --reuse
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import crop_box, load_board, board_mask  # noqa: E402
from dofbot_seg.common import ROOT, ensure_dir, json_path_for, list_images, read_labelme  # noqa: E402

LABELS_CSV = ROOT / "outputs" / "claude_labels.csv"
TILE = 320
OVER_W = 960


def poly_mask(points, H, W):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.asarray(points, np.int32)], 1)
    return m.astype(bool)


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    return 0.0 if inter == 0 else inter / np.logical_or(a, b).sum()


def put_num(img, text, org, scale, color=(0, 255, 255)):
    th = max(2, int(scale * 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th)


def load_done_labels():
    done = {}
    if LABELS_CSV.exists():
        with open(LABELS_CSV, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done[(r["image"], int(r["idx"]))] = r["label"]
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="앞 사진과 같은 물체는 클래스 물려받기")
    ap.add_argument("--skip-done", action="store_true", help="claude_labels.csv 에 이미 있는 사진은 건너뜀")
    a = ap.parse_args()

    out = ensure_dir(ROOT / "outputs" / "sheets")
    board = load_board(a.images)
    imgs = [p for p in list_images(a.images) if json_path_for(p).exists()]
    if a.limit:
        imgs = imgs[:a.limit]
    done = load_done_labels()
    if a.skip_done:     # 이미 모든 물체가 분류된 사진은 빼고, 남은 것 중 앞에서 N장
        done_imgs = {k[0] for k in done}
        imgs = [p for p in list_images(a.images) if json_path_for(p).exists() and p.name not in done_imgs]
        if a.limit:
            imgs = imgs[:a.limit]
    manifest, reused_rows = [], []
    prev = []          # [(mask, label)] of previous image
    bx = None
    for p in imgs:
        d = read_labelme(json_path_for(p))
        H, W = d["imageHeight"], d["imageWidth"]
        if bx is None:
            bx = crop_box(board_mask(board, H, W))
        img = cv2.imread(str(p))
        shapes = [s for s in d["shapes"] if s.get("shape_type", "polygon") == "polygon"]
        masks = [poly_mask(s["points"], H, W) for s in shapes]
        items = []
        for k, (s, m) in enumerate(zip(shapes, masks)):
            lab = done.get((p.name, k))
            src = "claude" if lab else None
            if lab is None and a.reuse:
                best = max(((iou(m, pm), pl) for pm, pl in prev), default=(0, None))
                if best[0] >= 0.85 and best[1]:
                    lab, src = best[1], "reuse"
                    reused_rows.append({"image": p.name, "idx": k, "label": lab, "note": f"reuse iou={best[0]:.2f}"})
            items.append({"idx": k, "label": lab, "src": src})
        prev = [(m, it["label"]) for m, it in zip(masks, items)]

        # ---- 위: 판 전체 + 번호
        x0, y0, x1, y1 = bx
        over = img[y0:y1, x0:x1].copy()
        sc = OVER_W / over.shape[1]
        over = cv2.resize(over, (OVER_W, int(over.shape[0] * sc)))
        for s, it in zip(shapes, items):
            pts = ((np.asarray(s["points"]) - [x0, y0]) * sc).astype(np.int32)
            col = (160, 160, 160) if it["src"] == "reuse" else (0, 255, 255)
            cv2.polylines(over, [pts], True, col, 2)
            cx, cy = pts.mean(0).astype(int)
            put_num(over, str(it["idx"]) + ("R" if it["src"] == "reuse" else ""), (cx - 10, cy + 10), 0.9, col)

        # ---- 아래: 물체 확대 조각
        tiles = []
        for s, m, it in zip(shapes, masks, items):
            ys, xs = np.nonzero(m)
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            half = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.5 * 1.6 + 30
            a0, b0 = int(max(0, cx - half)), int(max(0, cy - half))
            a1, b1 = int(min(W, cx + half)), int(min(H, cy + half))
            t = img[b0:b1, a0:a1].copy()
            cnts, _ = cv2.findContours(m[b0:b1, a0:a1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(t, cnts, -1, (0, 255, 255), max(1, int(2 / (TILE / max(t.shape[:2])))))
            t = cv2.resize(t, (TILE, int(TILE * t.shape[0] / t.shape[1])) if t.shape[1] >= t.shape[0]
                           else (int(TILE * t.shape[1] / t.shape[0]), TILE))
            canvas = np.full((TILE, TILE, 3), 40, np.uint8)
            canvas[:t.shape[0], :t.shape[1]] = t
            tag = f"{it['idx']}" + (f"R:{it['label']}" if it["src"] == "reuse" else "")
            put_num(canvas, tag, (6, 32), 0.9, (160, 160, 160) if it["src"] == "reuse" else (0, 255, 255))
            tiles.append(canvas)
        rows = []
        per = OVER_W // TILE
        for r in range(0, len(tiles), per):
            row = tiles[r:r + per] + [np.full((TILE, TILE, 3), 40, np.uint8)] * (per - len(tiles[r:r + per]))
            rows.append(np.hstack(row))
        sheet = np.vstack([over] + rows) if rows else over
        put_num(sheet, p.name, (8, 30), 0.8, (255, 255, 255))
        cv2.imwrite(str(Path(out) / p.name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        manifest.append({"image": p.name, "sheet": f"outputs/sheets/{p.name}", "objects": items})

    (Path(out) / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    if reused_rows:
        new = not LABELS_CSV.exists()
        with open(LABELS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "idx", "label", "note"])
            if new:
                w.writeheader()
            w.writerows(reused_rows)
    todo = sum(1 for m in manifest for o in m["objects"] if o["label"] is None)
    print(f"시트 {len(manifest)}장 -> {out} | 물체 {sum(len(m['objects']) for m in manifest)}개 "
          f"(물려받음 {len(reused_rows)}, 새로 분류할 것 {todo})")


if __name__ == "__main__":
    main()
