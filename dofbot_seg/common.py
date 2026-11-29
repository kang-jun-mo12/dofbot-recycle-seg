"""공용 함수: 클래스 설정, LabelMe JSON 읽기/쓰기, 마스크 → 다각형, 마스크 NMS, 시각화."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_classes(path=ROOT / "configs" / "classes.yaml"):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["classes"]


def class_names(classes=None):
    return [c["name"] for c in (classes or load_classes())]


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


# ---------------- LabelMe / X-AnyLabeling JSON ----------------
def json_path_for(img_path):
    return Path(img_path).with_suffix(".json")


def write_labelme(img_path, shapes, height, width, extra=None):
    """shapes: [{"label": str, "points": [[x, y], ...], "score": float|None, "source": str}]"""
    data = {
        "version": "5.4.1",
        "flags": {},
        "shapes": [{
            "label": s["label"],
            "points": [[round(float(x), 1), round(float(y), 1)] for x, y in s["points"]],
            "group_id": None,
            "description": s.get("source", "") + (f" score={s['score']:.2f}" if s.get("score") is not None else ""),
            "shape_type": "polygon",
            "flags": {},
        } for s in shapes],
        "imagePath": Path(img_path).name,
        "imageData": None,
        "imageHeight": int(height),
        "imageWidth": int(width),
    }
    if extra:
        data["dofbot"] = extra
    with open(json_path_for(img_path), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def read_labelme(json_path):
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


# ---------------- masks ----------------
def mask_to_polygon(mask, epsilon_frac=0.0015, min_points=3):
    """가장 큰 외곽선 하나를 다각형으로. epsilon = 둘레 × epsilon_frac (작을수록 정밀)"""
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    eps = max(0.8, epsilon_frac * cv2.arcLength(c, True))
    poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    return poly.tolist() if len(poly) >= min_points else None


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    return inter / np.logical_or(a, b).sum()


def mask_nms(dets, iou_thr=0.5, contain_thr=0.85):
    """dets: [{"mask": bool HxW, "score": float, ...}] → 겹치는 것 중 점수 높은 것만 남김.
    같은 물체를 여러 문장(클래스)이 잡았을 때 하나로 정리합니다."""
    dets = sorted(dets, key=lambda d: -d["score"])
    keep = []
    for d in dets:
        dup = False
        for k in keep:
            inter = np.logical_and(d["mask"], k["mask"]).sum()
            if inter == 0:
                continue
            iou = inter / np.logical_or(d["mask"], k["mask"]).sum()
            contain = inter / max(1, min(d["mask"].sum(), k["mask"].sum()))
            if iou > iou_thr or contain > contain_thr:
                dup = True
                break
        if not dup:
            keep.append(d)
    return keep


# ---------------- 시각화 ----------------
PALETTE = [(80, 80, 255), (255, 160, 0), (0, 200, 255), (60, 60, 200), (255, 255, 255),
           (0, 230, 120), (120, 255, 200), (255, 80, 200), (200, 200, 80), (160, 160, 160)]


def draw_shapes(img, shapes, names):
    over = img.copy()
    for s in shapes:
        pts = np.asarray(s["points"], np.int32)
        col = PALETTE[names.index(s["label"]) % len(PALETTE)] if s["label"] in names else (128, 128, 128)
        cv2.fillPoly(over, [pts], col)
    out = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    th = max(2, img.shape[1] // 800)
    for s in shapes:
        pts = np.asarray(s["points"], np.int32)
        col = PALETTE[names.index(s["label"]) % len(PALETTE)] if s["label"] in names else (128, 128, 128)
        cv2.polylines(out, [pts], True, col, th)
        x, y = pts.min(0)
        cv2.putText(out, s["label"], (int(x), max(15, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, (0, 0, 0), 3 * th)
        cv2.putText(out, s["label"], (int(x), max(15, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, col, th)
    return out


def device_auto():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
