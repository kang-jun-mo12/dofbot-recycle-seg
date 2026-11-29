#!/usr/bin/env python3
"""3-b단계: 합성 데이터 만들기 (잘라 붙이기 + 조명 바꾸기).

카메라·판·색종이 3장은 항상 같은 자리에 고정이라는 전제를 씁니다.
  1) 빈 판 배경: 실제 사진들에서 물체 자리를 빼고 픽셀마다 중앙값 → data/synth/background.png (처음 한 번)
  2) 물체 재료: train 쪽 실제 사진의 라벨 마스크로 물체를 잘라 냄 (val·test 사진 물체는 절대 안 씀,
     check 표시가 붙은 애매한 마스크도 안 씀)
  3) 한 장에 6종을 하나씩, 자세 클래스는 종류 안에서 고르게 뽑아 붙임 → 적은 클래스(거꾸로 컵 등)도 자주 나옴
  4) 조명 바꾸기: 색온도, 밝기·대비·감마, 방향성 명암, 스포트라이트, 그림자, 노이즈, 흐림, JPEG 화질
  5) 판 밖은 회색(114)으로 가림 (실제 학습·예측과 똑같이)

어안 렌즈라서 서 있는 물체는 자리에 따라 기울어 보이는 방향이 다릅니다. 그래서
  - 서 있는/거꾸로 선 물체: 돌리지 않고 원래 자리 근처(--upright-shift 픽셀 안)로만 옮김
  - 누운 물체: 조금만 돌리고(±30°) 조금 멀리까지 옮김
  - 납작한 물체(종이공·비닐·과자봉지): 마음대로 돌리고 색종이 근처 아무 데나
  - 물체끼리, 판 모서리 마커와 겹치지 않고, 물체 전체가 판 위에 있게 놓음

결과: data/synth/images/synth_00000.jpg + 같은 이름 .json (LabelMe 형식, 클래스 확정)
     → python scripts/03_build_dataset.py --synth data/synth/images  (train에만 들어감)

순서: 03_build_dataset.py (실제 사진, val 목록 생성) → 03b_synthesize.py → 03_build_dataset.py --synth ...

예)  python scripts/03b_synthesize.py               # 750장
     python scripts/03b_synthesize.py --n 1500 --seed 1
     python scripts/03b_synthesize.py --preview 12  # outputs/synth_preview/ 에 라벨 그린 확인 그림
"""
import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import FILL, board_mask, load_board, marker_mask  # noqa: E402
from dofbot_seg.common import (ROOT, draw_shapes, ensure_dir, json_path_for, list_images, load_classes,  # noqa: E402
                               mask_to_polygon, read_labelme, write_labelme)

A = None        # main()에서 채우는 명령줄 옵션
MARKERS = None  # 마커 자리 마스크 (uint8)
ONBOARD = None  # 판 영역(경계 여유 포함) — 물체가 판 밖으로 삐져나가지 않게
INNER_PTS = None  # 판 안쪽 좌표들 (--lying-anywhere)
POSE_W = {}     # --pose-weights
BOOST = {}      # --boost-pieces: {"사진#번호": 가중치}
SYNTH = ROOT / "data" / "synth"
VAL_LIST = ROOT / "datasets" / "dofbot_seg" / "val_images.txt"
TEST_LIST = ROOT / "datasets" / "dofbot_seg" / "test_images.txt"   # 있으면 test 사진 물체도 안 씀

KINDS = {   # 종류 → 자세 클래스 (한 장에 종류마다 하나)
    "paper_ball": ["paper_ball"],
    "vinyl_bundle": ["vinyl_bundle"],
    "snack_bag": ["snack_bag_front", "snack_bag_back"],
    "carton": ["carton_standing", "carton_lying"],
    "bottle": ["bottle_standing", "bottle_lying"],
    "cup": ["cup_standing", "cup_lying", "cup_upside_down"],
}
FREE = {"paper_ball", "vinyl_bundle", "snack_bag_front", "snack_bag_back"}
LYING = {"carton_lying", "bottle_lying", "cup_lying"}
UPRIGHT = {"carton_standing", "bottle_standing", "cup_standing", "cup_upside_down"}
PLACE_ORDER = ["snack_bag", "carton", "cup", "bottle", "vinyl_bundle", "paper_ball"]   # 큰 것부터


# ---------------- 배경 ----------------
def make_background(images, step=5, out=SYNTH / "background.png"):
    """물체(라벨 마스크 + 여유) 자리를 뺀 픽셀별 중앙값. 카메라가 고정이라 빈 판이 나옴"""
    fs = images[::step]
    H, W = cv2.imread(str(fs[0])).shape[:2]
    imgs = np.zeros((len(fs), H, W, 3), np.uint8)
    cov = np.zeros((len(fs), H, W), bool)
    k = np.ones((41, 41), np.uint8)
    for i, p in enumerate(fs):
        imgs[i] = cv2.imread(str(p))
        m = np.zeros((H, W), np.uint8)
        for s in read_labelme(json_path_for(p))["shapes"]:
            cv2.fillPoly(m, [np.asarray(s["points"], np.int32)], 1)
        cov[i] = cv2.dilate(m, k).astype(bool)
    bg = np.zeros((H, W, 3), np.uint8)
    for y in range(0, H, 48):
        s = imgs[:, y:y + 48].astype(np.float32)
        s[cov[:, y:y + 48]] = np.nan
        med = np.nanmedian(s, axis=0)
        bg[y:y + 48] = np.where(np.isnan(med), np.median(imgs[:, y:y + 48], axis=0), med).astype(np.uint8)
    ensure_dir(out.parent)
    cv2.imwrite(str(out), bg)
    print(f"빈 판 배경 저장 -> {out} ({len(fs)}장 중앙값)")
    return bg


def paper_regions(bg, bmask):
    """색종이 3장(파랑·빨강·초록) 영역. 판 위에서 가장 큰 덩어리 하나씩"""
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ranges = {"blue": (h >= 100) & (h <= 130), "red": (h <= 8) | (h >= 170), "green": (h >= 45) & (h <= 90)}
    out = {}
    for name, hm in ranges.items():
        m = (hm & (s > 110) & (v > 60) & bmask).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            out[name] = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    return out


# ---------------- 물체 재료 ----------------
def load_pieces(images, val_names, skip=frozenset()):
    pieces = {c: [] for cs in KINDS.values() for c in cs}
    for p in images:
        if p.name in val_names:
            continue
        d = read_labelme(json_path_for(p))
        img = None
        for si, s in enumerate(d["shapes"]):
            if f"{p.name}#{si}" in skip:                              # --skip-pieces: 마스크가 물체 일부뿐인 조각 등
                continue
            # 마스크가 잘못된 것(bad_mask)만 뺌. 자세만 애매했던 check는 사람이 정한 규칙으로 확인했으므로 씀
            desc = s.get("description", "")
            if s["label"] not in pieces or ("bad_mask" in desc and "merged" not in desc):   # 합친 조각은 정상
                continue
            if img is None:
                img = cv2.imread(str(p))
            H, W = img.shape[:2]
            pts = np.asarray(s["points"], np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            pad = 12
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [pts], 255)
            pieces[s["label"]].append({"img": img[y0:y1, x0:x1].copy(), "mask": m[y0:y1, x0:x1].copy(),
                                       "center": (x + w / 2, y + h / 2), "src": p.name, "key": f"{p.name}#{si}"})
    return pieces


def transform(piece, label, rng):
    """돌리기·뒤집기·크기. 반환: (BGR, mask) — 자세가 바뀌지 않는 범위만"""
    im, m = piece["img"], piece["mask"]
    if label in FREE:
        ang, flip = rng.uniform(0, 360), label in ("paper_ball", "vinyl_bundle") and rng.random() < 0.5
    elif label in LYING:
        ang, flip = rng.uniform(-30, 30), False
    else:
        ang, flip = 0.0, False
    if flip:
        im, m = im[:, ::-1].copy(), m[:, ::-1].copy()
    sc = rng.uniform(0.93, 1.07) if label not in UPRIGHT else rng.uniform(0.96, 1.04)
    h, w = m.shape
    R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    cos, sin = abs(R[0, 0]), abs(R[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    R[0, 2] += nw / 2 - w / 2
    R[1, 2] += nh / 2 - h / 2
    im = cv2.warpAffine(im, R, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = cv2.warpAffine(m, R, (nw, nh), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return im[y0:y1, x0:x1], m[y0:y1, x0:x1]


# ---------------- 조명 ----------------
def relight(img, rng, nrng, H, W):
    f = img.astype(np.float32)
    t = rng.uniform(-0.15, 0.15)                                   # 색온도 (파랑 ↔ 노랑)
    f[..., 0] *= 1 + t
    f[..., 2] *= 1 - t
    f[..., 1] *= 1 + rng.uniform(-0.05, 0.05)
    f = f * rng.uniform(0.7, 1.2) + rng.uniform(-25, 25)          # 대비·밝기
    ang = rng.uniform(0, 2 * math.pi)                              # 방향성 명암 (창문·조명 한쪽)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = ((xx - W / 2) * math.cos(ang) + (yy - H / 2) * math.sin(ang)) / (0.5 * math.hypot(W, H))
    g0, g1 = rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.25)
    gain = g0 + (g1 - g0) * (r + 1) / 2
    if rng.random() < 0.4:                                         # 스포트라이트 / 어두운 그늘
        cx, cy, rad = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H, rng.uniform(350, 1100)
        gain *= 1 + rng.uniform(-0.3, 0.3) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2))
    f *= gain[..., None]
    f = np.clip(f, 0, 255)
    gam = rng.uniform(0.75, 1.35)                                  # 감마
    f = 255 * (f / 255) ** gam
    if rng.random() < 0.5:
        f += nrng.normal(0, rng.uniform(1, 6), f.shape).astype(np.float32)             # 센서 노이즈
    out = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), 0)                     # 살짝 초점 흐림
    return out


def pick_label(kind, rng):
    """종류 안에서 자세를 고름. --pose-weights 가 없으면 고르게 → 클래스 균형"""
    cs = KINDS[kind]
    if not POSE_W:
        return rng.choice(cs)                                      # 예전과 같은 난수 순서 (같은 seed → 같은 결과)
    return rng.choices(cs, weights=[POSE_W.get(c, 1.0) for c in cs])[0]


def rel(v):
    """meta.json 에 PC 경로가 남지 않게 저장소 안 경로는 상대 경로로"""
    try:
        return Path(v).resolve().relative_to(ROOT).as_posix() if isinstance(v, str) and Path(v).exists() else v
    except ValueError:
        return v


def pick_piece(lst, rng):
    """--boost-pieces 에 있는 조각(모델이 틀린 물체)은 더 자주 뽑음"""
    if not BOOST:
        return rng.choice(lst)                                     # 예전과 같은 난수 순서
    return rng.choices(lst, weights=[BOOST.get(pc["key"], 1.0) for pc in lst])[0]


def synth_one(bg, bmask, inner, near, pieces, rng, nrng):
    H, W = bg.shape[:2]
    canvas = bg.astype(np.float32)
    occ = MARKERS.copy()                                           # 판 모서리 마커 위에는 안 놓음
    objocc = np.zeros((H, W), np.uint8)                            # 이미 놓은 물체 자리
    touch = A.touch > 0 and rng.random() < A.touch                 # 이 사진은 물체끼리 맞닿게 놓음
    kgap = np.ones((2 * A.touch_gap + 1, 2 * A.touch_gap + 1), np.uint8)
    k1 = np.ones((3, 3), np.uint8)
    placed = []                                                    # (cx, cy, 반지름)
    shapes, used = [], []
    sdx, sdy = rng.uniform(-14, 14), rng.uniform(4, 16)            # 그림자 방향 (한 장 안에서 같게)
    sdark = rng.uniform(0.2, 0.45)
    k6 = np.ones((13, 13), np.uint8)
    def paste(pc, label, im, m, x0, y0, X0, Y0, X1, Y1, loc):
        h, w = m.shape
        # 그림자 (판 위에 부드럽게, 한 장 안에서 같은 방향)
        M = np.float32([[1, 0, sdx], [0, 1, sdy]])
        sh = cv2.warpAffine(loc.astype(np.float32), M, (X1 - X0, Y1 - Y0))
        sh = cv2.GaussianBlur(sh, (0, 0), 9) * (1 - loc)
        canvas[Y0:Y1, X0:X1] *= (1 - sdark * sh)[..., None]
        # 물체 (가장자리만 살짝 섞음)
        a = cv2.GaussianBlur((m > 0).astype(np.float32), (5, 5), 0)
        a = np.maximum(a, cv2.erode((m > 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32))
        roi = canvas[y0:y0 + h, x0:x0 + w]
        canvas[y0:y0 + h, x0:x0 + w] = roi * (1 - a[..., None]) + im.astype(np.float32) * a[..., None]
        occ[Y0:Y1, X0:X1] |= loc
        objocc[Y0:Y1, X0:X1] |= loc
        placed.append((x0 + w / 2, y0 + h / 2, max(w, h) / 2))
        full = np.zeros((H, W), np.uint8)
        full[y0:y0 + h, x0:x0 + w] = (m > 0)
        poly = mask_to_polygon(full)
        if poly:
            shapes.append({"label": label, "points": poly, "source": f"synth:{pc['src']}"})
            used.append(pc["src"])

    for kind in PLACE_ORDER:
        label = pick_label(kind, rng)
        fallback = None                                            # 맞닿는 자리를 못 찾으면 대신 놓을 자리
        done = False
        for _ in range(150 if touch and placed else 60):
            pc = pick_piece(pieces[label], rng)
            im, m = transform(pc, label, rng)
            h, w = m.shape
            if touch and placed and label not in UPRIGHT:         # 이미 놓은 물체 바로 옆 (맞닿게)
                ox, oy, orad = rng.choice(placed)
                d = (orad + max(w, h) / 2) * rng.uniform(0.55, 1.0)
                a_ = rng.uniform(0, 2 * math.pi)
                cx, cy = ox + d * math.cos(a_), oy + d * math.sin(a_)
            elif label in LYING and A.lying_anywhere > 0 and rng.random() < A.lying_anywhere:
                ys, xs = INNER_PTS                                 # 판 아무 데나 (가장자리 포함)
                j = rng.randrange(len(xs))
                cx, cy = xs[j], ys[j]
            elif label in UPRIGHT:
                r_ = rng.uniform(0, A.upright_shift)
                a_ = rng.uniform(0, 2 * math.pi)
                cx, cy = pc["center"][0] + r_ * math.cos(a_), pc["center"][1] + r_ * math.sin(a_)
            elif label in LYING:
                r_ = rng.uniform(0, A.lying_shift)
                a_ = rng.uniform(0, 2 * math.pi)
                cx, cy = pc["center"][0] + r_ * math.cos(a_), pc["center"][1] + r_ * math.sin(a_)
            else:
                ys, xs = near
                j = rng.randrange(len(xs))
                cx, cy = xs[j], ys[j]
            x0, y0 = int(cx - w / 2), int(cy - h / 2)
            if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
                continue
            if not inner[int(cy), int(cx)]:
                continue
            pad = 50                                               # 물체 주변만 계산 (빠르게)
            X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x0 + w + pad), min(H, y0 + h + pad)
            loc = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
            loc[y0 - Y0:y0 - Y0 + h, x0 - X0:x0 - X0 + w] = (m > 0)
            if not touch:
                if np.logical_and(cv2.dilate(loc, k6), occ[Y0:Y1, X0:X1]).any():   # 다른 물체와 겹치지 않게
                    continue
                if np.logical_and(loc, ~ONBOARD[Y0:Y1, X0:X1]).any():   # 물체 전체가 판 위에 있어야 함
                    continue
                paste(pc, label, im, m, x0, y0, X0, Y0, X1, Y1, loc)
                done = True
                break
            # 맞닿기 모드: 마커와는 띄우고, 물체끼리는 겹치지 않되 touch_gap 안으로 붙임
            if np.logical_and(loc, ~ONBOARD[Y0:Y1, X0:X1]).any():
                continue
            if np.logical_and(cv2.dilate(loc, k6), MARKERS[Y0:Y1, X0:X1]).any():
                continue
            if np.logical_and(cv2.dilate(loc, k1), objocc[Y0:Y1, X0:X1]).any():
                continue
            cand = (pc, label, im, m, x0, y0, X0, Y0, X1, Y1, loc)
            if not placed or np.logical_and(cv2.dilate(loc, kgap), objocc[Y0:Y1, X0:X1]).any():
                paste(*cand)
                done = True
                break
            if fallback is None:
                fallback = cand
        if not done and fallback is not None:
            paste(*fallback)
    out = relight(np.clip(canvas, 0, 255).astype(np.uint8), rng, nrng, H, W)
    out[~bmask] = FILL
    return out, shapes, used


def main():
    global A, MARKERS, ONBOARD, INNER_PTS, POSE_W, BOOST
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--out", default=str(SYNTH / "images"))
    ap.add_argument("--n", type=int, default=750, help="만들 장수 (실제 train의 약 3배)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--upright-shift", type=float, default=150, help="서 있는 물체를 원래 자리에서 옮기는 최대 거리(px)")
    ap.add_argument("--lying-shift", type=float, default=350, help="누운 물체를 옮기는 최대 거리(px)")
    ap.add_argument("--near", type=int, default=260, help="납작한 물체: 색종이에서 이 거리(px) 안에 놓음")
    ap.add_argument("--refresh-bg", action="store_true", help="빈 판 배경을 다시 만듦")
    ap.add_argument("--preview", type=int, default=8, help="outputs/synth_preview/ 에 라벨 그린 그림 N장")
    ap.add_argument("--prefix", default="synth", help="파일 이름 앞부분 (합성 폴더를 여러 개 같이 쓸 때 겹치지 않게)")
    # 약점 보강용 (기본값이면 예전과 똑같이 만듦)
    ap.add_argument("--touch", type=float, default=0.0,
                    help="물체끼리 맞닿게 놓는 사진 비율 (0~1). 맞닿은 물체를 한 덩어리로 묶는 실수 보강")
    ap.add_argument("--touch-gap", type=int, default=10, help="맞닿음으로 치는 물체 사이 최대 간격(px)")
    ap.add_argument("--pose-weights", default="",
                    help="자세 뽑는 가중치, 예: cup_upside_down=3,cup_lying=2 (안 적은 클래스는 1)")
    ap.add_argument("--lying-anywhere", type=float, default=0.0,
                    help="누운 물체를 원래 자리 근처 대신 판 아무 데나(가장자리 포함) 놓는 비율 (0~1)")
    ap.add_argument("--skip-pieces", default=None,
                    help="재료에서 뺄 조각 목록 파일 (한 줄에 '사진이름#물체번호', 예: 20261127_220842.jpg#3)")
    ap.add_argument("--boost-pieces", default=None,
                    help="더 자주 쓸 조각 목록 파일 (한 줄에 '사진이름#물체번호' [가중치]). 02b의 label_audit_hard.txt 등")
    ap.add_argument("--boost", type=float, default=4.0, help="--boost-pieces 조각의 기본 가중치 (다른 조각은 1)")
    A = ap.parse_args()
    POSE_W = {k: float(v) for k, v in (kv.split("=") for kv in A.pose_weights.split(",") if kv)}

    if not VAL_LIST.exists():
        raise SystemExit("val 목록이 없습니다. 먼저 python scripts/03_build_dataset.py 를 실행하세요.")
    val_names = set(VAL_LIST.read_text(encoding="utf-8").split())
    if TEST_LIST.exists():
        val_names |= set(TEST_LIST.read_text(encoding="utf-8").split())
    images = [p for p in list_images(A.images) if json_path_for(p).exists()]
    bg_path = SYNTH / "background.png"
    bg = cv2.imread(str(bg_path)) if bg_path.exists() and not A.refresh_bg else make_background(images)
    H, W = bg.shape[:2]
    board = load_board(A.images)
    bmask = board_mask(board, H, W, margin=120)
    inner = cv2.erode(board_mask(board, H, W, margin=0).astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
    MARKERS = marker_mask(board, H, W, pad=10).astype(np.uint8)
    ONBOARD = board_mask(board, H, W, margin=40)
    papers = paper_regions(bg, bmask)
    print("색종이:", {k: int(v.sum()) for k, v in papers.items()})
    near_m = np.zeros((H, W), np.uint8)
    for m in papers.values():
        near_m |= m.astype(np.uint8)
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * A.near + 1, 2 * A.near + 1))
    near_m = cv2.dilate(near_m, kk).astype(bool) & inner
    near = np.nonzero(near_m)
    INNER_PTS = np.nonzero(inner)

    skip = frozenset()
    if A.skip_pieces:
        skip = frozenset(l.split()[0] for l in Path(A.skip_pieces).read_text(encoding="utf-8").splitlines() if l.strip())
        print(f"재료에서 뺄 조각 {len(skip)}개 ({A.skip_pieces})")
    pieces = load_pieces(images, val_names, skip)
    if A.boost_pieces:
        for l in Path(A.boost_pieces).read_text(encoding="utf-8").splitlines():
            v = l.split("//")[0].split()
            if v:
                BOOST[v[0]] = float(v[1]) if len(v) > 1 else A.boost
        hit = sum(1 for v in pieces.values() for pc in v if pc["key"] in BOOST)
        print(f"더 자주 쓸 조각 {hit}/{len(BOOST)}개 ({A.boost_pieces}, val/test·제외 조각은 재료에 없어서 빠짐)")
    print("재료(train 실제 사진에서):", {k: len(v) for k, v in pieces.items()})
    if any(len(v) == 0 for v in pieces.values()):
        raise SystemExit("재료가 없는 클래스가 있습니다.")

    out = Path(A.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    prev = ensure_dir(ROOT / "outputs" / "synth_preview") if A.preview else None
    names = [c["name"] for c in load_classes()]
    rng = random.Random(A.seed)
    nrng = np.random.default_rng(A.seed)
    cnt = {n: 0 for n in names}
    n_short = 0
    for i in range(A.n):
        img, shapes, used = synth_one(bg, bmask, inner, near, pieces, rng, nrng)
        p = out / f"{A.prefix}_{i:05d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(75, 97)])
        write_labelme(p, shapes, H, W, extra={"synthetic": True, "sources": used, "reviewed": True})
        for s in shapes:
            cnt[s["label"]] += 1
        if len(shapes) < 6:
            n_short += 1
        if prev and i < A.preview:
            vis = draw_shapes(img, shapes, names)
            cv2.imwrite(str(Path(prev) / p.name), cv2.resize(vis, (W // 2, H // 2)))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{A.n}")
    (out.parent / "meta.json").write_text(json.dumps({"n": A.n, "seed": A.seed, "val_excluded": sorted(val_names),
                                                      "options": {k: rel(v) for k, v in vars(A).items()}},
                                                     indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"합성 {A.n}장 -> {out}" + (f"  (자리가 없어 6종을 다 못 놓은 사진 {n_short}장)" if n_short else ""))
    for n in names:
        print(f"  {n:16s} {cnt[n]}")


if __name__ == "__main__":
    main()
