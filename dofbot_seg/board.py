"""판(검은 작업판) 영역: 네 모서리 ArUco 마커(4X4, 12·13·19·21번)로 구합니다.

카메라가 고정돼 있으므로, 마커 4개가 모두 보이는 사진들의 마커 모서리 위치 중앙값으로
판 다각형을 한 번 구해 configs/board.json 에 저장해 두고 모든 사진에 같이 씁니다.
(손·물체에 마커가 가려진 사진도 그대로 처리할 수 있음)
"""
import json

import cv2
import numpy as np

from .common import ROOT, list_images

BOARD_JSON = ROOT / "configs" / "board.json"
MARKER_IDS = (12, 13, 19, 21)


def estimate_board(image_dir, marker_ids=MARKER_IDS, max_images=300):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    pts, size = [], None
    for p in list_images(image_dir)[:max_images]:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        size = g.shape[::-1]
        corners, ids, _ = det.detectMarkers(g)
        if ids is None:
            continue
        m = {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
        if all(i in m for i in marker_ids):
            pts.append(np.concatenate([m[i] for i in marker_ids]))
    if not pts:
        raise SystemExit(f"마커 {marker_ids} 4개가 모두 보이는 사진이 없습니다.")
    med = np.median(np.array(pts), axis=0).astype(np.float32)
    hull = cv2.convexHull(med).reshape(-1, 2)
    markers = {str(i): med[k * 4:(k + 1) * 4].round(1).tolist() for k, i in enumerate(marker_ids)}
    return {"polygon": hull.round(1).tolist(), "image_size": list(size), "n_images": len(pts),
            "marker_ids": list(marker_ids), "markers": markers}


def marker_mask(board, height, width, pad=25):
    """판 모서리 ArUco 마커 자리 (흰 테두리 포함). 이 자리에 잡힌 것은 물체가 아님"""
    m = np.zeros((height, width), np.uint8)
    for quad in board.get("markers", {}).values():
        q = np.asarray(quad, np.float32)
        c = q.mean(0)
        q = c + (q - c) * 1.45          # 마커 둘레 흰 여백까지
        cv2.fillPoly(m, [q.astype(np.int32)], 1)
    if pad:
        m = cv2.dilate(m, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    return m.astype(bool)


def load_board(image_dir=None, refresh=False):
    if BOARD_JSON.exists() and not refresh:
        b = json.loads(BOARD_JSON.read_text(encoding="utf-8"))
        if "markers" in b:
            return b
    b = estimate_board(image_dir or ROOT / "data" / "images")
    BOARD_JSON.write_text(json.dumps(b, indent=1), encoding="utf-8")
    print(f"판 영역 저장 -> {BOARD_JSON} (마커 4개 다 보인 사진 {b['n_images']}장 기준)")
    return b


def board_mask(board, height, width, margin=120):
    """판 다각형을 margin 픽셀만큼 넓힌 마스크 (어안 렌즈로 휜 판 가장자리 + 걸친 물체 포함)"""
    m = np.zeros((height, width), np.uint8)
    cv2.fillPoly(m, [np.asarray(board["polygon"], np.int32)], 1)
    if margin > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        m = cv2.dilate(m, k)
    return m.astype(bool)


FILL = 114   # 판 밖을 칠할 회색 (ultralytics가 여백에 쓰는 값과 같음)


def mask_outside(img_bgr, board, margin=120):
    """판(넓힌 영역) 밖을 회색으로 칠함. 학습 데이터와 예측 때 똑같이 적용해야 함"""
    H, W = img_bgr.shape[:2]
    m = board_mask(board, H, W, margin=margin)
    out = img_bgr.copy()
    out[~m] = FILL
    return out


def crop_box(mask, pad=40):
    """마스크를 감싸는 사각형 (x0, y0, x1, y1)"""
    ys, xs = np.where(mask)
    H, W = mask.shape
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad + 1), min(H, ys.max() + pad + 1))


def board_crop_box(board, margin=120):
    """mask_outside 가 남기는 영역(판 + margin)을 감싸는 사각형 (x0, y0, x1, y1), 원본 픽셀 좌표.
    판만 잘라서 학습·예측할 때 씀: mask_outside → 이 사각형으로 자름.
    잘라 낸 사진의 예측 좌표에 (x0, y0)를 더하면 원본 좌표가 됨"""
    W, H = board["image_size"]
    return tuple(int(v) for v in crop_box(board_mask(board, H, W, margin=margin), pad=0))
