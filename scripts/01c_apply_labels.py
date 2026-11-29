#!/usr/bin/env python3
"""1-c단계: Claude가 정한 클래스(outputs/claude_labels.csv)를 라벨 JSON에 적용.

CSV 형식: image,idx,label,note
  idx   = 01b_make_sheets.py 시트의 물체 번호 (= JSON 안 shapes 순서)
  label = configs/classes.yaml 의 클래스 이름, 또는 none (물체 아님 → 지움)
  note  = 'bad_mask'/'check' 로 시작하면 검수 때 꼭 볼 것 (JSON shape의 flags.check = true)

주의: 01_autolabel.py 를 다시 돌려 JSON을 새로 만들었다면 번호가 바뀌므로 시트부터 다시 만들어야 합니다.
      한 번 적용한 사진은 none 삭제·조각 합치기로 번호가 바뀌므로 다시 적용하지 않고 건너뜁니다.

조각 합치기: 사진마다 6종이 하나씩이므로, 같은 종류가 두 조각으로 잡혀 서로 붙어 있으면
(예: 컵 몸통 / 테두리가 따로 잡힘) 두 마스크를 합쳐 하나로 만듭니다.

예)  python scripts/01c_apply_labels.py
     python scripts/01c_apply_labels.py --preview   # outputs/label_preview/ 에 결과 그림
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.common import (ROOT, draw_shapes, ensure_dir, load_classes, mask_to_polygon,  # noqa: E402
                               read_labelme)

LABELS_CSV = ROOT / "outputs" / "claude_labels.csv"
POSES = ("_standing", "_lying", "_upside_down", "_front", "_back")


def kind_of(label):
    for suf in POSES:
        if label.endswith(suf):
            return label[: -len(suf)]
    return label


def _mask(s, H, W):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.asarray(s["points"], np.int32)], 1)
    return m


def merge_pieces(shapes, H, W, touch=15):
    """같은 종류 조각이 서로 붙어 있으면 합침. 클래스는 큰 조각 것을 따름. 합친 횟수 반환"""
    n = 0
    k_ = np.ones((2 * touch + 1, 2 * touch + 1), np.uint8)
    changed = True
    while changed:
        changed = False
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                a, b = shapes[i], shapes[j]
                if kind_of(a["label"]) != kind_of(b["label"]):
                    continue
                ma, mb = _mask(a, H, W), _mask(b, H, W)
                if not np.logical_and(cv2.dilate(ma, k_), mb).any():
                    continue
                big = a if ma.sum() >= mb.sum() else b
                u = cv2.morphologyEx(np.maximum(ma, mb), cv2.MORPH_CLOSE, k_)
                poly = mask_to_polygon(u)
                if not poly:
                    continue
                big["points"] = [[float(x), float(y)] for x, y in poly]
                big["description"] = big.get("description", "") + " | merged"
                big.setdefault("flags", {}).pop("check", None)     # 조각 문제는 합쳐서 해결됨
                shapes.remove(b if big is a else a)
                n += 1
                changed = True
                break
            if changed:
                break
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--csv", default=str(LABELS_CSV))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--force", action="store_true", help="이미 적용한 사진도 다시 적용 (번호가 어긋날 수 있음!)")
    a = ap.parse_args()
    names = [c["name"] for c in load_classes()]
    rows = defaultdict(dict)
    with open(a.csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] not in names and r["label"] != "none":
                raise SystemExit(f"알 수 없는 클래스: {r}")
            rows[r["image"]][int(r["idx"])] = (r["label"], (r.get("note") or "").strip())
    prev = ensure_dir(ROOT / "outputs" / "label_preview") if a.preview else None
    cnt, n_del, n_check, n_merge, n_skip = Counter(), 0, 0, 0, 0
    for img_name, lab in rows.items():
        jp = (Path(a.images) / img_name).with_suffix(".json")
        d = read_labelme(jp)
        if d.get("dofbot", {}).get("claude_classified") and not a.force:
            n_skip += 1
            continue
        new = []
        for k, s in enumerate(d["shapes"]):
            if k not in lab:
                new.append(s)                      # 분류 안 된 것은 그대로 (SAM 3 추측 클래스)
                continue
            label, note = lab[k]
            if label == "none":
                n_del += 1
                continue
            sam_desc = s.get("description", "")
            if sam_desc.startswith("claude") and " | " in sam_desc:   # 다시 적용할 때 앞 기록은 떼어 냄
                sam_desc = sam_desc.split(" | ", 1)[1]
            s["label"] = label
            s["description"] = "claude" + (f" [{note}]" if note else "") + f" | {sam_desc}"
            if note.startswith(("bad_mask", "check")):
                s.setdefault("flags", {})["check"] = True
                n_check += 1
            cnt[label] += 1
            new.append(s)
        n_merge += merge_pieces(new, d["imageHeight"], d["imageWidth"])
        d["shapes"] = new
        d.setdefault("dofbot", {})["claude_classified"] = True
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        if prev:
            img = cv2.imread(str(Path(a.images) / img_name))
            vis = draw_shapes(img, new, names)
            for s in new:
                if s.get("flags", {}).get("check"):
                    x, y = map(int, min(s["points"], key=lambda q: q[1]))
                    cv2.putText(vis, "CHECK", (x, max(30, y - 40)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
            cv2.imwrite(str(Path(prev) / img_name), cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))
    print(f"사진 {len(rows) - n_skip}장에 적용 (이미 적용돼 건너뜀 {n_skip}) | 지운 것(none) {n_del} | "
          f"조각 합침 {n_merge} | 검수 표시(check) {n_check}")
    for n in names:
        print(f"  {n:16s} {cnt[n]}")
    if prev:
        print(f"그림 -> {prev}")


if __name__ == "__main__":
    main()
