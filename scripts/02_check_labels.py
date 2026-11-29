#!/usr/bin/env python3
"""2단계 보조: 라벨 상태 점검. 검수 전/후에 돌려서 확인하세요.

- 클래스별 물체 수, 라벨 없는 사진, 클래스 목록에 없는 이름(오타)을 출력
- --preview 를 주면 outputs/label_preview/ 에 라벨을 그린 그림을 저장 (빠르게 훑어보기용)

예)  python scripts/02_check_labels.py
     python scripts/02_check_labels.py --preview
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.common import ROOT, draw_shapes, ensure_dir, json_path_for, list_images, load_classes, read_labelme  # noqa: E402


SUFFIXES = ("_standing", "_lying", "_upside_down", "_front", "_back")


def kind_of(label):
    """클래스 이름에서 자세·면을 뗀 물체 종류 (예: cup_upside_down → cup)"""
    for suf in SUFFIXES:
        if label.endswith(suf):
            return label[: -len(suf)]
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--one-each", action="store_true",
                    help="사진마다 물체 종류(자세·면 무시)가 하나씩만 있는지 검사 (우리 촬영처럼 종류별 1개씩 놓은 경우)")
    a = ap.parse_args()
    classes = load_classes()
    names = [c["name"] for c in classes]
    ko = {c["name"]: c["ko"] for c in classes}
    cnt, bad, missing, empty, auto_only = Counter(), Counter(), [], [], 0
    all_kinds, odd = {kind_of(n) for n in names}, []
    imgs = list_images(a.images)
    prev = ensure_dir(ROOT / "outputs" / "label_preview") if a.preview else None
    for p in imgs:
        jp = json_path_for(p)
        if not jp.exists():
            missing.append(p.name)
            continue
        d = read_labelme(jp)
        shapes = [s for s in d["shapes"] if s.get("shape_type", "polygon") == "polygon"]
        if not shapes:
            empty.append(p.name)
        if all(str(s.get("description", "")).startswith("auto:") for s in shapes) and shapes:
            auto_only += 1
        for s in shapes:
            (cnt if s["label"] in names else bad)[s["label"]] += 1
        if a.one_each:
            kinds = Counter(kind_of(s["label"]) for s in shapes)
            wrong = {k: v for k, v in kinds.items() if v != 1}
            missing_kinds = sorted(all_kinds - set(kinds))
            if wrong or missing_kinds:
                odd.append((p.name, wrong, missing_kinds))
        if prev:
            img = cv2.imread(str(p))
            out = draw_shapes(img, shapes, names)
            cv2.imwrite(str(Path(prev) / p.name), cv2.resize(out, (out.shape[1] // 2, out.shape[0] // 2)))
    print(f"사진 {len(imgs)}장 | 라벨 있음 {len(imgs) - len(missing)} | 라벨 없음 {len(missing)} | 물체 0개 {len(empty)}")
    print(f"자동 라벨 그대로(한 번도 안 고친 것으로 보이는) 사진: {auto_only}장")
    print("\n클래스별 물체 수:")
    for n in names:
        print(f"  {n:16s} {ko[n]:10s} {cnt[n]:5d}")
    if bad:
        print("\n!! 클래스 목록에 없는 이름 (오타 - 고쳐야 학습에 들어감):", dict(bad))
    if missing[:10]:
        print("\n라벨 없는 사진 예:", missing[:10])
    if a.one_each:
        print(f"\n종류별 1개씩 검사: 어긋난 사진 {len(odd)}장")
        for name, wrong, miss in odd:
            print(f"  {name}: " + (f"개수 이상 {wrong} " if wrong else "") + (f"없음 {miss}" if miss else ""))
    if prev:
        print(f"\n확인용 그림 -> {prev}")


if __name__ == "__main__":
    main()
