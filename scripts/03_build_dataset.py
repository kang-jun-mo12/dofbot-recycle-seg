#!/usr/bin/env python3
"""3단계: 검수한 LabelMe JSON → YOLO-seg 데이터셋 (train/val 나누기).

결과: datasets/dofbot_seg/
        images/train, images/val   (사진 복사)
        labels/train, labels/val   ("<클래스 번호> x1 y1 x2 y2 ..." 0~1 정규화 다각형)
        data.yaml                  (학습에 바로 쓰는 설정)

JSON이 없는 사진은 넣지 않습니다(라벨 없는 사진 = '물체 없음'으로 학습되면 안 되므로).

예)  python scripts/03_build_dataset.py              # val 15%
     python scripts/03_build_dataset.py --val 0.2 --seed 1
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.common import ROOT, json_path_for, list_images, load_classes, read_labelme  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--out", default=str(ROOT / "datasets" / "dofbot_seg"))
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    classes = load_classes()
    names = [c["name"] for c in classes]
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)                       # 매번 새로 만듦 (원본 data/images 는 건드리지 않음)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    items = [p for p in list_images(a.images) if json_path_for(p).exists()]
    if not items:
        raise SystemExit("라벨(JSON)이 있는 사진이 없습니다. 1단계(자동 라벨)와 2단계(검수)를 먼저 하세요.")
    random.Random(a.seed).shuffle(items)
    n_val = max(1, int(round(len(items) * a.val)))
    split = {p: ("val" if i < n_val else "train") for i, p in enumerate(items)}
    skipped, n_obj = {}, 0
    for p, s in split.items():
        d = read_labelme(json_path_for(p))
        W, H = d["imageWidth"], d["imageHeight"]
        lines = []
        for sh in d["shapes"]:
            if sh.get("shape_type", "polygon") != "polygon" or len(sh["points"]) < 3:
                continue
            if sh["label"] not in names:
                skipped[sh["label"]] = skipped.get(sh["label"], 0) + 1
                continue
            pts = [f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in sh["points"]]
            lines.append(f"{names.index(sh['label'])} " + " ".join(pts))
        shutil.copy2(p, out / "images" / s / p.name)
        (out / "labels" / s / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_obj += len(lines)
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")
    print(f"사진 {len(items)}장 (train {len(items) - n_val}, val {n_val}), 물체 {n_obj}개 -> {out}")
    if skipped:
        print("!! 클래스 목록에 없어 뺀 라벨:", skipped)


if __name__ == "__main__":
    main()
