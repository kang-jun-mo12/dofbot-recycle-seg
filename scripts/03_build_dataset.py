#!/usr/bin/env python3
"""3단계: 검수한 LabelMe JSON → YOLO-seg 데이터셋 (train/val 나누기).

결과: datasets/dofbot_seg/
        images/train, images/val   (사진 복사)
        labels/train, labels/val   ("<클래스 번호> x1 y1 x2 y2 ..." 0~1 정규화 다각형)
        data.yaml                  (학습에 바로 쓰는 설정)

JSON이 없는 사진은 넣지 않습니다(라벨 없는 사진 = '물체 없음'으로 학습되면 안 되므로).

판 밖 가리기(기본): 라벨은 판 위 물체만 있으므로, 판 밖(옆 책상의 같은 컵·병 등)은 회색으로 칠해서 넣습니다.
안 가리면 YOLO가 "판 밖의 컵 = 물체 아님"으로 배워 헷갈립니다. 예측 때도 똑같이 가려야 합니다(05_predict.py 기본).
좌표는 원본 사진 그대로라 로봇 좌표 변환은 바뀌지 않습니다.

train/val 나누기(기본 --group 10): 연속 촬영이라 이웃 사진이 거의 같아서, 10장씩 묶어 묶음 단위로 나눕니다.
  --seed 를 안 주면 seed 0~299 중 모든 클래스가 val에 가장 고르게 들어가는 것을 골라 씁니다
  (자세별 사진이 몇 구간에 몰려 있어서, 아무 seed나 쓰면 val에 어떤 클래스가 거의 없을 수 있음).

합성 사진(03b_synthesize.py)은 --synth 로 넣으며 train에만 들어갑니다 (val은 늘 실제 사진만).
val 목록은 <out>/val_images.txt 에 남기고, 합성 재료에 val 사진 물체가 섞였으면 멈춥니다.

예)  python scripts/03_build_dataset.py              # val 15%
     python scripts/03_build_dataset.py --synth data/synth/images   # 합성 사진을 train에 추가
     python scripts/03_build_dataset.py --val 0.2 --seed 1   # seed 직접 지정
     python scripts/03_build_dataset.py --no-mask    # 판 밖도 그대로 (판 밖 물체까지 라벨한 경우)
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import load_board, mask_outside  # noqa: E402
from collections import Counter  # noqa: E402

from dofbot_seg.common import ROOT, json_path_for, list_images, load_classes, read_labelme  # noqa: E402


def group_split(items, group, n_val, seed):
    groups = [items[i:i + group] for i in range(0, len(items), group)]
    random.Random(seed).shuffle(groups)
    val_set, k = set(), 0
    while len(val_set) < n_val and k < len(groups):
        val_set.update(groups[k])
        k += 1
    return val_set


def balanced_seed(items, group, n_val, names, tries=300):
    """val 안의 클래스별 비율 중 가장 작은 값이 가장 큰 seed"""
    labs = {p: [s["label"] for s in read_labelme(json_path_for(p))["shapes"]] for p in items}
    tot = Counter(l for v in labs.values() for l in v)
    used = [n for n in names if tot[n]]
    best = (-1.0, 0)
    for seed in range(tries):
        c = Counter(l for p in group_split(items, group, n_val, seed) for l in labs[p])
        best = max(best, (min(c[n] / tot[n] for n in used), -seed))
    return -best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--out", default=str(ROOT / "datasets" / "dofbot_seg"))
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=None, help="안 주면 클래스가 고르게 나뉘는 seed를 자동으로 고름")
    ap.add_argument("--no-mask", action="store_true", help="판 밖을 가리지 않음")
    ap.add_argument("--group", type=int, default=10,
                    help="촬영 순서대로 이만큼씩 묶어 묶음 단위로 train/val 나눔 (연속 사진 누출 방지). 1이면 사진 단위")
    ap.add_argument("--synth", default=None, help="합성 사진 폴더 (train에만 넣음). 예: data/synth/images")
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
    n_val = max(1, int(round(len(items) * a.val)))
    if a.group > 1:
        # 연속 촬영이라 바로 옆 사진끼리 거의 같음 → 사진 단위로 섞으면 val에 train과 똑같은 장면이 들어가
        # 점수가 부풀려짐. 촬영 순서대로 group장씩 묶어서 묶음 단위로 val에 보냄.
        items.sort()
        if a.seed is None:
            a.seed, frac = balanced_seed(items, a.group, n_val, names)
            print(f"seed {a.seed} 사용 (val에 클래스마다 최소 {frac:.0%} 들어감)")
        val_set = group_split(items, a.group, n_val, a.seed)
        split = {p: ("val" if p in val_set else "train") for p in items}
        n_val = len(val_set)
    else:
        random.Random(a.seed or 0).shuffle(items)
        split = {p: ("val" if i < n_val else "train") for i, p in enumerate(items)}
    val_names = sorted(p.name for p, s in split.items() if s == "val")
    n_syn, synth_set = 0, set()
    if a.synth:
        meta = Path(a.synth).parent / "meta.json"
        if meta.exists():
            excl = set(json.loads(meta.read_text(encoding="utf-8"))["val_excluded"])
            if not set(val_names) <= excl:
                raise SystemExit("합성 사진을 만들 때와 val이 달라져, 합성 재료에 val 물체가 섞였을 수 있습니다. "
                                 "python scripts/03b_synthesize.py 를 다시 실행한 뒤 이 명령을 다시 하세요.")
        syn = [p for p in list_images(a.synth) if json_path_for(p).exists()]
        for p in syn:
            split[p] = "train"
        synth_set = set(syn)
        n_syn = len(syn)
    board = None if a.no_mask else load_board(a.images)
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
        if board is None or p in synth_set:      # 합성 사진은 이미 판 밖이 가려져 있음
            shutil.copy2(p, out / "images" / s / p.name)
        else:
            cv2.imwrite(str(out / "images" / s / p.name), mask_outside(cv2.imread(str(p)), board),
                        [cv2.IMWRITE_JPEG_QUALITY, 97])
        (out / "labels" / s / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_obj += len(lines)
    (out / "val_images.txt").write_text("\n".join(val_names) + "\n", encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")
    print(f"사진 {len(items)}장 (train {len(items) - n_val}, val {n_val})"
          + (f" + 합성 {n_syn}장(train)" if n_syn else "") + f", 물체 {n_obj}개 -> {out}"
          + ("" if board is None else "  [판 밖 회색 처리]"))
    if skipped:
        print("!! 클래스 목록에 없어 뺀 라벨:", skipped)


if __name__ == "__main__":
    main()
