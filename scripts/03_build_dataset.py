#!/usr/bin/env python3
"""3단계: 검수한 LabelMe JSON → YOLO-seg 데이터셋 (train/val 나누기).

결과: datasets/dofbot_seg/
        images/train, val, test   (사진 복사)
        labels/train, val, test    ("<클래스 번호> x1 y1 x2 y2 ..." 0~1 정규화 다각형)
        data.yaml                  (학습에 바로 쓰는 설정)

JSON이 없는 사진은 넣지 않습니다(라벨 없는 사진 = '물체 없음'으로 학습되면 안 되므로).

판 밖 가리기(기본): 라벨은 판 위 물체만 있으므로, 판 밖(옆 책상의 같은 컵·병 등)은 회색으로 칠해서 넣습니다.
안 가리면 YOLO가 "판 밖의 컵 = 물체 아님"으로 배워 헷갈립니다. 예측 때도 똑같이 가려야 합니다(05_predict.py 기본).
좌표는 원본 사진 그대로라 로봇 좌표 변환은 바뀌지 않습니다.

train/val/test 나누기(기본 8:1:1, --group 10): 연속 촬영이라 이웃 사진이 거의 같아서, 10장씩 묶어 묶음 단위로 나눕니다.
  --seed 를 안 주면 가능한 묶음 조합을 전부 따져, val과 test 모두에 모든 클래스가 가장 고르게 들어가는 조합을 씁니다
  (자세별 사진이 몇 구간에 몰려 있어서, 아무렇게나 나누면 val/test에 어떤 클래스가 거의 없을 수 있음).
  --test 0 이면 예전처럼 train/val만 나눕니다.

합성 사진(03b_synthesize.py)은 --synth 로 넣으며 train에만 들어갑니다 (val/test는 늘 실제 사진만).
val/test 목록은 <out>/val_images.txt, test_images.txt 에 남기고, 합성 재료에 val/test 사진 물체가 섞였으면 멈춥니다.

예)  python scripts/03_build_dataset.py              # train/val/test 8:1:1
     python scripts/03_build_dataset.py --synth data/synth/images   # 합성 사진을 train에 추가
     python scripts/03_build_dataset.py --val 0.2 --seed 1   # seed 직접 지정
     python scripts/03_build_dataset.py --no-mask    # 판 밖도 그대로 (판 밖 물체까지 라벨한 경우)
"""
import argparse
import itertools
import json
import math
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import load_board, mask_outside  # noqa: E402

from dofbot_seg.common import ROOT, json_path_for, list_images, load_classes, read_labelme  # noqa: E402


def balanced_groups(items, group, k_val, k_test, val_frac, test_frac, names, top=1500, max_combos=200000):
    """묶음 단위로 val/test 묶음을 고름 (가능한 조합을 전부 따져 봄).
    기준: val·test 각각에서 클래스별 비율 / 목표 비율 의 최솟값이 가장 크고, 동점이면 목표 비율과 가장 가까운 것"""
    groups = [items[i:i + group] for i in range(0, len(items), group)]
    cnt = np.zeros((len(groups), len(names)))
    for gi, g in enumerate(groups):
        for p in g:
            for s in read_labelme(json_path_for(p))["shapes"]:
                if s["label"] in names:
                    cnt[gi, names.index(s["label"])] += 1
    tot = cnt.sum(0)
    used = tot > 0

    def combos_of(k):
        n = len(groups)
        if k == 0:
            return np.zeros((1, 0), int)
        if math.comb(n, k) <= max_combos:
            return np.array(list(itertools.combinations(range(n), k)))
        rng = np.random.default_rng(0)
        return np.unique(np.sort(np.array([rng.choice(n, k, replace=False) for _ in range(max_combos)]), 1), axis=0)

    def score(combos, target):
        if combos.shape[1] == 0:
            return np.full(len(combos), np.inf), np.zeros(len(combos))
        r = (cnt[combos].sum(1)[:, used] / tot[used]) / target
        return r.min(1), ((r - 1) ** 2).sum(1)

    def member(combos):
        m = np.zeros((len(combos), len(groups)), bool)
        if combos.shape[1]:
            m[np.arange(len(combos))[:, None], combos] = True
        return m

    vc, tc = combos_of(k_val), combos_of(k_test)
    vmn, vdev = score(vc, val_frac)
    tmn, tdev = score(tc, test_frac)
    vm, tm = member(vc), member(tc)
    best = None
    for i in np.argsort(-vmn)[:top]:
        ok = ~(tm & vm[i]).any(1)
        sc = np.where(ok, np.minimum(tmn, vmn[i]), -1.0)
        d = tdev + vdev[i]
        j = np.lexsort((d, -sc))[0]
        key = (sc[j], -d[j])
        if best is None or key > best[0]:
            best = (key, i, j)
    (sc, _), i, j = best
    pick = lambda c: {p for gi in c for p in groups[gi]}  # noqa: E731
    return pick(vc[i]), pick(tc[j]), sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--out", default=str(ROOT / "datasets" / "dofbot_seg"))
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1, help="test 비율 (0이면 test 없이 train/val만)")
    ap.add_argument("--seed", type=int, default=None,
                    help="안 주면 클래스가 val·test에 가장 고르게 나뉘는 묶음 조합을 자동으로 고름")
    ap.add_argument("--no-mask", action="store_true", help="판 밖을 가리지 않음")
    ap.add_argument("--group", type=int, default=10,
                    help="촬영 순서대로 이만큼씩 묶어 묶음 단위로 train/val 나눔 (연속 사진 누출 방지). 1이면 사진 단위")
    ap.add_argument("--synth", nargs="+", default=None,
                    help="합성 사진 폴더 (train에만 넣음, 여러 개 가능). 예: data/synth/images data/synth_hard/images")
    a = ap.parse_args()

    classes = load_classes()
    names = [c["name"] for c in classes]
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)                       # 매번 새로 만듦 (원본 data/images 는 건드리지 않음)
    splits = ("train", "val", "test") if a.test > 0 else ("train", "val")
    for s in splits:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    items = [p for p in list_images(a.images) if json_path_for(p).exists()]
    if not items:
        raise SystemExit("라벨(JSON)이 있는 사진이 없습니다. 1단계(자동 라벨)와 2단계(검수)를 먼저 하세요.")
    n_val = max(1, int(round(len(items) * a.val)))
    n_test = int(round(len(items) * a.test)) if a.test > 0 else 0
    if a.group > 1:
        # 연속 촬영이라 바로 옆 사진끼리 거의 같음 → 사진 단위로 섞으면 val/test에 train과 똑같은 장면이 들어가
        # 점수가 부풀려짐. 촬영 순서대로 group장씩 묶어서 묶음 단위로 val/test에 보냄.
        items.sort()
        if a.seed is None:
            k_val = max(1, round(n_val / a.group))
            k_test = round(n_test / a.group) if n_test else 0
            val_set, test_set, frac = balanced_groups(items, a.group, k_val, k_test, a.val, a.test or 1.0, names)
            print(f"균형 분할: val·test 모두 클래스마다 목표 비율의 {frac:.0%} 이상 들어감")
        else:
            groups = [items[i:i + a.group] for i in range(0, len(items), a.group)]
            random.Random(a.seed).shuffle(groups)
            val_set, test_set = set(), set()
            for g in groups:
                if len(val_set) < n_val:
                    val_set.update(g)
                elif len(test_set) < n_test:
                    test_set.update(g)
    else:
        random.Random(a.seed or 0).shuffle(items)
        val_set, test_set = set(items[:n_val]), set(items[n_val:n_val + n_test])
    split = {p: ("val" if p in val_set else "test" if p in test_set else "train") for p in items}
    n_val, n_test = len(val_set), len(test_set)
    val_names = sorted(p.name for p, s in split.items() if s == "val")
    test_names = sorted(p.name for p, s in split.items() if s == "test")
    n_syn, synth_set = 0, set()
    for folder in a.synth or []:
        meta = Path(folder).parent / "meta.json"
        if meta.exists():
            excl = set(json.loads(meta.read_text(encoding="utf-8"))["val_excluded"])
            if not set(val_names + test_names) <= excl:
                raise SystemExit(f"{folder}: 합성 사진을 만들 때와 val/test가 달라져, 합성 재료에 val/test 물체가 섞였을 수 "
                                 "있습니다. python scripts/03b_synthesize.py 를 다시 실행한 뒤 이 명령을 다시 하세요.")
        syn = [p for p in list_images(folder) if json_path_for(p).exists()]
        clash = {p.name for p in syn} & {p.name for p in synth_set}
        if clash:
            raise SystemExit(f"{folder}: 다른 합성 폴더와 파일 이름이 겹칩니다 (예: {sorted(clash)[0]}). 03b의 --prefix 를 다르게 주세요.")
        for p in syn:
            split[p] = "train"
        synth_set |= set(syn)
        n_syn += len(syn)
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
    if test_names:
        (out / "test_images.txt").write_text("\n".join(test_names) + "\n", encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        + ("test: images/test\n" if test_names else "")
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")
    print(f"사진 {len(items)}장 (train {len(items) - n_val - n_test}, val {n_val}, test {n_test})"
          + (f" + 합성 {n_syn}장(train)" if n_syn else "") + f", 물체 {n_obj}개 -> {out}"
          + ("" if board is None else "  [판 밖 회색 처리]"))
    if skipped:
        print("!! 클래스 목록에 없어 뺀 라벨:", skipped)


if __name__ == "__main__":
    main()
