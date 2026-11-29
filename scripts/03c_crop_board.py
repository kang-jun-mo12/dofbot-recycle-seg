#!/usr/bin/env python3
"""3-c단계(선택): 만든 데이터셋을 판 영역만 잘라 새 데이터셋으로 (같은 입력 크기에서 물체가 더 크게 보임).

판(+여백 120px)은 원본 2592x1944 중 약 1930x1450 부분뿐이고 나머지는 어차피 회색으로 가려져 있습니다.
판만 잘라 넣으면 imgsz 1280에서 원본의 약 66% 해상도가 됩니다 (전체 사진을 960에 넣으면 약 37%).

03_build_dataset.py 로 만든 데이터셋(판 밖 회색 처리, 원본 좌표)을 읽어서
  - 사진: 판 밖 가리기 후 남은 영역(판 다각형 + 120px)을 감싸는 사각형으로 자름
  - 라벨: 잘린 사진 기준으로 0~1 좌표를 다시 계산
결과 폴더에 crop.json(자른 사각형)을 남깁니다. 예측 때도 같은 사각형으로 잘라 넣고,
결과 좌표에 (x0, y0)를 더하면 원본 좌표입니다 (dofbot_seg.board.board_crop_box).

예)  python scripts/03_build_dataset.py --synth data/synth/images
     python scripts/03c_crop_board.py                       # -> datasets/dofbot_seg_crop
     python scripts/04_train.py --data datasets/dofbot_seg_crop/data.yaml --imgsz 1280 --name crop1280
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.board import board_crop_box, load_board  # noqa: E402
from dofbot_seg.common import ROOT  # noqa: E402


def crop_labels(text, W, H, box):
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    out = []
    for line in text.splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        xy = [float(t) for t in v[1:]]
        pts = []
        for x, y in zip(xy[0::2], xy[1::2]):
            nx = min(max((x * W - x0) / cw, 0.0), 1.0)
            ny = min(max((y * H - y0) / ch, 0.0), 1.0)
            pts.append(f"{nx:.6f} {ny:.6f}")
        out.append(v[0] + " " + " ".join(pts))
    return "\n".join(out) + ("\n" if out else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "datasets" / "dofbot_seg"))
    ap.add_argument("--out", default=str(ROOT / "datasets" / "dofbot_seg_crop"))
    ap.add_argument("--margin", type=int, default=120, help="판 다각형 바깥 여백 (px). 03_build_dataset의 판 밖 가리기와 같은 값")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if not (src / "data.yaml").exists():
        raise SystemExit(f"{src}/data.yaml 이 없습니다. 03_build_dataset.py 를 먼저 하세요.")
    board = load_board()
    box = board_crop_box(board, a.margin)
    x0, y0, x1, y1 = box
    if out.exists():
        shutil.rmtree(out)

    jobs = []
    for s in [d.name for d in sorted((src / "images").iterdir()) if d.is_dir()]:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
        jobs += [(s, p) for p in sorted((src / "images" / s).iterdir()) if p.is_file()]

    def work(job):
        s, p = job
        with Image.open(p) as im:
            W, H = im.size
            if [W, H] != list(board["image_size"]):
                raise SystemExit(f"{p.name}: 크기 {W}x{H} 가 판 설정 {board['image_size']} 와 다릅니다.")
            im.crop(box).save(out / "images" / s / p.name, quality=97)
        lab = src / "labels" / s / (p.stem + ".txt")
        text = lab.read_text() if lab.exists() else ""
        (out / "labels" / s / (p.stem + ".txt")).write_text(crop_labels(text, W, H, box))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, jobs))

    yaml = (src / "data.yaml").read_text(encoding="utf-8").splitlines()
    yaml = [f"path: {out.resolve().as_posix()}" if l.startswith("path:") else l for l in yaml]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    for f in ("val_images.txt", "test_images.txt"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    (out / "crop.json").write_text(json.dumps({"box_xyxy": list(box), "margin": a.margin,
                                               "source_size": board["image_size"]}, indent=1), encoding="utf-8")
    print(f"판 영역 ({x0},{y0})-({x1},{y1}) = {x1 - x0}x{y1 - y0} 로 자름: 사진 {len(jobs)}장 -> {out}")


if __name__ == "__main__":
    main()
