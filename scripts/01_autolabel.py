#!/usr/bin/env python3
"""1단계: 자동 라벨링 (초벌). 사진마다 LabelMe/X-AnyLabeling 형식 JSON을 사진 옆에 만듭니다.

백엔드
  sam3      : SAM 3에 클래스별 영어 문장(configs/classes.yaml의 prompts)을 주고, 물체마다 마스크를 받음 (기본)
              → Hugging Face에서 facebook/sam3 접근 승인 + `hf auth login` 필요
  dino_sam2 : Grounding DINO가 문장으로 박스를 찾고, SAM 2.1 Large가 그 박스를 정밀 분할 (승인 불필요)

여러 문장이 같은 물체를 잡으면 점수가 가장 높은 것 하나만 남깁니다(마스크 NMS).
이미 JSON이 있는 사진(= 사람이 검수한 것일 수 있음)은 건너뜁니다. 다시 만들려면 --overwrite.

예)  python scripts/01_autolabel.py                       # SAM 3, data/images 전체
     python scripts/01_autolabel.py --backend dino_sam2   # 대안
     python scripts/01_autolabel.py --limit 10 --preview  # 10장만 시험 + 확인용 그림
"""
import argparse
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.common import (ROOT, draw_shapes, ensure_dir, json_path_for, list_images, load_classes,  # noqa: E402
                               mask_nms, mask_to_polygon, read_labelme, write_labelme)
from dofbot_seg.board import board_mask, crop_box, load_board, marker_mask  # noqa: E402


def prompt_table(classes):
    """[(class_name, prompt), ...]  같은 문장이 여러 클래스에 있으면(예: 과자봉지 앞/뒤) 한 번만 돌림"""
    seen, out = set(), []
    for c in classes:
        for p in c["prompts"]:
            if p not in seen:
                seen.add(p)
                out.append((c["name"], p))
    return out


def _cast_floats(o, dt):
    """텐서·튜플·딕셔너리(ModelOutput 포함) 안의 실수 텐서를 dt로 바꿈"""
    if torch.is_tensor(o):
        return o.to(dt) if o.is_floating_point() else o
    if isinstance(o, Mapping):
        for k in list(o.keys()):
            o[k] = _cast_floats(o[k], dt)
        return o
    if isinstance(o, tuple) and hasattr(o, "_fields"):
        return type(o)(*[_cast_floats(x, dt) for x in o])
    if isinstance(o, (list, tuple)):
        return type(o)(_cast_floats(x, dt) for x in o)
    return o


def _half_island(module):
    """module만 fp16으로 돌리고, 입출력은 fp32로 주고받게 함"""
    module.half()
    module.register_forward_pre_hook(
        lambda m, args, kwargs: (_cast_floats(args, torch.float16), _cast_floats(kwargs, torch.float16)),
        with_kwargs=True)
    module.register_forward_hook(lambda m, args, out: _cast_floats(out, torch.float32))


# ======================= SAM 3 =======================
class Sam3Backend:
    def __init__(self, model_id, device, dtype):
        """dtype = "mixed" 이면 큰 부분(비전 백본·텍스트 인코더)만 fp16, 나머지(검출·마스크 헤드)는 fp32.
        sm_80 미만 GPU(GTX 1650 등)는 bf16이 없고, 모델 전체를 fp16으로 돌리면 마스크가 넘쳐(NaN) 빈 마스크가 나옴."""
        try:
            from transformers import Sam3Model, Sam3Processor
        except ImportError as e:
            raise SystemExit("transformers에 SAM 3가 없습니다. `pip install -U transformers` 후 다시 실행하세요.\n" + str(e))
        print(f"loading {model_id} ...")
        mixed = dtype == "mixed"
        if mixed:
            dtype = torch.float32
        try:
            self.model = Sam3Model.from_pretrained(model_id, torch_dtype=dtype)
            if mixed:
                _half_island(self.model.vision_encoder.backbone)
                _half_island(self.model.text_encoder)
            self.model = self.model.to(device).eval()
            self.proc = Sam3Processor.from_pretrained(model_id)
        except OSError as e:
            raise SystemExit("SAM 3 가중치를 받지 못했습니다. (1) huggingface.co/facebook/sam3 접근 승인 여부, "
                             "(2) `hf auth login` 로그인 여부를 확인하세요. 승인 전이면 --backend dino_sam2 를 쓰세요.\n" + str(e))
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def detect(self, pil, prompts, score_thr):
        dets = []
        img_in = self.proc(images=pil, return_tensors="pt").to(self.device)
        sizes = img_in.get("original_sizes").tolist()
        try:      # 사진은 한 번만 인코딩하고 문장만 바꿔 가며 (빠름)
            vis = self.model.get_vision_features(pixel_values=img_in.pixel_values.to(self.dtype))
            for cls, p in prompts:
                t_in = self.proc(text=p, return_tensors="pt").to(self.device)
                out = self.model(vision_embeds=vis, **t_in)
                dets += self._collect(out, sizes, cls, p, score_thr)
        except (TypeError, AttributeError, ValueError):   # 버전 차이: 문장마다 통째로 실행
            for cls, p in prompts:
                inp = self.proc(images=pil, text=p, return_tensors="pt").to(self.device)
                if "pixel_values" in inp:
                    inp["pixel_values"] = inp["pixel_values"].to(self.dtype)
                out = self.model(**inp)
                dets += self._collect(out, sizes, cls, p, score_thr)
        return dets

    def _collect(self, out, sizes, cls, prompt, score_thr):
        r = self.proc.post_process_instance_segmentation(out, threshold=score_thr, mask_threshold=0.5,
                                                         target_sizes=sizes)[0]
        res = []
        for m, s in zip(r["masks"], r["scores"]):
            res.append({"mask": m.cpu().numpy() > 0, "score": float(s), "label": cls, "prompt": prompt})
        return res


# ======================= Grounding DINO + SAM 2.1 =======================
class DinoSam2Backend:
    def __init__(self, dino_id, sam2_id, device, dtype):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        try:
            from transformers import Sam2Model, Sam2Processor
        except ImportError as e:
            raise SystemExit("transformers에 SAM 2가 없습니다. `pip install -U transformers` 후 다시 실행하세요.\n" + str(e))
        print(f"loading {dino_id} and {sam2_id} ...")
        self.dproc = AutoProcessor.from_pretrained(dino_id)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(device).eval()
        self.sproc = Sam2Processor.from_pretrained(sam2_id)
        self.sam2 = Sam2Model.from_pretrained(sam2_id).to(device).eval()
        self.device = device

    @staticmethod
    def _match(label, prompts):
        """DINO가 돌려준 문구 → 가장 비슷한 프롬프트의 클래스"""
        lw = set(str(label).lower().replace(".", " ").split())
        best, cls = -1.0, prompts[0][0]
        for c, p in prompts:
            pw = set(p.lower().split())
            j = len(lw & pw) / max(1, len(lw | pw))
            if j > best:
                best, cls = j, c
        return cls

    @torch.no_grad()
    def detect(self, pil, prompts, score_thr):
        text = ". ".join(p.lower() for _, p in prompts) + "."
        inp = self.dproc(images=pil, text=text, return_tensors="pt").to(self.device)
        out = self.dino(**inp)
        size = [pil.size[::-1]]
        try:
            r = self.dproc.post_process_grounded_object_detection(out, inp.input_ids, threshold=score_thr,
                                                                  text_threshold=0.25, target_sizes=size)[0]
        except TypeError:                                  # 예전 transformers
            r = self.dproc.post_process_grounded_object_detection(out, inp.input_ids, box_threshold=score_thr,
                                                                  text_threshold=0.25, target_sizes=size)[0]
        labels = r.get("text_labels", r.get("labels"))
        boxes, scores = r["boxes"], r["scores"]
        if len(boxes) == 0:
            return []
        from torchvision.ops import nms
        keep = nms(boxes.float(), scores.float(), 0.6).tolist()
        boxes = boxes[keep].tolist()
        scores = scores[keep].tolist()
        labels = [labels[i] for i in keep]
        s_in = self.sproc(images=pil, input_boxes=[boxes], return_tensors="pt").to(self.device)
        s_out = self.sam2(**s_in, multimask_output=False)
        masks = self.sproc.post_process_masks(s_out.pred_masks.cpu(), s_in["original_sizes"])[0]
        dets = []
        for k in range(len(boxes)):
            m = masks[k]
            m = (m[0] if m.ndim == 3 else m).numpy() > 0
            dets.append({"mask": m, "score": float(scores[k]), "label": self._match(labels[k], prompts),
                         "prompt": str(labels[k])})
        return dets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sam3", "dino_sam2"], default="sam3")
    ap.add_argument("--images", default=str(ROOT / "data" / "images"))
    ap.add_argument("--score", type=float, default=0.4, help="이 점수보다 낮은 검출은 버림 (놓치는 게 많으면 낮추기)")
    ap.add_argument("--min-area", type=float, default=0.0002, help="사진 면적 대비 최소 크기 (작은 잡티 제거)")
    ap.add_argument("--max-area", type=float, default=0.08, help="사진 면적 대비 최대 크기 (책상·종이 등 큰 영역 제거)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 N장만 (시험용)")
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 JSON도 다시 만듦 (검수한 라벨이 지워짐!)")
    ap.add_argument("--preview", action="store_true", help="outputs/autolabel_preview/ 에 확인용 그림 저장")
    ap.add_argument("--dtype", choices=["auto", "bf16", "mixed", "fp32"], default="auto",
                    help="SAM 3 연산 정밀도. auto = sm_80 이상 bf16, 그 아래 GPU(GTX 1650 등)는 mixed "
                         "(백본만 fp16, 헤드는 fp32. 전부 fp16이면 마스크가 NaN으로 비어 버림)")
    ap.add_argument("--board", action="store_true",
                    help="판(ArUco 마커 12·13·19·21 사이) 위 물체만 라벨. 판 부분만 잘라 넣어 마스크도 더 정밀해짐")
    ap.add_argument("--board-margin", type=int, default=120, help="판 영역을 이만큼(픽셀) 넓혀서 판 가장자리 물체 포함")
    ap.add_argument("--add-missing", action="store_true",
                    help="JSON이 이미 있는 사진에 다시 돌려서, 기존 물체와 안 겹치는 새 검출만 뒤에 덧붙임 (기존 라벨 보존)")
    ap.add_argument("--only", nargs="+", default=None, help="이 사진 이름들만 처리 (예: 20261127_220849.jpg)")
    ap.add_argument("--sam3-model", default="facebook/sam3")
    ap.add_argument("--dino-model", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--sam2-model", default="facebook/sam2.1-hiera-large")
    a = ap.parse_args()

    classes = load_classes()
    prompts = prompt_table(classes)
    names = [c["name"] for c in classes]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.dtype == "auto":
        # bf16은 Ampere(sm_80) 이상에서만 하드웨어 지원. GTX 16/RTX 20 시리즈(sm_75) 등은 mixed를 씁니다.
        if device != "cuda":
            dtype = torch.float32
        elif torch.cuda.get_device_capability(0)[0] >= 8:
            dtype = torch.bfloat16
        else:
            dtype = "mixed"
    else:
        dtype = {"bf16": torch.bfloat16, "mixed": "mixed", "fp32": torch.float32}[a.dtype]
    print(f"device={device}, dtype={dtype}")
    if device == "cpu":
        print("경고: GPU(CUDA)가 안 보입니다. 매우 느립니다. setup 스크립트로 CUDA판 PyTorch를 설치했는지 확인하세요.")
    backend = (Sam3Backend(a.sam3_model, device, dtype) if a.backend == "sam3"
               else DinoSam2Backend(a.dino_model, a.sam2_model, device, dtype))

    imgs = list_images(a.images)
    if a.only:
        imgs = [p for p in imgs if p.name in set(a.only)]
    if a.add_missing:
        todo = [p for p in imgs if json_path_for(p).exists()]
    else:
        todo = [p for p in imgs if a.overwrite or not json_path_for(p).exists()]
    n_skip = len(imgs) - len(todo)
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(imgs)} images, {len(todo)} to label ({n_skip} already have JSON - skipped)")
    prev_dir = ensure_dir(ROOT / "outputs" / "autolabel_preview") if a.preview else None
    t0 = time.time()
    board = load_board(a.images) if a.board else None
    bmask = None
    for i, p in enumerate(todo, 1):
        pil = Image.open(p).convert("RGB")
        W, H = pil.size
        area = W * H
        if board is not None:
            if bmask is None or bmask.shape != (H, W):
                bmask = board_mask(board, H, W, margin=a.board_margin)
                mmask = marker_mask(board, H, W)
                x0, y0, x1, y1 = crop_box(bmask)
            # 판 부분만 잘라서 넣으면 같은 물체가 모델 입력에서 더 크게 보여 마스크가 정밀해짐
            dets = backend.detect(pil.crop((x0, y0, x1, y1)), prompts, a.score)
            for d in dets:
                full = np.zeros((H, W), bool)
                full[y0:y1, x0:x1] = d["mask"]
                d["mask"] = full
            # 마스크 중심이 (넓힌) 판 영역 안에 있고, 판 모서리 마커 자리가 아닌 것만 남김
            keep = []
            for d in dets:
                ys, xs = np.nonzero(d["mask"])
                if not len(xs) or not bmask[int(ys.mean()), int(xs.mean())]:
                    continue
                # 마커 자체는 거의 전부 마커 자리 안. 마커 옆에 붙은 물체(50% 정도 겹침)는 살림
                if np.logical_and(d["mask"], mmask).sum() > 0.8 * len(xs):
                    continue
                keep.append(d)
            dets = keep
        else:
            dets = backend.detect(pil, prompts, a.score)
        dets = [d for d in dets if a.min_area * area <= d["mask"].sum() <= a.max_area * area]
        dets = mask_nms(dets)
        if a.add_missing and json_path_for(p).exists():
            # 기존 라벨(분류·검수 결과)은 그대로 두고, 기존 물체와 겹치지 않는 새 검출만 뒤에 덧붙임
            data = read_labelme(json_path_for(p))
            old = []
            for s in data["shapes"]:
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [np.asarray(s["points"], np.int32)], 1)
                old.append(m.astype(bool))
            added = []
            for d in dets:
                ov = max((np.logical_and(d["mask"], m).sum() / max(1, d["mask"].sum()) for m in old), default=0)
                if ov < 0.3:
                    poly = mask_to_polygon(d["mask"])
                    if poly:
                        added.append({"label": d["label"], "points": [[round(float(x), 1), round(float(y), 1)]
                                                                       for x, y in poly],
                                      "group_id": None, "shape_type": "polygon", "flags": {},
                                      "description": f"auto:{a.backend} '{d['prompt']}' score={d['score']:.2f} added"})
                        old.append(d["mask"])
            data["shapes"] += added
            with open(json_path_for(p), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            print(f"[{i}/{len(todo)}] {p.name}: 기존 {len(data['shapes']) - len(added)}개 + 새로 찾은 {len(added)}개 "
                  f"({' '.join(s['label'] for s in added)})")
            continue
        shapes = []
        for d in dets:
            poly = mask_to_polygon(d["mask"])
            if poly:
                shapes.append({"label": d["label"], "points": poly, "score": d["score"],
                               "source": f"auto:{a.backend} '{d['prompt']}'"})
        write_labelme(p, shapes, H, W, extra={"auto_backend": a.backend, "reviewed": False})
        if prev_dir:
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(Path(prev_dir) / p.name), cv2.resize(draw_shapes(img, shapes, names), (W // 2, H // 2)))
        el = time.time() - t0
        print(f"[{i}/{len(todo)}] {p.name}: {len(shapes)} objects  "
              f"({' '.join(sorted(s['label'] for s in shapes))})  {el / i:.1f} s/img")
    print("done. 다음: X-AnyLabeling(또는 labelme)으로 data/images 를 열어 검수하세요 (README 2단계).")


if __name__ == "__main__":
    main()
