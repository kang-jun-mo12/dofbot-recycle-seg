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
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dofbot_seg.common import (ROOT, draw_shapes, ensure_dir, json_path_for, list_images, load_classes,  # noqa: E402
                               mask_nms, mask_to_polygon, write_labelme)


def prompt_table(classes):
    """[(class_name, prompt), ...]"""
    return [(c["name"], p) for c in classes for p in c["prompts"]]


# ======================= SAM 3 =======================
class Sam3Backend:
    def __init__(self, model_id, device, dtype):
        try:
            from transformers import Sam3Model, Sam3Processor
        except ImportError as e:
            raise SystemExit("transformers에 SAM 3가 없습니다. `pip install -U transformers` 후 다시 실행하세요.\n" + str(e))
        print(f"loading {model_id} ...")
        try:
            self.model = Sam3Model.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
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
    ap.add_argument("--sam3-model", default="facebook/sam3")
    ap.add_argument("--dino-model", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--sam2-model", default="facebook/sam2.1-hiera-large")
    a = ap.parse_args()

    classes = load_classes()
    prompts = prompt_table(classes)
    names = [c["name"] for c in classes]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cpu":
        print("경고: GPU(CUDA)가 안 보입니다. 매우 느립니다. setup 스크립트로 CUDA판 PyTorch를 설치했는지 확인하세요.")
    backend = (Sam3Backend(a.sam3_model, device, dtype) if a.backend == "sam3"
               else DinoSam2Backend(a.dino_model, a.sam2_model, device, dtype))

    imgs = list_images(a.images)
    todo = [p for p in imgs if a.overwrite or not json_path_for(p).exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(imgs)} images, {len(todo)} to label ({len(imgs) - len(todo)} already have JSON - skipped)")
    prev_dir = ensure_dir(ROOT / "outputs" / "autolabel_preview") if a.preview else None
    t0 = time.time()
    for i, p in enumerate(todo, 1):
        pil = Image.open(p).convert("RGB")
        W, H = pil.size
        dets = backend.detect(pil, prompts, a.score)
        area = W * H
        dets = [d for d in dets if a.min_area * area <= d["mask"].sum() <= a.max_area * area]
        dets = mask_nms(dets)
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
