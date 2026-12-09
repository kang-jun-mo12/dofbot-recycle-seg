# DOFBOT 분리수거 물체 분할 (YOLO-seg)

DOFBOT 로봇팔 분리수거 과제용 물체 인식 모델을 만드는 저장소입니다.
항공 카메라로 찍은 사진에 **자동 라벨링(SAM 3) → 사람 검수 → YOLO11-seg 학습**까지 이 저장소 하나로 진행합니다.
사진 300장(`data/images`)이 함께 들어 있어서, 받자마자 시작할 수 있습니다.

```
0. 설치          setup_windows.ps1 / setup_linux.sh
1. 자동 라벨링   scripts/01_autolabel.py      SAM 3로 판 위 물체 영역(마스크) 찾기
   클래스 분류   scripts/01b_make_sheets.py   물체별 확인 시트 → Claude가 클래스 판단
                 scripts/01c_apply_labels.py  판단 결과(outputs/claude_labels.csv)를 JSON에 적용
2. 검수          X-AnyLabeling 또는 labelme   + scripts/02_check_labels.py
   라벨 점검     scripts/02b_audit_labels.py  학습한 모델로 의심 라벨·모델 약점 찾기 (선택)
3. 데이터셋      scripts/03_build_dataset.py  LabelMe JSON → YOLO-seg, train/val/test = 8:1:1
   합성(선택)    scripts/03b_synthesize.py    빈 판에 물체 잘라 붙이기 + 조명 바꾸기 → train에 추가
   판 자르기     scripts/03c_crop_board.py    판 영역만 잘라 새 데이터셋 (선택, 비교 실험용)
4. 학습          scripts/04_train.py          YOLO11-seg, 끝나면 val·test 평가
5. 예측·초벌     scripts/05_predict.py        결과 확인 / 새 사진에 초벌 라벨
```

**학습된 최종 모델이 들어 있습니다: `models/dofbot_seg.pt`** (아래 [최종 모델](#최종-모델)).
학습 없이 바로 예측하려면 설치 후 `python scripts/05_predict.py --images <사진 폴더> --vis`.

## 바로 학습하기 (라벨 완료 상태)

300장 라벨(1~2단계)은 **이미 끝나 있습니다** (`data/images/*.json`, 사진마다 6종 하나씩 확인됨).
합성 사진 750장도 **이미 들어 있습니다** (`data/synth/images/`, 사진 + 라벨 JSON, 아래 8:1:1 나누기의 val·test 사진은 재료에서 뺌).
다른 PC에서는 설치 후 아래 2줄이면 최종 모델과 같은 설정으로 학습까지 갑니다. SAM 3·Hugging Face 로그인은 필요 없습니다.

```powershell
git clone https://github.com/kang-jun-mo12/dofbot-recycle-seg.git
cd dofbot-recycle-seg
powershell -ExecutionPolicy Bypass -File setup_windows.ps1      # 0. 설치 (CUDA 12.8 PyTorch)
.\.venv\Scripts\Activate.ps1

python scripts/03_build_dataset.py --synth data/synth/images    # 실제 240 + 합성 750 → train 990 / val 30 / test 30 (실제)
python scripts/04_train.py --imgsz 1536 --name full1536         # 최종 모델 설정: yolo11s-seg, 입력 1536, batch 자동
```

- RTX 5060 Laptop(8 GB)에서 입력 1536은 batch 3, epoch당 약 80초, 57 epoch(조기 종료)에 약 1시간 20분 걸렸습니다.
  GPU 메모리가 적으면 기본값(`python scripts/04_train.py`, 입력 960)으로 학습합니다.

- RTX 5060 Laptop(8 GB) 등 RTX 20 이상은 AMP(혼합 정밀도)가 켜지고, batch는 GPU 메모리 70%에 맞춰 자동으로 정해집니다.
- 합성 사진을 새로 만들거나 장수를 바꾸려면 `03b_synthesize.py`를 다시 돌립니다(아래 3-b, 기존 것을 지우고 새로 만듦).
- 합성 효과를 비교하려면 합성 없이(`python scripts/03_build_dataset.py`만) 한 번, 합성 넣고 한 번 학습해 val 점수를 봅니다.

## 클래스 (11개: 일반 종류 + 자세/면)

상품 이름이 아니라 **종류 + 자세**로 나눴습니다. 다른 팀 물건(Test 2)에도 통하도록 하기 위해서입니다.
과자봉지는 자세 대신 **앞/뒤 면**으로 나눕니다.
번호는 YOLO 클래스 번호입니다. 설정 파일은 `configs/classes.yaml`입니다.

| 번호 | 클래스 | 뜻 | 놓을 색종이 | 우리 물건 예 |
|---|---|---|---|---|
| 0 | `paper_ball` | 종이공 | 파랑 | 구긴 종이 |
| 1 | `carton_standing` | 종이팩 세움 | 파랑 | 피크닉 |
| 2 | `carton_lying` | 종이팩 누움 | 파랑 | 피크닉 |
| 3 | `snack_bag_front` | 과자봉지 앞면 (빨간 바탕에 흰 글씨) | 초록 | 초코파이 |
| 4 | `snack_bag_back` | 과자봉지 뒷면 (베이지·빨강 반반) | 초록 | 초코파이 |
| 5 | `vinyl_bundle` | 묶은 비닐 | 초록 | 비닐 |
| 6 | `bottle_standing` | 플라스틱병 세움 | 빨강 | 야쿠르트 |
| 7 | `bottle_lying` | 플라스틱병 누움 | 빨강 | 야쿠르트 |
| 8 | `cup_standing` | 플라스틱컵 세움 (입구가 위) | 빨강 | 요플레 |
| 9 | `cup_lying` | 플라스틱컵 누움 | 빨강 | 요플레 |
| 10 | `cup_upside_down` | 플라스틱컵 거꾸로 세움 (입구가 아래) | 빨강 | 요플레 |

세움/누움 판단 기준(어안 렌즈라 서 있어도 기울어 보이는 문제 등)은 [docs/classification_guide.md](docs/classification_guide.md)에 정리돼 있습니다.

## 데이터

- `data/images/`: 사진 300장, 2592×1944 JPEG(카메라 원본, 재압축 없음). 2026-11-27 촬영.
- 카메라: OV5647, 로봇 옆에 고정, 검은 판을 비스듬히 위에서 내려다봄(어안 렌즈).
- 판 네 모서리에 ArUco 마커(4X4, 12·13·19·21번)가 있고, 색종이 3장(파랑·빨강·초록)이 놓여 있습니다.
- 라벨: `data/images/*.json` (LabelMe 형식, 300장 완료). SAM 3로 영역을 찾고 Claude가 클래스를 정한 뒤,
  사람이 정한 자세 규칙(`docs/classification_guide.md`)으로 전부 다시 확인했습니다.
  - 판 위 물체만 라벨 (판 밖은 학습·예측 때 회색으로 가림). 사진마다 6종이 하나씩 있음.
  - 클래스별 물체 수: 종이공·비닐 300, 종이팩 세움 166 / 누움 134, 과자봉지 앞 179 / 뒤 121,
    병 세움 176 / 누움 124, 컵 세움 123 / 누움 131 / 거꾸로 46
  - 거꾸로 선 종이팩·병은 `_standing`으로 셈 (사람이 정함).
- 판 위치: `configs/board.json` (마커로 구한 판 다각형, 카메라·판·색종이 3장은 늘 같은 자리에 고정).
- `data/images_20261207/`: 2026-12-07 추가 사진 313장 (**라벨 없음**). 판 가장자리의 세운/누운 피크닉 위주.
  가장자리에 세운 종이팩을 `carton_lying`으로 잘못 보는 문제를 고치기 위한 것. 설명과 학습에서 뺄 21장 목록은
  [data/images_20261207/README.md](data/images_20261207/README.md). 스크립트에는 `--images data/images_20261207`로 줍니다.

## 최종 모델

`models/dofbot_seg.pt`: yolo11s-seg, **사진 전체를 입력 1536으로**(판 밖은 회색으로 가림), 실제 240장 + 합성 750장으로 학습.
평가 결과와 비교 실험은 `models/dofbot_seg.json`에 있습니다.

| | val (실제 30장) | test (실제 30장) |
|---|---|---|
| mask mAP50-95 | 0.964 | 0.924 |
| mask mAP50 | 0.983 | 0.962 |
| 물체별 클래스 정답 (신뢰도 0.25 이상) | 177 / 180 | 177 / 180 |

- test에서 클래스가 틀린 것은 1개(`220809`, 판 가장자리의 누운 컵 → 세운 컵)입니다.
  나머지 2개는 클래스는 맞혔지만, 라벨이 컵 일부만 감싸고 있어 마스크 겹침이 낮게 나온 것입니다.
- val에서 틀린 것: 거꾸로 선 병(`222025`·`222031`)을 `bottle_lying`으로 봄(train에 같은 경우가 1개뿐),
  누운 컵 하나에 `vinyl_bundle` 예측이 겹쳐 나옴.
- test 점수가 가장 낮은 클래스는 `cup_upside_down`(mask mAP50-95 0.47)입니다. 다만 클래스는 다 맞혔고,
  점수가 낮은 이유는 라벨 마스크가 컵 일부만 감싼 탓이 큽니다(아래 2-b 라벨 점검으로 확인 가능).

**사용법 (로봇 쪽 코드)**: 원본 사진을 `dofbot_seg.board.mask_outside()`로 가린 뒤 넣고, 학습 크기(1536)로 예측합니다.
좌표는 원본 사진 그대로입니다.

```python
from ultralytics import YOLO
from dofbot_seg.board import load_board, mask_outside
model, board = YOLO("models/dofbot_seg.pt"), load_board()
r = model.predict(mask_outside(img_bgr, board), imgsz=1536, conf=0.35, retina_masks=True)[0]
for cls, conf, poly in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.masks.xy):
    print(model.names[int(cls)], conf, poly)          # poly: 원본 사진 좌표 다각형
```

**고른 과정** (같은 val·test로 비교):

| 방법 | test 물체 정답 | test mask mAP50-95 | 결과 |
|---|---|---|---|
| 전체 사진, 입력 1536 | **177 / 180** | 0.924 | **채택** |
| 판만 잘라 입력 1280 (`03c_crop_board.py`, `05_predict.py --crop`) | 175 / 180 | 0.922 | 맞닿은 종이공·컵을 한 덩어리로 묶음 |
| 전체 1536 + 약점 합성 500장 더 (`data/synth_hard`) | 174 / 180 | 0.924 | val도 176/180, 더 낫지 않음 |

### 라벨 고친 모델 (`models/dofbot_seg_labelfix.pt`)

위 `label_partial` 8개(컵 몸통만 감싸고 네모 테두리가 빠진 라벨)를 테두리까지 포함하도록 고친 뒤(2-b 참고),
합성 750장을 같은 seed로 다시 만들고 **같은 설정(yolo11s-seg, 1536)으로 다시 학습한 모델**입니다. 평가는 `models/dofbot_seg_labelfix.json`.

| | val | test |
|---|---|---|
| mask mAP50-95 | 0.963 | 0.987 |
| mask mAP50 | 0.981 | 0.996 |

- 점수는 **고친 라벨 기준**이라 위 표(옛 라벨 기준)와 바로 비교할 수 없습니다. 고친 test 라벨 5개는
  `dofbot_seg.pt`의 마스크를 일부 써서 만들었으므로 test 점수가 약간 후하게 나올 수 있습니다.
- `dofbot_seg.pt`를 고친 라벨로 다시 채점하는 비교는 아직 하지 않아, `05_predict.py`의 기본 모델은 그대로 `dofbot_seg.pt`입니다.
  이 모델을 쓰려면 `--model models/dofbot_seg_labelfix.pt`.

---

## 0. 설치 (RTX 50 시리즈 기준: 5060 Laptop, 5070 Ti 등)

준비물: Python 3.10~3.12, 최신 NVIDIA 드라이버, git

```powershell
git clone https://github.com/kang-jun-mo12/dofbot-recycle-seg.git
cd dofbot-recycle-seg
powershell -ExecutionPolicy Bypass -File setup_windows.ps1
```

Linux라면 `bash setup_linux.sh`를 실행합니다.

설치 스크립트가 하는 일은 다음과 같습니다.
- `.venv` 가상환경을 만듭니다.
- **CUDA 12.8 빌드 PyTorch**를 설치합니다. RTX 50 시리즈(Blackwell)는 이 빌드가 필요합니다.
- 나머지 패키지를 설치하고 `scripts/00_check_env.py`로 확인합니다.

확인 결과에 `GPU: NVIDIA GeForce RTX 50xx ... (sm_120)`과 `GPU 연산 시험: OK`가 나오면 됩니다.

**SAM 3: Hugging Face 로그인만 하면 됩니다.**
`facebook/sam3` 접근은 2026-11-27에 **승인 완료**됐습니다(승인받은 Hugging Face 계정으로 로그인해야 함).
1. `huggingface.co/settings/tokens`에서 **Read 토큰**을 만듭니다.
2. 아래 명령을 실행하고 토큰을 붙여넣습니다.
   ```powershell
   .\.venv\Scripts\hf.exe auth login
   ```
3. `python scripts/00_check_env.py`에 `SAM 3 접근: 가능`이 나오면 준비가 끝난 것입니다.
   다른 계정으로 로그인했다면 그 계정은 승인이 안 돼 있어 `불가`로 나옵니다.

이후 명령은 모두 가상환경 Python으로 실행합니다. 먼저 `.\.venv\Scripts\Activate.ps1`을 해 두면 `python`만 써도 됩니다.

## 1. 자동 라벨링 (초벌)

```powershell
python scripts/01_autolabel.py --board --limit 10 --preview   # 먼저 10장만 시험
python scripts/01_autolabel.py --board                        # 전체 (SAM 3, 판 위 물체만)
python scripts/01_autolabel.py --board --add-missing --only 20261127_220849.jpg   # 놓친 물체만 덧붙이기
```

- `--board`: 판 네 모서리 ArUco 마커(12·13·19·21번)로 판 영역을 구해(`configs/board.json`, 처음 한 번 자동 생성)
  판 위 물체만 라벨합니다. 판 부분만 잘라서 SAM 3에 넣어 마스크도 더 정밀해지고, 마커 자리에 잡힌 것은 버립니다.
- `--add-missing`: 이미 분류·검수한 라벨은 그대로 두고, 기존 물체와 안 겹치는 새 검출만 뒤에 덧붙입니다.
- GTX 1650처럼 bf16이 없는 GPU는 자동으로 `mixed`(큰 부분만 fp16) 정밀도를 씁니다. 전부 fp16이면 마스크가 비어 버립니다.
- 결과는 사진 옆에 같은 이름의 JSON(LabelMe / X-AnyLabeling 형식)으로 생깁니다.
- `--preview`를 주면 `outputs/autolabel_preview/`에 확인용 그림이 저장됩니다.
- 기본은 SAM 3입니다. 비교해 보고 싶거나 SAM 3가 안 될 때는 `--backend dino_sam2`를 씁니다. Grounding DINO로 박스를 찾고 SAM 2.1 Large로 자르며, 승인이 필요 없습니다.
- 이미 JSON이 있는 사진은 건너뜁니다. 검수한 라벨을 보호하려는 것이고, 다시 만들려면 `--overwrite`를 줍니다.
- 놓치는 물체가 많으면 `--score 0.3`처럼 점수 기준을 낮춥니다.
- 클래스가 자주 틀리면 `configs/classes.yaml`의 `prompts` 영어 문장을 고친 뒤 다시 돌립니다.

SAM 3는 물체 **영역**은 잘 찾지만 **클래스(특히 세움/누움)는 거의 못 맞힙니다.** 그래서 클래스는 따로 정합니다.

### 1-b. 클래스 분류 (Claude)

```powershell
python scripts/01b_make_sheets.py --skip-done     # 아직 분류 안 된 사진의 확인 시트 → outputs/sheets/
# Claude가 시트를 보고 docs/classification_guide.md 기준으로 outputs/claude_labels.csv 를 채움
python scripts/01c_apply_labels.py --preview      # CSV를 JSON에 적용 → outputs/label_preview/
python scripts/02_check_labels.py --one-each      # 사진마다 물체 종류가 하나씩인지 검사
```

- 시트 한 장 = 사진 한 장: 위는 판 전체 + 물체 번호, 아래는 물체별 확대 조각.
- CSV 한 줄 = `사진,번호,클래스,메모`. 클래스가 `none`이면 그 물체를 지웁니다(마커·손 등).
  메모가 `check`/`bad_mask`로 시작하면 JSON에 검수 표시(`flags.check`)가 붙습니다.
- 같은 물체가 두 조각으로 잡히면(컵 몸통/테두리 등) 둘 다 같은 클래스로 적으면 됩니다.
  `01c`가 서로 붙어 있는 같은 종류 조각을 하나로 합칩니다. 한 번 적용한 사진은 번호가 바뀌므로 다시 적용하지 않습니다.
- `--one-each`에서 어떤 종류가 빠진 사진은 `01_autolabel.py --board --add-missing --score 0.3 --only <사진들>`로
  다시 찾고(기존 라벨 유지, 새 물체는 번호 뒤에 붙음), 새 번호만 CSV에 추가합니다.
- 판단 기준(어안 렌즈라 서 있어도 기울어 보임 등)은 [docs/classification_guide.md](docs/classification_guide.md).
  사람이 고쳐 준 사례를 계속 추가합니다.

## 2. 검수 (사람)

**추천: X-AnyLabeling** (SAM 클릭으로 마스크를 고칠 수 있음)
1. https://github.com/CVHub520/X-AnyLabeling/releases 에서 GPU판을 받습니다.
2. 열기 → 폴더 → `data/images`를 열면 JSON 라벨이 함께 뜹니다.
3. 라벨 목록은 `configs/labels.txt`의 11개 이름만 씁니다.

**대안: labelme** (pip로 바로 설치)

```powershell
pip install labelme
labelme data/images --labels configs/labels.txt --nodata --autosave
```

**사진마다 확인할 것**
1. **빠진 물체**가 없는가: **판 위** 물체는 모두 라벨합니다. 판 밖(옆 책상 등)은 라벨하지 않습니다.
   대신 3단계에서 판 밖을 회색으로 가려서 학습하므로, YOLO가 "판 밖의 컵 = 물체 아님"으로 잘못 배우지 않습니다.
2. **합쳐진 물체**가 없는가: 붙어 있는 두 물체는 반드시 따로 나눕니다.
3. **물체 일부만** 잡히지 않았는가: 종이팩 윗면만 잡히는 경우 등을 봅니다.
4. **클래스와 자세**가 맞는가: 세움/누움을 확인합니다.
5. 물체가 아닌 것(색종이, 마커, 테이프, 손)은 라벨을 지웁니다.

**검수 상태 점검**

```powershell
python scripts/02_check_labels.py            # 클래스별 개수, 오타, 라벨 없는 사진
python scripts/02_check_labels.py --preview  # outputs/label_preview/ 에 라벨 그림
```

### 2-b. 학습한 모델로 라벨 점검 (선택)

```powershell
python scripts/02b_audit_labels.py --model models/dofbot_seg.pt    # 300장, RTX 5060 Laptop 약 15분
```

라벨마다 모델 예측과 마스크를 비교해 `outputs/label_audit.csv`에 의심 목록을 만듭니다.
- `label_partial`: 예측이 라벨을 감싸고 더 큼 → **라벨이 물체 일부만 감쌈** (SAM 부분 마스크). X-AnyLabeling에서 고칩니다.
- `pred_split`: 라벨이 예측을 감싸고 더 큼 → 라벨은 맞고 **모델이 물체를 쪼갬** (모델 약점).
- `class`: 클래스가 다름 → 사람이 판단합니다. 사람이 정한 규칙(예: 거꾸로 선 병 = `bottle_standing`)이면 모델이 틀린 것입니다.
- `missed`: 예측이 없음.

2026-11-30 점검 결과 의심 라벨 17개(전부 컵·병): `label_partial` 8, `pred_split` 6, `class` 3.
`label_partial` 8개(`data/synth_hard/skip_pieces.txt`에 그대로 있음)는 **2026-11-30에 고쳤습니다**(테두리까지 포함, 라벨 JSON `description`에 `fixed:` 표시):
`220759`#5, `220842`#5, `221056`#4, `221236`#4, `223554`#3, `223609`#4, `223613`#5, `223749`#5.
`outputs/label_audit_skip.txt`(label_partial)와 `label_audit_hard.txt`(나머지)는 3-b 합성의 `--skip-pieces`, `--boost-pieces`에 씁니다.

## 3. 데이터셋 만들기

```powershell
python scripts/03_build_dataset.py          # train/val/test = 8:1:1, 결과: datasets/dofbot_seg/
```

JSON이 있는 사진만 들어갑니다. 실행할 때마다 `datasets/`를 새로 만들고, 원본 `data/images`는 건드리지 않습니다.

- **판 밖 가리기(기본)**: 판 밖을 회색(114)으로 칠해 넣습니다. 예측(`05_predict.py`)도 기본으로 똑같이 가립니다.
  로봇 쪽 코드에서 이 모델을 쓸 때도 `dofbot_seg.board.mask_outside()`로 똑같이 가린 뒤 넣어야 합니다.
  좌표는 원본 사진 그대로입니다. 판 밖 물체까지 라벨했다면 `--no-mask`.
- **묶음 나누기(기본 `--group 10`)**: 연속 촬영이라 이웃 사진이 거의 같아서, 10장씩 묶어 묶음 단위로 train/val을 나눕니다.
  사진 단위로 섞으면 val 점수가 실제보다 높게 나옵니다.
- **8:1:1 나누기(기본 `--val 0.1 --test 0.1`)**: val은 학습 중 최고 모델 고르기·조기 종료에, test는 마지막 평가에만 씁니다.
- **클래스 고르게(기본)**: `--seed`를 안 주면 묶음 조합을 모두 따져, 모든 클래스가 val·test에 각각 목표(10%)에 가장 가깝게
  들어가는 나누기를 고릅니다. 지금 데이터는 val·test 각 30장, 모든 클래스가 9~15%씩 들어갑니다(거꾸로 컵 val 6 / test 7).
  자세별 사진이 몇 구간에 몰려 있어서, 아무렇게나 나누면 val에 거꾸로 컵이 1개뿐일 수 있습니다.
- `--synth`에는 합성 폴더를 여러 개 줄 수 있습니다. 폴더마다 `meta.json`을 보고 val·test 사진이 재료로 안 쓰였는지 확인합니다.

## 3-b. 합성 데이터로 늘리기 (선택)

카메라·판·색종이 3장이 항상 같은 자리에 고정이라는 점을 이용해, 실제 사진에서 잘라 낸 물체를
빈 판 위에 다시 붙여 사진을 늘립니다.

```powershell
python scripts/03_build_dataset.py                              # 먼저 실제 사진으로 (val 목록 생성)
python scripts/03b_synthesize.py                                # 합성 750장 -> data/synth/images/
python scripts/03_build_dataset.py --synth data/synth/images    # 합성 사진을 train에만 추가
```

- 빈 판 배경은 실제 사진들에서 물체 자리를 뺀 픽셀별 중앙값입니다(`data/synth/background.png`, 처음 한 번).
- 한 장에 6종을 하나씩 놓고, 자세 클래스는 종류 안에서 고르게 뽑습니다. 그래서 적은 클래스(거꾸로 컵 등)도 자주 나옵니다.
- 조명: 색온도, 밝기·대비·감마, 한쪽이 밝은 명암, 스포트라이트·그늘, 물체 그림자, 노이즈, 흐림, JPEG 화질을 바꿉니다.
- 어안 렌즈라 서 있는 물체는 자리에 따라 기울어 보이는 방향이 다릅니다. 그래서 서 있는/거꾸로 선 물체는
  돌리지 않고 원래 자리 근처(150px)로만 옮깁니다. 누운 물체는 ±30°, 납작한 물체는 마음대로 돌려 색종이 근처에 놓습니다.
- 물체끼리, 그리고 판 모서리 마커와는 겹치지 않게 놓습니다.
- 재료는 train 실제 사진에서만 가져옵니다. val·test 사진의 물체는 쓰지 않아서 val·test 점수는 그대로 믿을 수 있습니다.
  나누기가 바뀌면 합성도 다시 만들어야 합니다(`03_build_dataset.py`가 확인하고 멈춤).
- `outputs/synth_preview/`에 라벨을 그린 확인 그림이 생깁니다.

**약점 보강 옵션** (안 주면 예전과 똑같이 만듦, 같은 seed → 같은 사진):

| 옵션 | 하는 일 |
|---|---|
| `--touch 0.6` | 사진의 60%는 물체끼리 맞닿게 놓음 (맞닿은 물체를 한 덩어리로 묶는 실수 대비) |
| `--pose-weights cup_upside_down=3,cup_lying=2.5` | 자세 뽑는 가중치 (안 적은 클래스는 1) |
| `--lying-anywhere 0.5` | 누운 물체의 절반은 판 아무 데나(가장자리 포함) 놓음 |
| `--skip-pieces 파일` | 재료에서 뺄 조각 (`사진#물체번호`, 2-b의 `label_audit_skip.txt`) |
| `--boost-pieces 파일` | 더 자주 쓸 조각 (`사진#물체번호 [가중치]`, 기본 가중치 `--boost 4`) |
| `--prefix hard` | 파일 이름 앞부분 (합성 폴더를 여러 개 같이 쓸 때) |

`data/synth_hard/`에는 이렇게 만든 약점 합성 500장의 설정(`meta.json`, `skip_pieces.txt`, `boost_pieces.txt`)만 있습니다.
최종 모델보다 나아지지 않아서(위 [최종 모델](#최종-모델)) 사진은 올리지 않았고, 아래 명령으로 똑같이 다시 만들 수 있습니다.

```powershell
python scripts/03b_synthesize.py --out data/synth_hard/images --prefix hard --n 500 --seed 1 --touch 0.6 `
  --pose-weights "cup_upside_down=3,cup_lying=2.5,cup_standing=1.5,bottle_standing=1.5" --lying-anywhere 0.5 `
  --skip-pieces data/synth_hard/skip_pieces.txt --boost-pieces data/synth_hard/boost_pieces.txt
python scripts/03_build_dataset.py --synth data/synth/images data/synth_hard/images
```

## 3-c. 판만 잘라 학습하기 (선택)

판(+여백)은 원본의 약 1930×1450 부분이라, 판만 잘라 넣으면 같은 입력 크기에서 물체가 더 크게 보입니다.

```powershell
python scripts/03c_crop_board.py                       # datasets/dofbot_seg -> datasets/dofbot_seg_crop
python scripts/04_train.py --data datasets/dofbot_seg_crop/data.yaml --imgsz 1280 --name crop1280
python scripts/05_predict.py --model runs/segment/crop1280/weights/best.pt --crop --vis
```

예측 때도 똑같이 잘라 넣어야 하므로 `--crop`이 필요합니다(결과 좌표는 원본 사진 기준으로 되돌려 줌).
실험해 보니 사진 전체 1536이 조금 더 나았습니다(위 표).

## 4. 학습

```powershell
python scripts/04_train.py                                   # yolo11s-seg, 입력 960, batch 자동, 150 epoch
python scripts/04_train.py --imgsz 1280 --name s1280         # 자세 구분이 약하면 입력을 키움
python scripts/04_train.py --model yolo11m-seg.pt --name m   # 더 크고 정확하게
python scripts/04_train.py --imgsz 640 --batch 4 --name gtx1650   # 4 GB GPU (GTX 1650 등)
```

- 결과 모델은 `runs/segment/<name>/weights/best.pt`이고, 끝에 val·test mask mAP와 **클래스별 점수**가 출력되며
  `runs/segment/<name>/eval.json`에 저장됩니다.
- `--patience 15`(기본): 15 epoch 동안 val 점수가 나아지지 않으면 조기 종료합니다.
- `--batch auto`(기본): GPU 메모리의 70%에 맞는 batch를 ultralytics가 계산합니다. 숫자를 주면 그대로 씁니다.
- `--vram-cap 0.95`(기본): **Windows는 VRAM이 모자라면 오류 없이 시스템 RAM을 빌려 써서 학습이 6~25배 느려집니다.**
  상한을 걸어 두면 대신 메모리 부족 오류가 나고, ultralytics가 첫 epoch에서 batch를 줄여 다시 시도합니다.
- GTX 16 시리즈는 ultralytics가 AMP를 꺼서(fp32) 메모리를 2배쯤 씁니다. 실측(GTX 1650 SUPER 4 GB, yolo11s-seg):
  640 → batch 4, 960 → batch 2, 1280 → batch 1(비추천).
- 예측(`05_predict.py`)은 모델을 학습한 입력 크기를 자동으로 씁니다. 추론 VRAM은 1 GB 미만입니다.

## 5. 예측 / 새 사진 초벌 라벨

```powershell
# 결과 확인 (outputs/predict/ 에 그림). --model 을 안 주면 models/dofbot_seg.pt
python scripts/05_predict.py --images data/images --vis
# 새로 찍은 사진 폴더에 초벌 라벨 → 2단계처럼 검수 → 3·4단계로 다시 학습
python scripts/05_predict.py --images data/new --prelabel
# 직접 학습한 모델
python scripts/05_predict.py --model runs/segment/full1536/weights/best.pt --vis
```

## 사람 작업을 줄이는 순서 (추천)

1. 1단계(SAM 3)로 300장 전체에 초벌 라벨을 붙입니다.
2. 그중 **60~80장만 꼼꼼히 검수**합니다. 나머지 JSON은 다른 폴더로 잠시 옮겨 둡니다.
3. 3·4단계로 첫 YOLO를 학습합니다.
4. 나머지 사진에 5단계 `--prelabel --overwrite`로 YOLO 초벌을 붙이고 **틀린 것만 고칩니다.**
5. 전체로 다시 학습합니다.

## 문제 해결

| 증상 | 해결 |
|---|---|
| `no kernel image is available` / GPU 안 보임 | CUDA 12.8 빌드 PyTorch가 아님. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall` |
| SAM 3 `401` / `gated repo` | `hf auth login`을 안 했거나 승인받지 않은 다른 계정으로 로그인함 → 승인받은 계정의 토큰으로 다시 로그인 (급하면 `--backend dino_sam2`) |
| `Sam3Model` 없음 | `pip install -U transformers` |
| `CUDA out of memory` | 학습: 첫 epoch는 batch를 자동으로 줄여 다시 시도함. 계속 나면 `--batch 4` 또는 `--imgsz 640`. 라벨링: 다른 GPU 프로그램 종료 |
| 학습이 이상하게 느림 (Windows) | VRAM이 넘쳐 시스템 RAM을 쓰는 중. `--vram-cap`을 끄지 말고(기본 0.95), batch를 줄임 |
| 합성 사진 만들 때 `val 목록이 없습니다` | `03_build_dataset.py`를 먼저 실행 (val 사진 물체가 합성 재료에 섞이지 않게) |
| 너무 많이/적게 잡힘 | `--score` 조절, `--min-area` / `--max-area` 조절, `configs/classes.yaml` 문장 수정 |

## 폴더 구조

```
configs/classes.yaml    클래스·색종이·자동 라벨 문장
configs/labels.txt      검수 도구용 클래스 목록
configs/board.json      판 다각형·마커 위치 (카메라 고정)
data/images/            사진 300장 + 라벨 JSON 300개
data/images_20261207/   추가 사진 313장 (라벨 없음, 피크닉 가장자리 보강) + README.md
data/synth/             합성 사진 750장 + 라벨 JSON, 빈 판 배경 (03b가 만듦)
data/synth_hard/        약점 합성 설정 (사진은 03b로 다시 만듦)
models/dofbot_seg.pt    최종 모델 (+ dofbot_seg.json 평가 결과)
models/dofbot_seg_labelfix.pt  라벨 8개 고친 뒤 다시 학습한 모델 (+ .json)
docs/classification_guide.md   세움/누움/거꾸로 판단 기준 (사람이 정한 규칙)
dofbot_seg/common.py    공용 함수 (JSON 읽기/쓰기, 마스크→다각형, NMS, 그림)
dofbot_seg/board.py     판 영역, 판 밖 가리기, 마커 자리
scripts/00~05_*.py      단계별 실행 파일 (02b 라벨 점검, 03c 판 자르기 포함)
datasets/ runs/ outputs/  실행하면 생기는 폴더 (git에 안 올라감)
```
