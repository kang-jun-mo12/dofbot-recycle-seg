# DOFBOT 분리수거 물체 분할 (YOLO-seg)

DOFBOT 로봇팔 분리수거 과제용 물체 인식 모델을 만드는 저장소입니다.
항공 카메라로 찍은 사진에 **자동 라벨링(SAM 3) → 사람 검수 → YOLO11-seg 학습**까지 이 저장소 하나로 진행합니다.
사진 300장(`data/images`)이 함께 들어 있어서, 받자마자 시작할 수 있습니다.

```
0. 설치          setup_windows.ps1 / setup_linux.sh
1. 자동 라벨링   scripts/01_autolabel.py      SAM 3 (또는 Grounding DINO + SAM 2.1 Large)
2. 검수          X-AnyLabeling 또는 labelme   + scripts/02_check_labels.py
3. 데이터셋      scripts/03_build_dataset.py  LabelMe JSON → YOLO-seg, train/val 나누기
4. 학습          scripts/04_train.py          YOLO11-seg
5. 예측·초벌     scripts/05_predict.py        결과 확인 / 새 사진에 초벌 라벨
```

## 클래스 (9개: 일반 종류 + 자세)

상품 이름이 아니라 **종류 + 자세**로 나눴습니다. 다른 팀 물건(Test 2)에도 통하도록 하기 위해서입니다.
번호는 YOLO 클래스 번호입니다. 설정 파일은 `configs/classes.yaml`입니다.

| 번호 | 클래스 | 뜻 | 놓을 색종이 | 우리 물건 예 |
|---|---|---|---|---|
| 0 | `paper_ball` | 종이공 | 파랑 | 구긴 종이 |
| 1 | `carton_standing` | 종이팩 세움 | 파랑 | 피크닉 |
| 2 | `carton_lying` | 종이팩 누움 | 파랑 | 피크닉 |
| 3 | `snack_bag` | 과자봉지 (앞/뒤 구분 없음) | 초록 | 초코파이 |
| 4 | `vinyl_bundle` | 묶은 비닐 | 초록 | 비닐 |
| 5 | `bottle_standing` | 플라스틱병 세움 | 빨강 | 야쿠르트 |
| 6 | `bottle_lying` | 플라스틱병 누움 | 빨강 | 야쿠르트 |
| 7 | `cup_standing` | 플라스틱컵 세움 | 빨강 | 요플레 |
| 8 | `cup_lying` | 플라스틱컵 누움 | 빨강 | 요플레 |

## 데이터

- `data/images/`: 사진 300장, 2592×1944 JPEG(카메라 원본, 재압축 없음). 2026-11-27 촬영.
- 카메라: OV5647, 로봇 옆에 고정, 검은 판을 비스듬히 위에서 내려다봄(어안 렌즈).
- 판 네 모서리에 ArUco 마커(4X4, 12·13·19·21번)가 있고, 색종이 3장(파랑·빨강·초록)이 놓여 있습니다.
- 라벨(JSON)은 아직 없습니다. 1단계에서 만들어집니다.

---

## 0. 설치 (RTX 5070 Ti 기준)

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

확인 결과에 `GPU: NVIDIA GeForce RTX 5070 Ti (sm_120)`과 `GPU 연산 시험: OK`가 나오면 됩니다.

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
python scripts/01_autolabel.py --limit 10 --preview   # 먼저 10장만 시험
python scripts/01_autolabel.py                        # 전체 (SAM 3)
```

- 결과는 사진 옆에 같은 이름의 JSON(LabelMe / X-AnyLabeling 형식)으로 생깁니다.
- `--preview`를 주면 `outputs/autolabel_preview/`에 확인용 그림이 저장됩니다.
- 기본은 SAM 3입니다. 비교해 보고 싶거나 SAM 3가 안 될 때는 `--backend dino_sam2`를 씁니다. Grounding DINO로 박스를 찾고 SAM 2.1 Large로 자르며, 승인이 필요 없습니다.
- 이미 JSON이 있는 사진은 건너뜁니다. 검수한 라벨을 보호하려는 것이고, 다시 만들려면 `--overwrite`를 줍니다.
- 놓치는 물체가 많으면 `--score 0.3`처럼 점수 기준을 낮춥니다.
- 클래스가 자주 틀리면 `configs/classes.yaml`의 `prompts` 영어 문장을 고친 뒤 다시 돌립니다.

자동 라벨은 **초벌**입니다. 특히 세움/누움 자세는 자주 틀리니 2단계에서 꼭 확인하세요.

## 2. 검수 (사람)

**추천: X-AnyLabeling** (SAM 클릭으로 마스크를 고칠 수 있음)
1. https://github.com/CVHub520/X-AnyLabeling/releases 에서 GPU판을 받습니다.
2. 열기 → 폴더 → `data/images`를 열면 JSON 라벨이 함께 뜹니다.
3. 라벨 목록은 `configs/labels.txt`의 9개 이름만 씁니다.

**대안: labelme** (pip로 바로 설치)

```powershell
pip install labelme
labelme data/images --labels configs/labels.txt --nodata --autosave
```

**사진마다 확인할 것**
1. **빠진 물체**가 없는가: 사진에 보이는 우리 종류의 물체는 판 밖(옆 책상 등)에 있어도 **모두** 라벨합니다. 라벨이 없으면 YOLO가 "물체 아님"으로 배웁니다.
2. **합쳐진 물체**가 없는가: 붙어 있는 두 물체는 반드시 따로 나눕니다.
3. **물체 일부만** 잡히지 않았는가: 종이팩 윗면만 잡히는 경우 등을 봅니다.
4. **클래스와 자세**가 맞는가: 세움/누움을 확인합니다.
5. 물체가 아닌 것(색종이, 마커, 테이프, 손)은 라벨을 지웁니다.

**검수 상태 점검**

```powershell
python scripts/02_check_labels.py            # 클래스별 개수, 오타, 라벨 없는 사진
python scripts/02_check_labels.py --preview  # outputs/label_preview/ 에 라벨 그림
```

## 3. 데이터셋 만들기

```powershell
python scripts/03_build_dataset.py          # val 15%, 결과: datasets/dofbot_seg/
```

JSON이 있는 사진만 들어갑니다. 실행할 때마다 `datasets/`를 새로 만들고, 원본 `data/images`는 건드리지 않습니다.

## 4. 학습

```powershell
python scripts/04_train.py                          # yolo11s-seg, 입력 1280, 150 epoch
python scripts/04_train.py --model yolo11m-seg.pt   # 더 크고 정확하게
python scripts/04_train.py --model yolo11n-seg.pt --name nano   # 노트북 CPU에서 돌릴 작은 모델
```

- 결과 모델은 `runs/segment/<name>/weights/best.pt`이고, 끝에 val mask mAP가 출력됩니다.
- 5070 Ti(16 GB) 기준 `--batch 8`입니다. 메모리 부족 오류가 나면 4로 줄입니다.

## 5. 예측 / 새 사진 초벌 라벨

```powershell
# 결과 확인 (outputs/predict/ 에 그림)
python scripts/05_predict.py --model runs/segment/dofbot_seg/weights/best.pt --images data/images --vis
# 새로 찍은 사진 폴더에 초벌 라벨 → 2단계처럼 검수 → 3·4단계로 다시 학습
python scripts/05_predict.py --model runs/segment/dofbot_seg/weights/best.pt --images data/new --prelabel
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
| `CUDA out of memory` | 학습: `--batch 4`. 라벨링: 사진은 한 장씩 처리하니 다른 GPU 프로그램 종료 |
| 너무 많이/적게 잡힘 | `--score` 조절, `--min-area` / `--max-area` 조절, `configs/classes.yaml` 문장 수정 |

## 폴더 구조

```
configs/classes.yaml    클래스·색종이·자동 라벨 문장
configs/labels.txt      검수 도구용 클래스 목록
data/images/            사진 300장 (+ 라벨 JSON이 여기 생김)
dofbot_seg/common.py    공용 함수 (JSON 읽기/쓰기, 마스크→다각형, NMS, 그림)
scripts/00~05_*.py      단계별 실행 파일
datasets/ runs/ outputs/  실행하면 생기는 폴더 (git에 안 올라감)
```
