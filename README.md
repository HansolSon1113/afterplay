# AFTERPLAY

게임 피드백을 AI로 분류하는 서버리스 QA 서비스입니다.
플레이어 피드백(스토어 리뷰 · 커뮤니티 · 인게임 제보)을 받아 **유형 분류 · 키워드 · 요약 · 근거 · 유사 제보 후보**를 만들어 저장하고, 게임 개발팀의 QA · 운영 담당자가 관리 화면에서 조회 · 수정합니다.

- 서비스 주소: https://d9187wwfn0p8v.cloudfront.net (관리 기능은 Cognito 로그인 필요)
- 리전: `ap-northeast-2` (서울)
- 발표 자료: [`presentation/afterplay_final.html`](presentation/afterplay_final.html) (브라우저로 열기)
- 제출 자료: [`docs/제출/`](docs/제출) — 시스템 구성도, AI 품질 평가 결과, 팀원별 수행 실적

---

## 주요 기능

| 기능 | 설명 |
|---|---|
| AI 유형 분류 | `bug_report` · `feature_request` · `praise` · `other` 4유형과 신뢰도. 신뢰도 0.70 미만이면 `needs_review` |
| 키워드 · 요약 · 근거 | 원문에서 그대로 뽑은 추출형 요약과 판단 근거 문장, 핵심 키워드 |
| 유사 제보 후보 | 같은 프로젝트의 기존 제보와 E5 임베딩 코사인 ≥ 0.88이면 후보로 제시 (최종 판단은 관리자) |
| 프로젝트 연동 API | 프로젝트를 등록하면 ID와 API 키 발급, 게임 클라이언트가 `X-Game-Key`로 제보를 직접 전송 |
| 관리 화면 | 대시보드 · 목록/필터 · 상세 수정(낙관적 잠금) · 프로젝트 등록/키 재발급/중지/삭제 |

---

## 아키텍처

```mermaid
flowchart LR
  admin[관리자 브라우저] --> cf[CloudFront + S3<br/>정적 웹]
  admin --> cognito[Cognito<br/>Hosted UI · admin 그룹]
  admin --> apigw[API Gateway REST /prod<br/>Cognito Authorizer]
  game[게임 클라이언트<br/>X-Game-Key] --> apigw
  apigw --> crud[Lambda afterplay-crud<br/>zip · Python]
  apigw --> inf[Lambda afterplay-inference<br/>컨테이너 · 4096MB · CPU]
  crud --> ddb[(DynamoDB<br/>afterplay-feedback · afterplay-games)]
  inf -- "① 접수 저장 (202)" --> ddb
  ddb -- "② Streams (status=submitted)" --> inf
  inf -- "③ 분석 결과 저장" --> ddb
  gh[GitHub] --> cb[CodeBuild] --> ecr[ECR] --> inf
  crud -.-> cw[CloudWatch Logs · 지표]
  inf -.-> cw
```

| AWS 서비스 | 역할 |
|---|---|
| S3 + CloudFront | 프론트엔드 정적 호스팅. S3 퍼블릭 차단 + OAC, HTTPS 강제 |
| Cognito | 관리자 로그인(Hosted UI, Authorization Code + PKCE). `admin` 그룹만 관리 API 통과 |
| API Gateway (REST, `prod`) | 7개 리소스 · 12개 메서드. 관리 경로는 Cognito Authorizer, 게임 제보 경로는 Lambda가 키 검증 + 스로틀 5 rps / burst 10 |
| Lambda `afterplay-crud` | 피드백 목록 · 상세 · 수정, 프로젝트 등록 · 조회 · 수정 · 삭제 · 키 재발급 (zip, 256MB) |
| Lambda `afterplay-inference` | 분석 요청 접수(202)와 DynamoDB Streams로 들어온 건의 실제 분석 (컨테이너 이미지, 4096MB, CPU) |
| DynamoDB | `afterplay-feedback` (GSI `ProjectCreatedAtIndex`, Streams NEW_IMAGE), `afterplay-games` (키는 SHA-256만 저장). 온디맨드 |
| CodeBuild + ECR | `buildspec.yml`로 추론 이미지 빌드 · 푸시. 모델 파일은 빌드 때 받아 sha256 검증 |
| CloudWatch | Lambda 로그(JSON)와 EMF 지표 `AnalysisSuccess` · `AnalysisFailure` · `InferenceLatency` · `LowConfidenceCount` |
| IAM | 함수별 역할 2개, 테이블 · 작업 단위로 제한한 인라인 정책 |

### 비동기 분석 흐름

1. `POST /feedback/analyze` (또는 게임의 `POST /games/{game_id}/feedback`)
2. 추론 Lambda가 입력을 검증 · 개인정보 마스킹 후 `status=submitted`로 저장하고 **202**를 바로 반환
3. DynamoDB Streams가 `submitted` 레코드만 필터링해 같은 추론 Lambda를 호출 → 분석 후 `completed`로 저장
4. 프론트는 `GET /feedback/{id}`로 상태를 확인해 결과 카드를 표시

모델 로딩이 오래 걸려도 API Gateway의 29초 제한과 분리되고, 사용자가 결과를 볼 때는 추론이 다시 돌지 않습니다.

---

## API

`{API}` = `https://<api-id>.execute-api.ap-northeast-2.amazonaws.com/prod`

| 메서드 | 경로 | 인증 | 설명 |
|---|---|---|---|
| POST | `/feedback/analyze` | Cognito | 분석 요청 `{request_id(UUID v4), input(≤2,000자), game_id?}` → 202 |
| GET | `/feedback` | Cognito | 목록 (`limit`, `cursor`, `game_id`, 유형 · 검토 필터) |
| GET | `/feedback/{request_id}` | Cognito | 상세 · 분석 상태 |
| PATCH | `/feedback/{request_id}` | Cognito | `category` · `needs_review` 수정, `revision`으로 충돌 방지 |
| GET · POST | `/games` | Cognito | 프로젝트 목록 · 등록 (등록 시 API 키 1회 반환) |
| GET · PATCH · DELETE | `/games/{game_id}` | Cognito | 프로젝트 조회 · 수정(이름 · 설명 · 상태) · 삭제 |
| POST | `/games/{game_id}/api-key` | Cognito | API 키 재발급 (기존 키 즉시 무효) |
| POST | `/games/{game_id}/feedback` | `X-Game-Key` | 게임 클라이언트 제보, `context`(build_version · platform · scene) 선택 |

- 같은 `request_id`로 다시 보내면 기존 결과를 돌려줍니다 (멱등). 다른 내용이면 `409 REQUEST_ID_CONFLICT`.
- 오류는 `{"error": {"code", "message", "retryable"}}` 형식입니다. 주요 코드: `EMPTY_INPUT`, `INPUT_TOO_LONG`, `INVALID_REQUEST`, `FORBIDDEN`, `INVALID_GAME_KEY`, `GAME_DISABLED`, `GAME_NOT_FOUND`, `FEEDBACK_NOT_FOUND`, `REVISION_CONFLICT`, `INFERENCE_ERROR`.
- 게임 연동 상세: [`docs/게임_연동_가이드.md`](docs/게임_연동_가이드.md)

---

## AI 모델과 품질 평가

### 모델 구성

| 역할 | 모델 |
|---|---|
| 유형 분류 | `intfloat/multilingual-e5-base` 전체 파인튜닝 + 4클래스 헤드, ONNX fp32 (1.1GB, GitHub Release `Gayoung-Lim/afterplay` `model-v1`) |
| 키워드 · 요약 · 근거 · 유사 제보 | `multilingual-e5-small` INT8 ONNX |
| 대체 경로 | 파인튜닝 모델 파일이 없으면 E5 + TF-IDF 로지스틱 분류기(360KB)로 자동 전환 |

### 최종 성능 (TEST4)

사람이 직접 쓴 44문장, 모델 · 설정을 고정한 뒤 **1회만 채점**했습니다.

| 지표 | 값 |
|---|---|
| 정확도 | **84.1%** (37 / 44), 95% 구간 71~92% |
| Macro-F1 | **0.842** (목표 0.80) |
| AWS Lambda 재측정 | 84.1% (같은 결과 재현) |
| `needs_review` 표시율 | 11.4%, 표시되지 않은 문장의 정확도 87.2% |

- 표본이 44개라 구간이 넓습니다. 목표는 점수상 넘었지만 95% 하한이 목표보다 낮아 "확정"이라고 하지 않습니다.
- 학습 문장과 거의 같은 문장(E5 코사인 ≥ 0.92)은 채점 전에 제외했습니다.

### 개선 과정 (개발용 TEST3, 116문장)

| 방식 | 정확도 | 비고 |
|---|---|---|
| Qwen 생성형 (초기) | 31.0% | JSON 출력이 깨져 요청 22% 실패 (HTTP 500) |
| E5 최근접 대표 예문 | 54.3% | 고정 임베딩 + 코사인 |
| E5 + TF-IDF 로지스틱 | 69.8% | 학습 문장을 늘려도 70%대에서 정체 |
| e5-base 전체 파인튜닝 | 85.3% | 모델 선택용 개발 점수 (최종 성능 아님) |

### 검증 보강: 단어 교체 시험

표본이 적은 점을 보완하려고, TEST4 문장의 단어를 다른 유형 문장의 단어로 30~100% 바꿔 배포된 Lambda로 4,444회 추론했습니다 ([`eval/shortcut_eval.py`](eval/shortcut_eval.py)).

| 바꾼 비율 | 0% | 30% | 50% | 70% | 90% | 100% |
|---|---|---|---|---|---|---|
| 원래 정답 유지 | 84.1% | 61.1% | 45.9% | 25.8% | 13.9% | 10.3% |
| 섞은 쪽 유형으로 이동 | – | 22.4% | 36.1% | 56.0% | 69.1% | 71.7% |

원문이 모두 사라지면 원래 정답 유지율이 우연 수준(약 9%)까지 떨어집니다. 일부 단어를 외워 맞힌 점수가 아니라는 근거입니다. 독립 표본 수는 여전히 44개이므로 신뢰 구간을 좁혀 주지는 않습니다.

평가 데이터 · 프로토콜: [`eval/README.md`](eval/README.md), 파인튜닝 기록: [`experiments/finetune/README.md`](experiments/finetune/README.md)

---

## 추론 인프라: Lambda GPU 대신 CPU

- **제약**: Lambda GPU를 쓰려고 12/12에 GPU 할당량 증가를 요청했지만 개발 기간 안에 처리되지 않았습니다.
- **서비스 특성**: 피드백이 들어올 때 한 번 분석해 저장하고, 담당자는 나중에 조회합니다. 조회할 때는 추론이 돌지 않아 실시간 응답이 필요 없습니다.
- **병렬 처리 (실측)**: 4,440건을 20개 동시 호출로 **1.4분**에 처리했습니다. 1건 중앙값 0.28초, p95 0.44초, 실패 0건.
- **비용 (실측)**: 계산 비용 1,000건당 약 **$0.025** (4,440건 전체 $0.11).

GPU가 줄여 줄 수 있는 시간은 건당 최대 0.28초인데 사용자는 그 시간을 기다리지 않으므로, GPU 비용을 추가로 쓸 이유가 없다고 판단했습니다.

---

## 운영 · 보안 · 비용

- **메모리**: 추론 Lambda는 최대 3.9GB를 사용해 4096MB로 설정했습니다 (Lambda CPU도 메모리에 비례).
- **콜드 스타트**: 새 인스턴스의 첫 분석은 모델을 읽느라 최대 2.4분 걸립니다. 비동기라 API는 202로 바로 응답하고, 시연 전에는 한 번 호출해 워밍업합니다.
- **보안**: 관리 API는 Cognito `admin` 그룹만, 게임 API 키는 `apk_` 접두어 + 무작위 32바이트로 발급하고 SHA-256만 저장(비교는 `hmac.compare_digest`), 입력은 개인정보 마스킹 후 저장, CORS는 프론트 주소 하나만 허용합니다.
- **비용**: 2026-12-01~13 AWS 사용액 $0.64 (크레딧 차감, Cost Explorer). GPU · 외부 LLM API를 쓰지 않습니다.

---

## 저장소 구조

```
afterplay/
├── inference/              # 추론 Lambda (컨테이너 이미지)
│   ├── handler.py          #   접수(202) · 스트림 분석 · 게임 제보 라우팅
│   ├── services/           #   분석 서비스 (멱등 · 마스킹 · 유사 제보 · 지표)
│   ├── repositories/       #   DynamoDB 접근 (feedback, games)
│   ├── core/               #   E5 엔진, 파인튜닝 분류기, 대체 분류기, 전처리
│   ├── download_model.py   #   e5-small 다운로드 (리비전 고정 + sha256)
│   ├── download_ft_model.py#   파인튜닝 분류기 다운로드 (sha256)
│   └── Dockerfile
├── crud/                   # 조회 · 수정 · 프로젝트 관리 Lambda (zip)
├── frontend/               # 관리 화면 (의존성 없는 HTML/CSS/JS, S3 + CloudFront)
├── tests/                  # moto 기반 로컬 시험
├── eval/                   # 평가 데이터 · 스크립트 · 결과
├── experiments/finetune/   # 분류기 파인튜닝 기록
├── docs/                   # 게임 연동 가이드, E5 교체 안내
├── presentation/           # 최종 발표 자료 (HTML)
└── buildspec.yml           # CodeBuild: 추론 이미지 빌드 · ECR 푸시
```

---

## 배포

자세한 연결 순서는 [`frontend/AWS_연결_체크리스트.md`](frontend/AWS_연결_체크리스트.md)를 따릅니다.

### 추론 Lambda (컨테이너)

1. CodeBuild 프로젝트에서 `buildspec.yml`로 빌드합니다. 이미지 태그는 `<커밋 12자리>-<빌드 번호>`이고 ECR에 푸시됩니다. 빌드 중 모델 파일(약 1.1GB)을 GitHub Release에서 받아 sha256을 검증합니다.
2. 새 이미지로 함수를 갱신합니다.

```bash
aws lambda update-function-code --function-name afterplay-inference --image-uri <ECR 이미지 URI>
```

- 권장 설정: 메모리 4096MB, 타임아웃 225초, x86_64
- 환경변수: `CORS_ORIGIN`(프론트 주소). 선택: `TABLE_NAME`, `GAMES_TABLE_NAME`, `ENABLE_SIMILARITY_SEARCH`, `LOG_LEVEL`
- 트리거: DynamoDB Streams, 필터 `status = submitted` 이고 `project_id`가 `AFTERPLAY` 또는 `game_`로 시작

### CRUD Lambda (zip)

```bash
cd crud && zip -r ../afterplay-crud.zip handler.py schemas.py feedback_repository.py game_repository.py
aws lambda update-function-code --function-name afterplay-crud --zip-file fileb://../afterplay-crud.zip
```

### 프론트엔드

`frontend/index.html`과 `frontend/assets/`를 S3 버킷에 올리고 CloudFront 캐시를 무효화합니다. 배포된 `assets/config.js`에는 실제 API · Cognito 설정이 들어 있으므로 저장소의 빈 `config.js`로 덮어쓰지 않습니다.

---

## 로컬 실행 · 시험

```bash
# 프론트엔드 (기본 DEMO 모드: 브라우저 안의 샘플 데이터)
cd frontend && python -m http.server 8000

# 프로젝트 연동 · 비동기 분석 시험 (moto, 모델 불필요)
pip install "moto[dynamodb]" boto3 pydantic
python -m unittest tests.test_games_local

# E5 엔진 포함 end-to-end 시험 (모델 파일 필요)
pip install "moto[dynamodb]" boto3 pydantic numpy onnxruntime tokenizers kiwipiepy
python inference/download_model.py <폴더>
E5_MODEL_DIR=<폴더> python tests/test_e5_local.py

# 배포된 Lambda로 분류 정확도 측정 (AWS 자격 증명 필요, 결과가 DynamoDB에 저장됨)
python eval/eval_validation.py --lambda afterplay-inference --data test4_44.json
```

---

## 한계와 개선 방향

- 최종 평가 표본이 44문장이고, 학습 데이터 대부분이 AI 생성입니다 → 실제 유저 피드백으로 평가 · 학습을 확장
- 노이즈에 민감하고 의미 없는 문장에도 신뢰도가 높게 나옵니다 → `needs_review` 기준 보강
- 새 인스턴스의 첫 분석이 최대 2.4분입니다 → 예약 워밍업 또는 프로비저닝된 동시성
- 감정 분류는 범위에서 제외했습니다 → 확장 기능
- CloudWatch 알람과 예산 알림이 아직 없습니다 → 운영 알람 추가

---

## 팀원별 기여

| 팀원 | 역할 | 주요 산출물 |
|---|---|---|
| 손한솔 | 클라우드 · 백엔드 | AWS 아키텍처 설계와 전체 배포, 백엔드 API와 비동기 분석 파이프라인, 프로젝트 연동 · 키 관리, 추론 인프라 결정과 Lambda 실측 평가 |
| 임가영 | AI · 평가 · 프론트엔드 | 분류 모델 실험과 파인튜닝, 평가 설계와 데이터셋(TEST2~4), 분석 엔진(키워드 · 요약 · 근거 · 유사 제보), 관리 화면 UI |

## 관련 문서

- 제출 자료: [시스템 구성도](docs/제출/시스템_구성도.md) ([이미지](docs/제출/시스템_구성도.png)) · [AI 품질 평가 결과](docs/제출/AI_품질평가_결과.md) · [팀원별 수행 실적](docs/제출/팀원별_수행실적.md)
- [게임 연동 가이드](docs/게임_연동_가이드.md)
- [E5 교체 안내](docs/E5_교체_안내.md)
- [AWS 연결 체크리스트](frontend/AWS_연결_체크리스트.md)
- [프론트엔드 배포 안내](frontend/README_배포안내.md)
- [평가 README](eval/README.md)
- [파인튜닝 기록](experiments/finetune/README.md)
