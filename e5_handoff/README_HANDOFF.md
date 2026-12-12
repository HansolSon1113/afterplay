# AFTERPLAY E5 분석 엔진 v0.3 (한솔 연결용)  — 감정 분류 제외

Qwen(`llm_engine`) + 감정(`sentiment_engine`) 자리에 들어가는 엔진. 생성 없음, CPU ONNX + numpy.
**E5 자체는 파인튜닝하지 않는다.** 유형 분류는 [글자 TF-IDF + E5 임베딩] 위에 작은 로지스틱 회귀(220문장으로 학습)를 얹었고,
추론은 numpy만 쓴다(scikit-learn 불필요, 요청당 약 0.3ms). 유사 제보 검색은 E5 코사인 유사도.

## 파일
| 파일 | 역할 |
|---|---|
| `e5_embed.py` | ONNX 임베더 (`query: ` 접두어 → 토크나이저 → 마스크 평균풀링 → L2 정규화, 384차원) |
| `classifier_np.py` | 유형 분류기(numpy 추론). `classifier/` 폴더의 가중치·어휘를 읽는다 |
| `classifier/` | `classifier.npz`, `tfidf_vocab.json`, `classifier_meta.json` (합쳐서 약 360KB, git에 포함) |
| `analyzer.py` | 분류 + 키워드(Kiwi+E5, MMR) + 추출형 요약 + 근거 구절 + 유사 제보 |
| `e5_engine.py` | **Lambda 어댑터**: `analyze(masked_text, recent_records)` |
| `download_model.py` | 고정 리비전 + sha256 검증으로 모델 받기 (Docker 빌드 단계에서 실행) |
| `test_analyzer.py` | 단위 시험 8개 |

## 한솔이 바꿀 것 (inference/)
1. `core/`에서 `llm_engine.py`, `sentiment_engine.py`를 제거하고 위 파일들(`e5_embed.py`, `classifier_np.py`, `analyzer.py`, `e5_engine.py`, `classifier/`)을 복사.
2. Dockerfile: llama.cpp 빌드·Qwen GGUF·감정 모델 다운로드 단계 삭제.
   `pip install -r requirements.txt`, `python download_model.py /opt/models/e5`, 환경변수 `E5_MODEL_DIR=/opt/models/e5`, `E5_MODEL_FILE=model_int8.onnx`.
3. `analysis_service.py`: `llm_engine.analyze` + `sentiment_engine.predict` + `validate_output`을 대체
   ```python
   from core import e5_engine
   out = e5_engine.analyze(masked_text, self.repository.get_recent_feedback() if ENABLE_SIMILARITY_SEARCH else None)
   ```
   반환 키: `category, category_confidence, category_probabilities, needs_review, keywords, summary, evidence, similar_feedback, embedding_b64`
   (`category_confidence`는 로지스틱 회귀의 softmax 확률이며 보정되지 않았다.)
   record에 `embedding_b64`를 저장하고 `similar_feedback`을 응답에 넣는다.
4. **감정 필드 제거**: `schemas.py`(Sentiment, SentimentOutput), `config.py`(SENTIMENT_*), `public_record`, `output_validator.py`(needs_review는 분류기가 계산),
   CRUD `schemas.py`(SENTIMENTS, 필터·수정), `feedback_repository.py`(list 필드, sentiment_confidence 갱신), CRUD `handler.py`(PATCH 응답).
5. IAM: 추론 Lambda에 `dynamodb:Query`(GSI) 추가 (유사 제보용 `get_recent_feedback`).
6. Lambda 설정: 메모리 6,144MB → 2,048MB, 타임아웃 → 60초 (Qwen이 없어지므로). 이미지는 1.9GB에서 크게 줄어든다.
7. `model_version` = `afterplay-e5-hybrid-v0.3.0`, `pipeline_version` = `3.0.0`, `generation_model`/`sentiment_model` 필드는 제거.
8. `.gitignore`가 `*.onnx`를 막으므로 모델 파일은 빌드 때 받는다(해시 검증).
9. API Gateway + Cognito + CORS(허용 주소에 `http://localhost:5173` 포함, 배포 주소는 나중에 추가).
10. **교체 전에** 현재 Qwen Lambda로 독립 데이터를 한 번 재 두기: `python eval/eval_validation.py --lambda <이름> --data test2_60.json`.

## 위험
- `kiwipiepy`가 Lambda(python3.12, x86_64) 이미지에서 설치되는지 **아직 확인 못 함**. 안 되면 `analyzer.py`의 `keyword_candidates`를 정규식 기반으로 바꾸고 `kiwipiepy`를 제거(분류·요약·근거는 영향 없음).
- 분류 품질 수치는 아래 "성능"을 그대로 쓰되, 최종 수치는 TEST3 평가 후 확정.

## 모델 버전·해시 (model_version 기록용)
- 임베딩: `Xenova/multilingual-e5-small` @ `761b726dd34fb83930e26aab4e9ac3899aa1fa78`, `onnx/model_quantized.onnx`, sha256 `f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193` (112.8MB, INT8)
- 토크나이저: `intfloat/multilingual-e5-small` @ `614241f622f53c4eeff9890bdc4f31cfecc418b3`, sha256 `0b44a9d7b51c…`
- 분류기: `classifier/classifier.npz` (학습 데이터 220문장, 설정 hybrid C=3, e5_weight=1.0)

## 성능 (탐색 단계 수치, 최종 아님)
- 출처 하나를 빼고 학습해 그 출처로 시험하는 교차검증(대표 100 / VAL2 60 / TEST2 60): Macro-F1 평균 **0.901**, 최악 0.868.
  비교: E5만 + 로지스틱 0.805, TF-IDF만 0.857, E5 최근접(기존 방식)은 독립 TEST2에서 51.7~68.3%.
- needs_review 기준: 확률 < 0.369 또는 5자 미만 입력. 교차검증 예측에서 오류의 약 65%를 걸러내고 정상의 약 15%를 잘못 표시.
- 한계: 학습·평가 데이터 대부분이 합성(GPT/가영 작성)이라 말투가 비슷할 수 있다. 최종 평가는 사람이 쓴 TEST3로 한 번만 수행.
