# AFTERPLAY 프론트 ↔ AWS 연결 체크리스트 (한솔이용)

프론트는 정적 파일(HTML/JS)이라 빌드가 없다. `index.html`과 `assets/`를 S3 루트에 올리면 끝.
로컬 확인: `python -m http.server 8000` → http://localhost:8000/  (file:// 로 열면 안 됨)

## 프론트가 하는 일 (계약)
| 호출 | 본문 | 헤더 |
|---|---|---|
| `POST {분석API}/feedback/analyze` | `{"request_id":"<uuid4>","input":"..."}` → `202 {"request_id":"<uuid4>","status":"submitted"}` | `Content-Type: application/json`, `Authorization: <ID 토큰>` |
| `GET {CRUD API}/feedback?limit=100[&cursor=...]` | - | `Authorization` |
| `GET {CRUD API}/feedback/{id}` | - | `Authorization` |
| `PATCH {CRUD API}/feedback/{id}` | `{"category","needs_review","revision"}` | `Authorization`, `Content-Type` |
| `GET {CRUD API}/feedback?game_id=...` | 상단 게임 선택 시 | `Authorization` |
| `GET/POST {CRUD API}/games`, `PATCH /games/{id}`, `POST /games/{id}/api-key` | '게임 연동' 화면 | `Authorization`, `Content-Type` |
| `POST {분석API}/feedback/analyze` + `"game_id"` | 게임 선택 상태에서 분석 | `Authorization` |

- **`Authorization`에는 Cognito ID 토큰을 `Bearer ` 없이 그대로** 보낸다. (User Pool authorizer 기준. 만약 401이 계속 나면 한솔이가 Authorizer의 Token Source를 확인)
- 오류 응답은 Lambda 형식 `{"error":{"code","message","retryable"}}`을 읽어서 `[CODE] message (HTTP 4xx)` 로 화면에 표시한다.
- 응답에서 읽는 필드: `category, category_confidence, keywords, summary, evidence, needs_review, similar_feedback[{request_id,similarity,category,summary}], model_version, latency_ms, created_at, revision, input`.
  프론트는 제출 직후 `GET /feedback/{id}`로 분석 상태를 확인한다. `submitted`는 처리 대기·진행 중이고, `completed` 또는 `failed`에서 조회를 끝낸다. 감정 필드는 쓰지 않는다.

## AWS에서 맞춰야 할 것
1. **Cognito**: User Pool + 앱 클라이언트(**시크릿 없음**), Hosted UI 도메인, OAuth `Authorization code grant`, scope `openid email`.
   - 콜백 URL / 로그아웃 URL = 프론트 주소 **끝 슬래시까지 정확히**: `http://localhost:8000/` 그리고 CloudFront 주소 `https://xxxx.cloudfront.net/`
   - **`admin` 그룹을 만들고 가영 사용자를 넣기** (Lambda가 `cognito:groups`에 admin이 있어야 통과시킴)
2. **Lambda 환경변수 `CORS_ORIGIN`** (분석·CRUD 둘 다): 값은 허용할 프론트 주소 **하나**. 개발 때는 `http://localhost:8000`, 배포 후엔 CloudFront 주소로 바꿔서 재배포. (Lambda 응답에 이 값이 `Access-Control-Allow-Origin`으로 붙는다)
3. **API Gateway**: 4개 경로 + 각 경로 `OPTIONS`(프리플라이트), Cognito Authorizer 연결.
   **Gateway Responses(DEFAULT 4XX / DEFAULT 5XX)에도 `Access-Control-Allow-Origin` 추가.** 안 하면 401/403/504가 브라우저에서 CORS 오류로만 보여서 오류 시연이 안 된다.
4. 비동기 분석은 DynamoDB Streams의 접수 레코드를 CPU 추론 Lambda가 처리한다. 트리거 활성화 후 API Gateway 스테이지 변수 `async_analysis=true`를 설정한다.
5. **게임 연동** (자세한 계약은 `docs/게임_연동_가이드.md`)
   - DynamoDB 테이블 `afterplay-games` 새로 만들기: 파티션 키 `game_id`(String), 온디맨드. 스트림·GSI 필요 없음.
   - Lambda 환경변수 `GAMES_TABLE_NAME=afterplay-games` (CRUD·분석 둘 다, 기본값이 같아서 생략해도 됨)
   - IAM: CRUD Lambda → `afterplay-games`에 `GetItem, PutItem, UpdateItem, Scan`. 분석 Lambda → `afterplay-games`에 `GetItem`.
   - API Gateway 경로 추가:
     - CRUD Lambda + Cognito Authorizer: `POST,GET /games`, `GET,PATCH /games/{game_id}`, `POST /games/{game_id}/api-key`
     - 분석 Lambda + **Authorization NONE**(Lambda가 `X-Game-Key`로 검사): `POST /games/{game_id}/feedback`. 이 메서드에 **스로틀링** 설정.
   - 각 새 경로의 `OPTIONS`와 CORS 허용 헤더에 `X-Game-Key` 추가 (브라우저에서 부를 때만 필요).
   - **DynamoDB Streams 트리거 필터**에 게임 ID도 넣기: `"project_id": {"S": ["AFTERPLAY", {"prefix": "game_"}]}`. `AFTERPLAY`만 있으면 게임 제보가 `submitted`에서 멈춘다.
   - (12/13 배포 완료: 테이블·IAM·경로 5개·스로틀링 5 rps/burst 10·스트림 필터, 추론 이미지 `f6b58851e783-10`)
   - (12/13) 추론 Lambda는 `afterplay-inference` 하나로 정리: 예전 `afterplay-inference`는 삭제, `afterplay-inference-cpu` 설정(4096MB·225초·`afterplay-inference-role`)으로 같은 이름을 새로 만들고 스트림 트리거와 API 경로 2개를 옮긴 뒤 cpu 함수 삭제. 새로 만든 함수는 첫 분석이 모델 파일을 처음 읽느라 2~3분 걸린다.

## 프론트에서 설정하는 곳 (왼쪽 메뉴 '설정')
- 실행 모드 `LIVE`, 분석 API 주소(스테이지 포함, 끝 `/` 없이), CRUD API 주소(같으면 비워둠)
- Cognito 도메인(`https://xxxx.auth.ap-northeast-2.amazoncognito.com`)과 앱 클라이언트 ID → 저장하면 상단에 **로그인** 버튼이 생긴다.
- 설정은 브라우저 localStorage에만 저장된다. 다른 PC에서는 다시 입력해야 한다.

## 확인 순서
1. 로그인  2. 설정 → `API 조회 테스트` (GET /feedback?limit=1)  3. 분석 화면에서 정상 문장 → 제출 202와 제출 완료 표시 → 백그라운드 분석 결과 카드
4. 빈 입력/2,000자 초과 → `[EMPTY_INPUT]` / `[INPUT_TOO_LONG]` 표시  5. 목록·상세·수정(유형 바꾸기 → revision 증가)
6. 로그아웃 후 조회 → 401 안내 문구

## 한계 (정직하게)
- 실제 AWS와 연결한 시험은 아직 없다. 위 계약은 한솔이 레포의 Lambda 코드(응답/오류 형식, CORS_ORIGIN, admin 그룹 검사)와 대조했다.
- 대시보드의 차트·키워드는 **화면에 불러온 최대 100건** 기준이다.
- 유사 제보는 분석 응답의 `similar_feedback`만 AI 결과로 표시한다(E5 교체 전에는 비어 있다). '유사 제보' 메뉴의 검색은 브라우저 안의 단순 키워드 일치다.
