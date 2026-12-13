# AFTERPLAY 프론트 ↔ AWS 연결 체크리스트 (한솔이용)

프론트는 정적 파일(HTML/JS)이라 빌드가 없다. `index.html`과 `assets/`를 S3 루트에 올리면 끝.
로컬 확인: `python -m http.server 8000` → http://localhost:8000/  (file:// 로 열면 안 됨)

## 프론트가 하는 일 (계약)
| 호출 | 본문 | 헤더 |
|---|---|---|
| `POST {분석API}/feedback/analyze` | `{"request_id":"<uuid4>","input":"..."}` | `Content-Type: application/json`, `Authorization: <ID 토큰>` |
| `GET {CRUD API}/feedback?limit=100[&cursor=...]` | - | `Authorization` |
| `GET {CRUD API}/feedback/{id}` | - | `Authorization` |
| `PATCH {CRUD API}/feedback/{id}` | `{"category","needs_review","revision"}` | `Authorization`, `Content-Type` |

- **`Authorization`에는 Cognito ID 토큰을 `Bearer ` 없이 그대로** 보낸다. (User Pool authorizer 기준. 만약 401이 계속 나면 한솔이가 Authorizer의 Token Source를 확인)
- 오류 응답은 Lambda 형식 `{"error":{"code","message","retryable"}}`을 읽어서 `[CODE] message (HTTP 4xx)` 로 화면에 표시한다.
- 응답에서 읽는 필드: `category, category_confidence, keywords, summary, evidence, needs_review, similar_feedback[{request_id,similarity,category,summary}], model_version, latency_ms, created_at, revision, input`.
  `status`는 읽지 않는다(우리 DB의 status는 "completed"라 업무 상태가 아님). 감정 필드는 쓰지 않는다.

## AWS에서 맞춰야 할 것
1. **Cognito**: User Pool + 앱 클라이언트(**시크릿 없음**), Hosted UI 도메인, OAuth `Authorization code grant`, scope `openid email`.
   - 콜백 URL / 로그아웃 URL = 프론트 주소 **끝 슬래시까지 정확히**: `http://localhost:8000/` 그리고 CloudFront 주소 `https://xxxx.cloudfront.net/`
   - **`admin` 그룹을 만들고 가영 사용자를 넣기** (Lambda가 `cognito:groups`에 admin이 있어야 통과시킴)
2. **Lambda 환경변수 `CORS_ORIGIN`** (분석·CRUD 둘 다): 값은 허용할 프론트 주소 **하나**. 개발 때는 `http://localhost:8000`, 배포 후엔 CloudFront 주소로 바꿔서 재배포. (Lambda 응답에 이 값이 `Access-Control-Allow-Origin`으로 붙는다)
3. **API Gateway**: 4개 경로 + 각 경로 `OPTIONS`(프리플라이트), Cognito Authorizer 연결.
   **Gateway Responses(DEFAULT 4XX / DEFAULT 5XX)에도 `Access-Control-Allow-Origin` 추가.** 안 하면 401/403/504가 브라우저에서 CORS 오류로만 보여서 오류 시연이 안 된다.
4. 타임아웃: API Gateway 통합 제한 29초. 첫 요청(콜드 스타트)이 길면 504가 날 수 있으니 발표 전에 한 번 호출해서 깨워 두기.

## 프론트에서 설정하는 곳 (왼쪽 메뉴 '설정')
- 실행 모드 `LIVE`, 분석 API 주소(스테이지 포함, 끝 `/` 없이), CRUD API 주소(같으면 비워둠)
- Cognito 도메인(`https://xxxx.auth.ap-northeast-2.amazoncognito.com`)과 앱 클라이언트 ID → 저장하면 상단에 **로그인** 버튼이 생긴다.
- 설정은 브라우저 localStorage에만 저장된다. 다른 PC에서는 다시 입력해야 한다.

## 확인 순서
1. 설정 → `API 조회 테스트` (GET /feedback?limit=1)  2. 로그인  3. 분석 화면에서 정상 문장 → 200 결과 카드
4. 빈 입력/2,000자 초과 → `[EMPTY_INPUT]` / `[INPUT_TOO_LONG]` 표시  5. 목록·상세·수정(유형 바꾸기 → revision 증가)
6. 로그아웃 후 조회 → 401 안내 문구

## 한계 (정직하게)
- 실제 AWS와 연결한 시험은 아직 없다. 위 계약은 한솔이 레포의 Lambda 코드(응답/오류 형식, CORS_ORIGIN, admin 그룹 검사)와 대조했다.
- 대시보드의 차트·키워드는 **화면에 불러온 최대 100건** 기준이다.
- 유사 제보는 분석 응답의 `similar_feedback`만 AI 결과로 표시한다(E5 교체 전에는 비어 있다). '유사 제보' 메뉴의 검색은 브라우저 안의 단순 키워드 일치다.
