# AFTERPLAY — 배포 우선 프론트엔드 (v0.1)

## 무엇이 들어 있나?

이 프로젝트는 AWS S3 / CloudFront에 **그대로 업로드할 수 있는 순수 HTML + CSS + JavaScript 정적 웹 앱**입니다. 별도의 Node.js, npm, Vite 빌드가 필요하지 않습니다. 앞서 논의한 React 방식 대신, **제출·배포까지 걸리는 시간을 줄이기 위해 의존성 없는 정적 버전**으로 만들었습니다. 추후 React로 전환할 수 있습니다.

- 대시보드: 실제 목록 데이터의 카테고리 비율·추이·키워드·최신 제보
- 피드백 목록: 검색, 유형/검토 필터, 페이지 넘김, **접고 펼치는 통계**
- 피드백 분석: 텍스트 입력 → AI 분석 요청/결과 카드·유사 제보 후보
- 피드백 상세: 원문·요약·근거·키워드·메타데이터, 관리자 수동 수정
- 유사 제보: 키워드 탐색; 실제 E5 유사도 결과는 API의 `similar_feedback`에서만 표시
- 연결 설정: 데모/라이브 전환, 분석 API·CRUD API 주소 별도 입력, 선택적 Bearer JWT
- 별도 감정 분류 UI 없음

### 1. 로컬에서 화면 실행

> **중요:** 파일을 더블 클릭해 `file://`로 열지 말고 HTTP 서버로 열어야 합니다.

```bash
cd AFTERPLAY_frontend_deploy
python -m http.server 8000
```

브라우저에서 `http://localhost:8000/` 접속. 기본은 **DEMO 모드**입니다. 데모 분류는 단순한 브라우저 규칙 기반 시뮬레이션이므로 **E5 / Qwen 모델 평가 결과가 아닙니다**.

### 2. 실제 AWS Lambda 연결

왼쪽 **설정** 메뉴에서:
1. 실행 모드를 `LIVE — 실제 AWS API`로 선택
2. 분석 API Gateway base URL 입력 (예: `https://xxxx.execute-api.ap-northeast-2.amazonaws.com/prod`)
3. CRUD API가 다른 API Gateway라면 조회·수정 API 주소도 입력 (같으면 비워둠)
4. Cognito authorizer로 JWT가 필요하면 Bearer JWT 입력 (없으면 공란)
5. **설정 저장** → **API 조회 테스트** → 피드백 분석 화면에서 직접 POST 테스트

#### 프론트에서 기대하는 엔드포인트

| Method | URL | 요청/응답 |
|---|---|---|
| POST | `/feedback/analyze` | `{ "request_id": "UUIDv4", "input": "텍스트" }` → HTTP 202와 `{ "request_id": "UUIDv4", "status": "submitted" }` |
| GET | `/feedback?limit=100` | `{ "items": [...], "next_cursor": null }` |
| GET | `/feedback/{request_id}` | 분석 상태 `submitted`, `completed`, `failed`와 결과 또는 오류 |
| PATCH | `/feedback/{request_id}` | `{ "category": "bug_report", "needs_review": false, "revision": 1 }` |

- 기존 ONNX 시스템 명세서 5장 구조를 기준으로 제작했습니다. **팀의 실제 Lambda 코드가 반환하는 JSON 구조를 확인하지 못했기 때문에, 통합 시 필드 및 경로 수정이 필요할 수 있습니다.**
- 감정 필드 `sentiment`는 전송·노출하지 않습니다.
- `similar_feedback` 또는 `similar_reports`가 POST 응답에 있으면 유사 제보로 표시합니다. 이 목록이 없으면 화면은 빈 상태를 나타냅니다. 별도 E5 검색 API가 없기 때문에 '유사 제보' 메뉴의 브라우저 검색은 **간이 텍스트/키워드 검색**이며 정확한 중복 분석으로 제시하지 않습니다.
- 인증 필요 시 브라우저 `sessionStorage`에 JWT를 저장합니다. 장기 사용자 운영 전에는 Cognito 로그인 + 서버 측 권한 관리가 필요합니다.
- API Gateway에 반드시 CORS 허용 Origin(프론트 실제 배포 도메인), `GET,POST,PATCH,OPTIONS` 메서드, `Authorization,Content-Type` 헤더를 설정하세요.
- HTTPS 배포 시 API도 HTTPS로 연결하세요.
- Lambda 앞단 API Gateway에는 서비스 종류에 따라 타임아웃 한도가 있으므로 프론트의 65초 시간제한보다 먼저 종료될 수 있습니다.

### 3. AWS S3 정적 호스팅 배포

1. 프론트용 S3 버킷을 사용하고 `index.html` 및 `assets/` 폴더를 **루트에 그대로 업로드**합니다. ZIP 파일 자체를 올리는 것은 아닙니다.
2. 발표/운영 용도라면 **CloudFront + S3 OAC** 구성을 권장합니다. S3 버킷은 비공개 유지, CloudFront 기본 루트 객체는 `index.html`.
3. 앱 경로는 `#/list` 등의 **해시 기반 라우팅**을 사용하므로 CloudFront의 SPA 경로 리라이트 없이도 새로고침할 수 있습니다.
4. 프론트 URL이 정해진 뒤 API Gateway의 CORS 허용 Origin에 등록합니다.
5. 페이지를 열어 `설정`에서 API를 등록하고 동작을 확인합니다. 저장 설정은 해당 **브라우저**의 localStorage에만 남습니다. 다른 사용자/기기에는 공유되지 않습니다.

### 4. 구조 및 수정 포인트

```
AFTERPLAY_frontend_deploy/
  index.html
  assets/
    app.js         # 전체 화면/상태 및 API 연결. apiRequest / analyze / normalizeRecord 주목
    styles.css     # BetaHub 참고 다크 네이비·그라데이션 디자인
    favicon.svg
  README_배포안내.md
```

- API 응답이 다른 경우: `assets/app.js`의 `normalizeRecord`, `normalizeSimilar` 수정
- API 엔드포인트가 다른 경우: `analyze`, `fetchDetail`, `refreshList`, PATCH 호출 수정
- 메인 컬러 변경: `assets/styles.css`의 버튼, 태그, 배경 그라데이션 수정
- 등록된 데이터를 전체 통계로 보여주려면 모든 페이지를 가져오거나 별도 통계 API가 필요합니다. 현재 차트는 **브라우저에 불러온 목록 범위만 계산**합니다.
- 현재 DB 목록에서 `next_cursor`를 지원하면 '다음'을 누를 때 추가 페이지를 가져옵니다. 대량 데이터 검색·필터링은 서버 측 검색 API를 별도로 구현해야 합니다.

### 5. 배포 전 테스트 목록

- 데모: 왼쪽 메뉴 이동, 목록 클릭, 통계 토글, 필터/초기화, 샘플 분석, 상세 수동 수정
- LIVE: GET 목록, POST 제출 202, GET 분석 결과 200, 입력 오류 400, PATCH 수정, 인증 401, CORS 확인
- 실제 수치와 데모 수치 혼동 방지. 모델 신뢰도는 백엔드의 `category_score`를 표시할 뿐 확률이라고 주장하지 않습니다.

**주의:** 이 코드는 실행·배포 가능한 프론트 초안이지, 실제 AWS 계정의 API·Lambda 인증 및 응답이 검증된 완성 통합 제품은 아닙니다.


---
**(12/13 수정)** Cognito 로그인(PKCE), Lambda 오류 형식 표시, `Bearer` 제거, 가짜 상태/버전 숨김을 추가했다. AWS 연결은 `AWS_연결_체크리스트.md`를 기준으로 한다.
