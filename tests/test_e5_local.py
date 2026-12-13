"""Local end-to-end check of the E5 version of inference/ + crud/ against a fake DynamoDB (moto).
Run from the repo root:   python tests/test_e5_local.py
Needs: pip install moto[dynamodb] boto3 pydantic numpy onnxruntime tokenizers
Env:   E5_MODEL_DIR=<folder with model_int8.onnx + tokenizer.json>   (the Docker build puts it in /opt/models/e5)
       FT_MODEL_DIR=<folder with model.onnx + tokenizer.json of the fine-tuned classifier> (optional; /opt/models/ft in the image)
"""
import base64, json, os, sys, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AWS_DEFAULT_REGION", "ap-northeast-2")
os.environ["AWS_ACCESS_KEY_ID"] = "test"; os.environ["AWS_SECRET_ACCESS_KEY"] = "test"
os.environ["TABLE_NAME"] = "afterplay-feedback"; os.environ["CORS_ORIGIN"] = "http://localhost:8000"
assert os.getenv("E5_MODEL_DIR"), "set E5_MODEL_DIR"

import boto3
from moto import mock_aws

OWN = ("config", "schemas", "handler", "services", "core", "repositories", "feedback_repository")


def load(pkg):
    for m in [m for m in sys.modules if m.split(".")[0] in OWN]:
        del sys.modules[m]
    sys.path[:] = [p for p in sys.path if not p.startswith(ROOT)]
    sys.path.insert(0, os.path.join(ROOT, pkg))
    import importlib
    return importlib.import_module("handler")


def event(method, path, body=None, groups="admin", params=None, path_params=None):
    return {"httpMethod": method, "path": path, "queryStringParameters": params, "pathParameters": path_params,
            "requestContext": {"authorizer": {"claims": {"sub": "u", "cognito:groups": groups}}},
            "body": json.dumps(body, ensure_ascii=False) if body is not None else None, "isBase64Encoded": False}


def make_table():
    ddb = boto3.resource("dynamodb")
    ddb.create_table(TableName="afterplay-feedback", BillingMode="PAY_PER_REQUEST",
        KeySchema=[{"AttributeName": "request_id", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "request_id", "AttributeType": "S"}, {"AttributeName": "project_id", "AttributeType": "S"}, {"AttributeName": "created_sort_key", "AttributeType": "S"}],
        GlobalSecondaryIndexes=[{"IndexName": "ProjectCreatedAtIndex", "KeySchema": [{"AttributeName": "project_id", "KeyType": "HASH"}, {"AttributeName": "created_sort_key", "KeyType": "RANGE"}], "Projection": {"ProjectionType": "ALL"}}])


U1, U2, U3, U4 = ("550e8400-e29b-41d4-a716-44665544000%d" % i for i in range(4))
BUG = "보스전에서 회피 버튼을 누르면 캐릭터가 멈춰버립니다. 재접속해도 진행이 불가능합니다."


class E2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock = mock_aws(); cls.mock.start(); make_table()
        cls.inf = load("inference")
        cls.rows = {}

    @classmethod
    def tearDownClass(cls):
        cls.mock.stop()

    def post(self, rid, text, **kw):
        r = self.inf.lambda_handler(event("POST", "/feedback/analyze", {"request_id": rid, "input": text}, **kw), None)
        return r["statusCode"], json.loads(r["body"]), r["headers"]

    def test_01_normal_request(self):
        st, b, h = self.post(U1, BUG)
        self.assertEqual(st, 200, b)
        self.assertEqual(b["category"], "bug_report")
        for k in ("request_id", "category_confidence", "keywords", "summary", "evidence", "needs_review", "model_version", "pipeline_version", "latency_ms", "created_at", "similar_feedback", "revision"):
            self.assertIn(k, b)
        self.assertEqual(b["model_version"], "afterplay-e5base-ft-v1.0.0")
        self.assertFalse(any("sentiment" in k or k == "generation_model" for k in b), list(b))
        self.assertNotIn("embedding_b64", b)
        self.assertIn(b["evidence"], BUG); self.assertIn(b["summary"], BUG)
        self.assertLessEqual(len(b["keywords"]), 3)
        self.assertEqual(h["Access-Control-Allow-Origin"], "http://localhost:8000")
        item = boto3.resource("dynamodb").Table("afterplay-feedback").get_item(Key={"request_id": U1})["Item"]
        self.assertEqual(len(base64.b64decode(item["embedding_b64"])), 384 * 2)         # float16 x 384
        self.assertEqual(item["original_prediction"]["category"], "bug_report")
        self.assertEqual(item["project_id"], "AFTERPLAY")
        self.assertEqual(item["classifier_model"], "multilingual-e5-base-finetuned-fp32")

    def test_02_similar_feedback_uses_stored_embeddings(self):
        self.post(U1, BUG)
        st, b, _ = self.post(U2, "구르기 하다가 벽에 끼어서 캐릭터가 움직이지 않아요. 다시 접속해도 똑같아요.")
        self.assertEqual(st, 200, b)
        self.assertTrue(any(s["request_id"] == U1 for s in b["similar_feedback"]), b["similar_feedback"])
        s = b["similar_feedback"][0]
        self.assertEqual(set(s), {"request_id", "similarity", "category", "summary"})
        _, c, _ = self.post(U3, "보스 음악 진짜 좋다 소름 돋음 ㅠㅠ")
        self.assertEqual(c["category"], "praise")
        self.assertFalse(any(s["request_id"] == U1 for s in c["similar_feedback"]))

    def test_03_idempotency_and_conflict(self):
        _, a, _ = self.post(U1, BUG)
        st, b, _ = self.post(U1, BUG)
        self.assertEqual((st, b["created_at"]), (200, a["created_at"]))
        st, b, _ = self.post(U1, "완전히 다른 내용입니다")
        self.assertEqual((st, b["error"]["code"]), (409, "REQUEST_ID_CONFLICT"))

    def test_04_error_requests(self):
        st, b, _ = self.post(U4, "   "); self.assertEqual((st, b["error"]["code"]), (400, "EMPTY_INPUT"))
        st, b, _ = self.post(U4, "가" * 2001); self.assertEqual((st, b["error"]["code"]), (400, "INPUT_TOO_LONG"))
        r = self.inf.lambda_handler({**event("POST", "/feedback/analyze"), "body": "{bad json"}, None)
        self.assertEqual(r["statusCode"], 400)
        st, b, _ = self.post("not-a-uuid", "x"); self.assertEqual((st, b["error"]["code"]), (400, "INVALID_REQUEST"))
        st, b, _ = self.post(U4, BUG, groups="user"); self.assertEqual((st, b["error"]["code"]), (403, "FORBIDDEN"))
        self.assertEqual(self.inf.lambda_handler({"httpMethod": "OPTIONS"}, None)["statusCode"], 200)

    def test_05_email_phone_masked_before_storage(self):
        st, b, _ = self.post("550e8400-e29b-41d4-a716-446655440009", "문의는 test@abc.com 또는 010-1234-5678 로 주세요. 결제가 안 돼요.")
        self.assertEqual(st, 200, b)
        item = boto3.resource("dynamodb").Table("afterplay-feedback").get_item(Key={"request_id": "550e8400-e29b-41d4-a716-446655440009"})["Item"]
        self.assertNotIn("test@abc.com", item["input"]); self.assertNotIn("010-1234", item["input"])

    def test_01b_fine_tuned_classifier_used_when_present(self):
        from core import e5_engine
        eng = e5_engine.get_engine()
        if not os.path.exists(os.path.join(os.getenv("FT_MODEL_DIR", "/nonexistent"), "model.onnx")):
            self.skipTest("FT_MODEL_DIR not set: using the numpy hybrid fallback")
        self.assertIsNotNone(eng.ft)
        r = e5_engine.analyze("보스 클리어했는데 문이 안 열려요")
        self.assertAlmostEqual(sum(r["category_probabilities"].values()), 1.0, places=2)
        self.assertEqual(r["category"], "bug_report")

    def test_06_crud(self):
        for rid, text in ((U1, BUG), (U3, "보스 음악 진짜 좋다 소름 돋음 ㅠㅠ")):
            self.post(rid, text)
        crud = load("crud")
        r = crud.lambda_handler(event("GET", "/feedback", params={"limit": "10"}), None); b = json.loads(r["body"])
        self.assertEqual(r["statusCode"], 200); self.assertGreaterEqual(b["count"], 2)
        self.assertFalse(any("sentiment" in k for k in b["items"][0]), b["items"][0])
        self.assertIn("category_confidence", b["items"][0])
        r = crud.lambda_handler(event("GET", "/feedback", params={"category": "praise"}), None); b = json.loads(r["body"])
        self.assertTrue(b["items"] and all(i["category"] == "praise" for i in b["items"]))
        r = crud.lambda_handler(event("GET", "/feedback", params={"sentiment": "negative"}), None)
        self.assertEqual(r["statusCode"], 200)                                     # unknown param is ignored, not an error
        r = crud.lambda_handler(event("GET", "/feedback/" + U1, path_params={"request_id": U1}), None); d = json.loads(r["body"])
        self.assertEqual(r["statusCode"], 200); self.assertEqual(d["input"], BUG)
        self.assertNotIn("embedding_b64", d); self.assertNotIn("input_hash", d)
        r = crud.lambda_handler(event("PATCH", "/feedback/" + U1, {"category": "feature_request", "needs_review": False, "revision": d["revision"]}, path_params={"request_id": U1}), None); p = json.loads(r["body"])
        self.assertEqual(r["statusCode"], 200, p); self.assertEqual((p["category"], p["revision"], p["manually_modified"]), ("feature_request", d["revision"] + 1, True))
        self.assertNotIn("sentiment", p)
        self.assertEqual(p["category_review"]["label"], "feature_request")
        self.assertEqual(p["category_review"]["reviewed_by"], "u")
        self.assertEqual(p["category_review"]["revision"], p["revision"])
        self.assertNotIn("sentiment_review", p)
        r = crud.lambda_handler(event("GET", "/feedback", params={"category_reviewed": "true"}), None)
        self.assertEqual(r["statusCode"], 200)
        self.assertEqual([item["request_id"] for item in json.loads(r["body"])["items"]], [U1])
        r = crud.lambda_handler(event("PATCH", "/feedback/" + U1, {"category": "praise", "revision": d["revision"]}, path_params={"request_id": U1}), None)
        self.assertEqual((r["statusCode"], json.loads(r["body"])["error"]["code"]), (409, "REVISION_CONFLICT"))
        r = crud.lambda_handler(event("PATCH", "/feedback/" + U1, {"sentiment": "positive", "revision": 2}, path_params={"request_id": U1}), None)
        self.assertEqual(r["statusCode"], 400)                                     # sentiment is no longer accepted
        r = crud.lambda_handler(event("GET", "/feedback/550e8400-e29b-41d4-a716-4466554400ff", path_params={"request_id": "550e8400-e29b-41d4-a716-4466554400ff"}), None)
        self.assertEqual(r["statusCode"], 404)
        item = boto3.resource("dynamodb").Table("afterplay-feedback").get_item(Key={"request_id": U1})["Item"]
        self.assertEqual(item["original_prediction"]["category"], "bug_report")    # original prediction is preserved
        self.assertIsNone(item.get("category_confidence"))                          # model confidence cleared after human edit

    def test_07_async_submission(self):
        inference = load("inference")
        rid = "550e8400-e29b-41d4-a716-446655440017"
        request = event("POST", "/feedback/analyze", {"request_id": rid, "input": BUG})
        request["stageVariables"] = {"async_analysis": "true"}
        table = boto3.resource("dynamodb").Table("afterplay-feedback")

        for _ in range(2):
            submitted = inference.lambda_handler(request, None)
            self.assertEqual(submitted["statusCode"], 202)
            self.assertEqual(json.loads(submitted["body"]), {"request_id": rid, "status": "submitted"})
        self.assertNotIn("created_sort_key", table.get_item(Key={"request_id": rid})["Item"])

        change = {"Records": [{"eventSource": "aws:dynamodb", "eventName": "INSERT", "dynamodb": {
            "NewImage": {"request_id": {"S": rid}, "status": {"S": "submitted"}},
        }}]}
        inference.lambda_handler(change, None)
        completed = table.get_item(Key={"request_id": rid})["Item"]
        self.assertEqual((completed["status"], completed["category"]), ("completed", "bug_report"))
        self.assertIn("submitted_at", completed)
        inference.lambda_handler(change, None)
        self.assertEqual(table.get_item(Key={"request_id": rid})["Item"], completed)
        self.assertEqual(inference.lambda_handler(request, None)["statusCode"], 200)

        request["body"] = json.dumps({"request_id": rid, "input": "완전히 다른 내용입니다"})
        self.assertEqual(inference.lambda_handler(request, None)["statusCode"], 409)


if __name__ == "__main__":
    unittest.main(verbosity=2)
