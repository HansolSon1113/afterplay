"""Local check of game registration (crud/) and game-key feedback ingestion (inference/)
against a fake DynamoDB (moto). The E5 engine is replaced by a stub, so no model is needed.
Run from the repo root:   python tests/test_games_local.py
Needs: pip install moto[dynamodb] boto3 pydantic
"""
import json, os, sys, types, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AWS_DEFAULT_REGION", "ap-northeast-2")
os.environ["AWS_ACCESS_KEY_ID"] = "test"; os.environ["AWS_SECRET_ACCESS_KEY"] = "test"
os.environ["TABLE_NAME"] = "afterplay-feedback"; os.environ["GAMES_TABLE_NAME"] = "afterplay-games"
os.environ["CORS_ORIGIN"] = "http://localhost:8000"

import boto3
from moto import mock_aws

OWN = ("config", "schemas", "handler", "services", "core", "repositories", "feedback_repository", "game_repository")


def load(pkg):
    for m in [m for m in sys.modules if m.split(".")[0] in OWN]:
        del sys.modules[m]
    sys.path[:] = [p for p in sys.path if not p.startswith(ROOT)]
    sys.path.insert(0, os.path.join(ROOT, pkg))
    import importlib
    return importlib.import_module("handler")


def stub_engine():
    """Stands in for core.e5_engine: records which candidates it was given."""
    seen = []

    def analyze(text, candidates=None):
        seen.append([c["request_id"] for c in candidates or []])
        return {"category": "bug_report", "category_confidence": 0.9,
                "category_probabilities": {"bug_report": 0.9, "feature_request": 0.04, "praise": 0.03, "other": 0.03},
                "keywords": ["보스"], "summary": text[:50], "evidence": text[:10], "needs_review": False,
                "embedding_b64": "", "similar_feedback": []}

    import core
    fake = types.ModuleType("core.e5_engine"); fake.analyze = analyze
    sys.modules["core.e5_engine"] = fake; core.e5_engine = fake
    return seen


def event(method, path, body=None, groups="admin", params=None, path_params=None, resource=None, headers=None):
    return {"httpMethod": method, "path": path, "resource": resource or path, "queryStringParameters": params,
            "pathParameters": path_params, "headers": headers,
            "requestContext": {"authorizer": {"claims": {"sub": "u", "cognito:groups": groups}}},
            "body": json.dumps(body, ensure_ascii=False) if body is not None else None, "isBase64Encoded": False}


def game_event(game_id, body, key, async_mode=True):
    e = {"httpMethod": "POST", "path": f"/games/{game_id}/feedback", "resource": "/games/{game_id}/feedback",
         "pathParameters": {"game_id": game_id}, "headers": {"X-Game-Key": key} if key else {},
         "requestContext": {}, "body": json.dumps(body, ensure_ascii=False), "isBase64Encoded": False}
    if async_mode:
        e["stageVariables"] = {"async_analysis": "true"}
    return e


def stream(rid):
    return {"Records": [{"eventSource": "aws:dynamodb", "eventName": "INSERT", "dynamodb": {
        "NewImage": {"request_id": {"S": rid}, "status": {"S": "submitted"}}}}]}


def make_tables():
    ddb = boto3.resource("dynamodb")
    ddb.create_table(TableName="afterplay-feedback", BillingMode="PAY_PER_REQUEST",
        KeySchema=[{"AttributeName": "request_id", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "request_id", "AttributeType": "S"}, {"AttributeName": "project_id", "AttributeType": "S"}, {"AttributeName": "created_sort_key", "AttributeType": "S"}],
        GlobalSecondaryIndexes=[{"IndexName": "ProjectCreatedAtIndex", "KeySchema": [{"AttributeName": "project_id", "KeyType": "HASH"}, {"AttributeName": "created_sort_key", "KeyType": "RANGE"}], "Projection": {"ProjectionType": "ALL"}}])
    ddb.create_table(TableName="afterplay-games", BillingMode="PAY_PER_REQUEST",
        KeySchema=[{"AttributeName": "game_id", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "game_id", "AttributeType": "S"}])


R = ["550e8400-e29b-41d4-a716-4466554401%02d" % i for i in range(20)]
BUG = "보스전에서 회피 버튼을 누르면 캐릭터가 멈춰버립니다."


class Games(unittest.TestCase):
    def setUp(self):
        self.mock = mock_aws(); self.mock.start(); make_tables()

    def tearDown(self):
        self.mock.stop()

    def crud(self, *args, **kw):
        r = load("crud").lambda_handler(event(*args, **kw), None)
        return r["statusCode"], json.loads(r["body"])

    def register(self, name="Dungeon Run"):
        st, g = self.crud("POST", "/games", {"name": name, "description": "QA 빌드"})
        self.assertEqual(st, 201, g)
        return g

    def test_01_register_list_update_rotate(self):
        g = self.register()
        self.assertRegex(g["game_id"], r"^game_[0-9a-f]{16}$")
        self.assertTrue(g["api_key"].startswith("apk_"))
        self.assertEqual((g["status"], g["api_key_hint"]), ("active", g["api_key"][-4:]))
        self.assertNotIn("api_key_hash", g)
        stored = boto3.resource("dynamodb").Table("afterplay-games").get_item(Key={"game_id": g["game_id"]})["Item"]
        self.assertNotIn(g["api_key"], json.dumps(stored))                         # only the hash is stored

        gp = {"game_id": g["game_id"]}
        st, d = self.crud("GET", "/games/" + g["game_id"], path_params=gp, resource="/games/{game_id}")
        self.assertEqual((st, d["name"]), (200, "Dungeon Run")); self.assertNotIn("api_key", d)
        st, lst = self.crud("GET", "/games")
        self.assertEqual((st, lst["count"]), (200, 1)); self.assertNotIn("api_key_hash", lst["items"][0])
        st, u = self.crud("PATCH", "/games/x", {"status": "disabled"}, path_params=gp, resource="/games/{game_id}")
        self.assertEqual((st, u["status"]), (200, "disabled"))
        st, k = self.crud("POST", "/games/x/api-key", path_params=gp, resource="/games/{game_id}/api-key")
        self.assertEqual(st, 200); self.assertNotEqual(k["api_key"], g["api_key"])

    def test_06_delete_game(self):
        g = self.register(); gid = g["game_id"]; gp = {"game_id": gid}
        st, d = self.crud("DELETE", "/games/x", path_params=gp, resource="/games/{game_id}", groups="user")
        self.assertEqual(st, 403)
        st, d = self.crud("DELETE", "/games/x", path_params=gp, resource="/games/{game_id}")
        self.assertEqual((st, d["deleted"]), (200, True))
        self.assertEqual(self.crud("GET", "/games")[1]["count"], 0)
        st, b = self.crud("DELETE", "/games/x", path_params=gp, resource="/games/{game_id}")
        self.assertEqual((st, b["error"]["code"]), (404, "GAME_NOT_FOUND"))
        r = load("inference").lambda_handler(game_event(gid, {"request_id": "6f1c2a8e-3b4d-4e5f-8a9b-0c1d2e3f4a5b", "input": "보스전에서 멈춰요"}, g["api_key"]), None)
        self.assertIn(r["statusCode"], (401, 404))                                 # deleted game's key no longer works

    def test_02_registry_errors(self):
        self.assertEqual(self.crud("POST", "/games", {"name": "  "})[0], 400)
        self.assertEqual(self.crud("POST", "/games", {"name": "a", "api_key": "x"})[0], 400)
        self.assertEqual(self.crud("POST", "/games", {"name": "a"}, groups="user")[0], 403)
        missing = {"game_id": "game_0000000000000000"}
        st, b = self.crud("GET", "/games/x", path_params=missing, resource="/games/{game_id}")
        self.assertEqual((st, b["error"]["code"]), (404, "GAME_NOT_FOUND"))
        st, b = self.crud("PATCH", "/games/x", {"status": "deleted"}, path_params=missing, resource="/games/{game_id}")
        self.assertEqual(st, 400)
        st, b = self.crud("GET", "/games/x", path_params={"game_id": "../etc"}, resource="/games/{game_id}")
        self.assertEqual(st, 400)

    def test_03_game_ingestion_async(self):
        g = self.register(); gid = g["game_id"]
        inf = load("inference"); seen = stub_engine()
        body = {"request_id": R[0], "input": BUG, "context": {"build_version": "0.3.1", "platform": "PC", "scene": "Boss_02"}}
        r = inf.lambda_handler(game_event(gid, body, g["api_key"]), None)
        self.assertEqual(r["statusCode"], 202, r["body"])
        self.assertIn("X-Game-Key", r["headers"]["Access-Control-Allow-Headers"])
        inf.lambda_handler(stream(R[0]), None)
        item = boto3.resource("dynamodb").Table("afterplay-feedback").get_item(Key={"request_id": R[0]})["Item"]
        self.assertEqual((item["status"], item["project_id"]), ("completed", gid))
        self.assertEqual(item["game_context"], body["context"])

        # Same request again returns the stored result; the CRUD list filters by game.
        r = inf.lambda_handler(game_event(gid, body, g["api_key"]), None)
        out = json.loads(r["body"])
        self.assertEqual((r["statusCode"], out["game_id"], out["context"]["scene"]), (200, gid, "Boss_02"))
        st, lst = self.crud("GET", "/feedback", params={"game_id": gid})
        self.assertEqual([i["request_id"] for i in lst["items"]], [R[0]]); self.assertEqual(lst["items"][0]["game_id"], gid)
        st, lst = self.crud("GET", "/feedback")
        self.assertEqual(lst["count"], 0)                                          # default project is separate
        st, d = self.crud("GET", "/feedback/" + R[0], path_params={"request_id": R[0]})
        self.assertEqual((st, d["game_id"]), (200, gid))
        st, p = self.crud("PATCH", "/feedback/" + R[0], {"category": "praise", "revision": d["revision"]}, path_params={"request_id": R[0]})
        self.assertEqual(st, 200, p)

        # Similar-report candidates only come from the same game.
        other = self.register("Other Game")
        inf = load("inference"); seen = stub_engine()
        inf.lambda_handler(game_event(other["game_id"], {"request_id": R[1], "input": BUG}, other["api_key"]), None)
        inf.lambda_handler(stream(R[1]), None)
        inf.lambda_handler(game_event(gid, {"request_id": R[2], "input": BUG}, g["api_key"]), None)
        inf.lambda_handler(stream(R[2]), None)
        self.assertEqual(seen, [[], [R[0]]])

    def test_04_game_auth_errors(self):
        g = self.register(); gid = g["game_id"]
        inf = load("inference"); stub_engine()
        body = {"request_id": R[3], "input": BUG}

        def call(game_id, b, key):
            r = inf.lambda_handler(game_event(game_id, b, key), None)
            return r["statusCode"], json.loads(r["body"]).get("error", {}).get("code")

        self.assertEqual(call(gid, body, None), (401, "INVALID_GAME_KEY"))
        self.assertEqual(call(gid, body, "apk_wrong"), (401, "INVALID_GAME_KEY"))
        self.assertEqual(call("game_0000000000000000", body, g["api_key"]), (401, "INVALID_GAME_KEY"))
        self.assertEqual(call(gid, {**body, "game_id": "game_1111111111111111"}, g["api_key"]), (400, "GAME_ID_MISMATCH"))
        self.assertEqual(call(gid, {**body, "context": {"user_email": "a@b.c"}}, g["api_key"])[0], 400)
        self.assertEqual(call(gid, {"request_id": R[3], "input": "   "}, g["api_key"]), (400, "EMPTY_INPUT"))

        # Rotated key: the old one stops working.
        gp = {"game_id": gid}
        _, k = self.crud("POST", "/games/x/api-key", path_params=gp, resource="/games/{game_id}/api-key")
        inf = load("inference"); stub_engine()
        self.assertEqual(call(gid, body, g["api_key"]), (401, "INVALID_GAME_KEY"))
        self.assertEqual(call(gid, body, k["api_key"])[0], 202)

        # Disabled game is refused even with the right key.
        self.crud("PATCH", "/games/x", {"status": "disabled"}, path_params=gp, resource="/games/{game_id}")
        inf = load("inference"); stub_engine()
        self.assertEqual(call(gid, {**body, "request_id": R[4]}, k["api_key"]), (403, "GAME_DISABLED"))

        # The same request_id cannot be reused by another game.
        other = self.register("Other")
        inf = load("inference"); stub_engine()
        self.assertEqual(call(other["game_id"], body, other["api_key"]), (409, "REQUEST_ID_CONFLICT"))

    def test_05_admin_can_submit_for_a_game(self):
        g = self.register()
        inf = load("inference"); stub_engine()
        e = event("POST", "/feedback/analyze", {"request_id": R[5], "input": BUG, "game_id": g["game_id"]})
        e["stageVariables"] = {"async_analysis": "true"}
        self.assertEqual(inf.lambda_handler(e, None)["statusCode"], 202)
        item = boto3.resource("dynamodb").Table("afterplay-feedback").get_item(Key={"request_id": R[5]})["Item"]
        self.assertEqual(item["project_id"], g["game_id"])
        e = event("POST", "/feedback/analyze", {"request_id": R[6], "input": BUG, "game_id": "game_0000000000000000"})
        r = inf.lambda_handler(e, None)
        self.assertEqual((r["statusCode"], json.loads(r["body"])["error"]["code"]), (404, "GAME_NOT_FOUND"))
        e = event("POST", "/feedback/analyze", {"request_id": R[7], "input": BUG})
        e["stageVariables"] = {"async_analysis": "true"}
        self.assertEqual(inf.lambda_handler(e, None)["statusCode"], 202)
        item = boto3.resource("dynamodb").Table("afterplay-feedback").get_item(Key={"request_id": R[7]})["Item"]
        self.assertEqual(item["project_id"], "AFTERPLAY")                          # no game_id: default project


if __name__ == "__main__":
    unittest.main(verbosity=2)
