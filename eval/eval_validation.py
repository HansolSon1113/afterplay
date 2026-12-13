"""Classification evaluation for the deployed AFTERPLAY analyze endpoint.

Sends the 60 validation sentences (text only, no labels) and scores `category`.
Writes eval/results_<tag>.json and prints accuracy, per-class P/R/F1, macro-F1,
confusion matrix, misclassified items and latency.

Modes (pick one):
  --lambda NAME        invoke Lambda directly with boto3 (needs AWS creds for the account that owns it)
  --url URL --token T  call API Gateway: POST {URL}/feedback/analyze with Authorization: T
  --mock               no network; always predicts 'other' (only to test this script)

Examples:
  python eval/eval_validation.py --lambda afterplay-inference --region ap-northeast-2
  python eval/eval_validation.py --url https://xxx.execute-api.ap-northeast-2.amazonaws.com/prod --token <JWT>
"""
import argparse, collections, json, os, statistics, sys, time, uuid
import urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = ["bug_report", "feature_request", "praise", "other"]


def call_lambda(name, region, text):
    import boto3
    from botocore.config import Config
    cli = call_lambda.cli = getattr(call_lambda, "cli", None) or boto3.client(
        "lambda", region_name=region, config=Config(read_timeout=900, retries={"max_attempts": 0}))
    event = {"httpMethod": "POST", "isBase64Encoded": False,
             "requestContext": {"authorizer": {"claims": {"sub": "eval", "cognito:groups": "admin"}}},
             "body": json.dumps({"request_id": str(uuid.uuid4()), "input": text}, ensure_ascii=False)}
    out = json.loads(cli.invoke(FunctionName=name, Payload=json.dumps(event).encode())["Payload"].read())
    return out["statusCode"], json.loads(out["body"]) if isinstance(out.get("body"), str) else out.get("body")


def call_url(url, token, text):
    data = json.dumps({"request_id": str(uuid.uuid4()), "input": text}, ensure_ascii=False).encode()
    req = urllib.request.Request(url.rstrip("/") + "/feedback/analyze", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", token)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except ValueError:
            return e.code, {}


def f1_table(rows):
    cm = {t: collections.Counter() for t in CATS}
    for r in rows:
        cm[r["expected"]][r["predicted"] or "FAILED"] += 1
    out, f1s = {}, []
    for c in CATS:
        tp = cm[c][c]
        fp = sum(cm[o][c] for o in CATS if o != c)
        fn = sum(v for k, v in cm[c].items() if k != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * rc / (p + rc) if p + rc else 0.0
        out[c] = {"precision": round(p, 3), "recall": round(rc, 3), "f1": round(f, 3), "support": tp + fn}
        f1s.append(f)
    return out, sum(f1s) / len(f1s), cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda", dest="fn")
    ap.add_argument("--region", default="ap-northeast-2")
    ap.add_argument("--url")
    ap.add_argument("--token")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--data", default="validation_60.json", help="json in eval/ (or a path): list of {test_id,text,expected_category}")
    a = ap.parse_args()
    if not (a.fn or a.url or a.mock):
        ap.error("choose --lambda, --url or --mock")

    def invoke(text):
        if a.mock:
            return 200, {"category": "other", "needs_review": True, "model_version": "mock", "latency_ms": 0}
        return call_lambda(a.fn, a.region, text) if a.fn else call_url(a.url, a.token, text)

    dp = a.data if os.path.isabs(a.data) or os.path.exists(a.data) else os.path.join(HERE, a.data)
    items = json.load(open(dp, encoding="utf-8"))
    if not a.no_warmup and not a.mock:
        t = time.time(); s, _ = invoke("워밍업 요청입니다. 점수에 포함하지 않습니다.")
        print(f"warm-up: HTTP {s}, {time.time()-t:.1f}s (cold start included, excluded from scores)")

    rows = []
    for i, it in enumerate(items, 1):
        t = time.time(); status, body = invoke(it["text"]); wall = round((time.time() - t) * 1000)
        pred = body.get("category") if status == 200 and isinstance(body, dict) else None
        rows.append({"test_id": it["test_id"], "text": it["text"], "expected": it["expected_category"],
                     "predicted": pred, "http": status, "needs_review": (body or {}).get("needs_review"),
                     "model_version": (body or {}).get("model_version"),
                     "server_latency_ms": (body or {}).get("latency_ms"), "wall_ms": wall,
                     "error": (body or {}).get("error")})
        print(f"[{i:02d}/{len(items)}] {it['test_id']} exp={it['expected_category']:<16} pred={pred} ({wall} ms)")

    ok = [r for r in rows if r["predicted"]]
    acc = sum(r["predicted"] == r["expected"] for r in rows) / len(rows)
    per, macro, cm = f1_table(rows)
    walls = sorted(r["wall_ms"] for r in rows)
    summary = {"tag": a.tag, "n": len(rows), "data": os.path.basename(dp), "failed_requests": len(rows) - len(ok),
               "accuracy": round(acc, 4), "macro_f1": round(macro, 4), "per_class": per,
               "needs_review_rate": round(sum(bool(r["needs_review"]) for r in ok) / max(1, len(ok)), 3),
               "latency_ms": {"median": walls[len(walls)//2], "p95": walls[int(len(walls)*0.95)-1], "max": walls[-1]},
               "model_versions": sorted({r["model_version"] for r in ok if r["model_version"]})}
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nconfusion (rows=expected, cols=predicted)")
    cols = CATS + ["FAILED"]
    print(f"{'':<16}" + "".join(f"{c[:10]:>12}" for c in cols))
    for r_ in CATS:
        print(f"{r_:<16}" + "".join(f"{cm[r_][c]:>12}" for c in cols))
    wrong = [r for r in rows if r["predicted"] != r["expected"]]
    print(f"\nmisclassified ({len(wrong)}):")
    for r in wrong:
        print(f"  {r['test_id']} exp={r['expected']} pred={r['predicted']} http={r['http']} | {r['text']}")
    path = os.path.join(HERE, f"results_{a.tag}.json")
    json.dump({"summary": summary, "rows": rows}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nsaved", path)


if __name__ == "__main__":
    main()
