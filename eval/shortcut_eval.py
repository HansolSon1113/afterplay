"""Shortcut (content-destruction) test for the deployed classifier, inference only.

Idea: replace r% of the words (eojeol, space-separated) of each TEST4 sentence with words taken from
sentences of ANOTHER category. If the model really reads the content, keeping the original answer should
get rarer as r grows, and it should not keep the original answer confidently once every cue word of the
original category is gone. If it still does, the score leans on something other than the content.

Three steps, run in order. Each step writes a file; the spec and variants are fixed BEFORE any scoring.
  python eval/shortcut_eval.py prepare                 # cue lexicon + all variants -> shortcut_spec_test4.json, shortcut_variants_test4.json
  python eval/shortcut_eval.py run --game-id game_xxx  # invoke the inference Lambda directly (sync), 20 threads
  python eval/shortcut_eval.py report                  # summary + bootstrap CI (by original sentence) -> results_shortcut_test4_<tag>.json

Notes
- Cue words are chosen from the TRAINING sentences only (representative_100 + test2_60 + test3_116), never from
  TEST4 and never from the model: 2-character sequences with a high log-odds z-score for one category.
- 44 sentences x 20 variants is NOT 880 independent samples. Confidence intervals resample the 44 sentences.
- Each request is stored in DynamoDB under --game-id. Delete them afterwards (project_id = game id).
"""
import argparse, collections, concurrent.futures as cf, json, math, os, random, re, threading, time, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = ["bug_report", "feature_request", "praise", "other"]
LEVELS = [0.3, 0.5, 0.7, 0.9, 1.0]
REPEATS = 20
SEED = 20261213
CONF_THRESHOLD = 0.70          # needs_review threshold of the deployed classifier (fixed before TEST4)
TRAIN_FILES = ["representative_100.json", "test2_60.json", "test3_116.json"]
TEST_FILE = "test4_44.json"
SPEC = os.path.join(HERE, "shortcut_spec_test4.json")
VARIANTS = os.path.join(HERE, "shortcut_variants_test4.json")
RAW = os.path.join(HERE, "shortcut_raw_test4.jsonl")

STRIP = re.compile(r"[^0-9A-Za-z가-힣]")


def units(word):
    """Cue units of a word: every 2-character sequence after removing punctuation/emoji/laughter jamo."""
    w = STRIP.sub("", word).lower()
    return {w[i:i + 2] for i in range(len(w) - 1)}


def label_of(x):
    return x.get("expected_category") or x.get("category")


def build_lexicon(train):
    """Log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008), one category vs the rest."""
    counts = {c: collections.Counter() for c in CATS}
    for x in train:
        for u in set().union(*(units(w) for w in x["text"].split())):     # document frequency
            counts[label_of(x)][u] += 1
    total = collections.Counter()
    for c in CATS:
        total.update(counts[c])
    a0 = sum(total.values())
    lex = {}
    for c in CATS:
        rest = total - counts[c]
        n1, n2 = sum(counts[c].values()), sum(rest.values())
        scored = []
        for u, y1 in counts[c].items():
            if y1 < 3:
                continue
            y2, a = rest[u], total[u]
            d = (math.log((y1 + a) / (n1 + a0 - y1 - a)) - math.log((y2 + a) / (n2 + a0 - y2 - a)))
            z = d / math.sqrt(1 / (y1 + a) + 1 / (y2 + a))
            if z >= 1.645:
                scored.append((round(z, 3), u, y1, y2))
        lex[c] = sorted(scored, reverse=True)
    return lex


def cues_in(words, cue_set):
    return sorted(set().union(*(units(w) for w in words)) & cue_set) if words else []


def prepare(_):
    train = [x for f in TRAIN_FILES for x in json.load(open(os.path.join(HERE, f), encoding="utf-8"))]
    test = json.load(open(os.path.join(HERE, TEST_FILE), encoding="utf-8"))
    lex = build_lexicon(train)
    cue = {c: {u for _, u, _, _ in lex[c]} for c in CATS}
    pool = {c: [w for x in test if x["expected_category"] == c for w in x["text"].split()] for c in CATS}
    rng = random.Random(SEED)
    variants = []
    for x in test:
        words, y = x["text"].split(), x["expected_category"]
        variants.append({"vid": f"{x['test_id']}|0.0|0", "test_id": x["test_id"], "expected": y, "level": 0.0,
                         "rep": 0, "donor": None, "text": x["text"], "replaced": 0, "n_words": len(words),
                         "cues_left": cues_in(words, cue[y])})
        for r in LEVELS:
            k = len(words) if r == 1.0 else max(1, math.ceil(r * len(words)))
            for j in range(REPEATS):
                donor = rng.choice([c for c in CATS if c != y])
                pos = set(rng.sample(range(len(words)), k))
                donor_words = rng.sample(pool[donor], min(k, len(pool[donor])))
                while len(donor_words) < k:
                    donor_words.append(rng.choice(pool[donor]))
                it = iter(donor_words)
                new = [next(it) if i in pos else w for i, w in enumerate(words)]
                variants.append({"vid": f"{x['test_id']}|{r}|{j}", "test_id": x["test_id"], "expected": y, "level": r,
                                 "rep": j, "donor": donor, "text": " ".join(new)[:2000], "replaced": k,
                                 "n_words": len(words), "cues_left": cues_in(new, cue[y])})
    spec = {"created": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED, "levels": LEVELS, "repeats": REPEATS,
            "conf_threshold": CONF_THRESHOLD, "train_files": TRAIN_FILES, "test_file": TEST_FILE,
            "unit": "every 2-char sequence inside an eojeol after removing non [0-9A-Za-z가-힣]",
            "lexicon_rule": "document freq >= 3 in the category and log-odds z >= 1.645 (one-sided 95%; one vs rest, Dirichlet prior)",
            "replacement_rule": "k = ceil(r*n) word positions (all at r=1.0) replaced by words sampled from TEST4 sentences "
                                "of one other category chosen uniformly; the sentence's own category never donates",
            "cue_lexicon": {c: [{"unit": u, "z": z, "in_cat": a, "in_rest": b} for z, u, a, b in lex[c]] for c in CATS}}
    json.dump(spec, open(SPEC, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(variants, open(VARIANTS, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("cue units:", {c: len(cue[c]) for c in CATS})
    for c in CATS:
        print(f"  {c:16}", ", ".join(u for _, u, _, _ in lex[c][:15]))
    print("variants:", len(variants), "| sentences with >=1 cue of their own category:",
          sum(1 for v in variants if v["level"] == 0 and v["cues_left"]), "/", len(test))
    print("saved", SPEC, VARIANTS)


def run(a):
    import boto3
    from botocore.config import Config
    variants = json.load(open(VARIANTS, encoding="utf-8"))
    done = set()
    if os.path.exists(RAW):
        done = {json.loads(l)["vid"] for l in open(RAW, encoding="utf-8") if l.strip()}
    todo = [v for v in variants if v["vid"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(done)} already scored, {len(todo)} to go, {a.workers} workers")
    cli = boto3.client("lambda", region_name=a.region,
                       config=Config(read_timeout=300, retries={"max_attempts": 6, "mode": "adaptive"},
                                     max_pool_connections=a.workers + 4))
    lock, out = threading.Lock(), open(RAW, "a", encoding="utf-8")
    t0, n = time.time(), [0]

    def one(v):
        for attempt in range(4):
            event = {"httpMethod": "POST", "isBase64Encoded": False, "path": "/feedback/analyze",
                     "resource": "/feedback/analyze",
                     "requestContext": {"authorizer": {"claims": {"sub": "shortcut-eval", "cognito:groups": "admin"}}},
                     "body": json.dumps({"request_id": str(uuid.uuid4()), "input": v["text"], "game_id": a.game_id},
                                        ensure_ascii=False)}
            try:
                res = json.loads(cli.invoke(FunctionName=a.function, Payload=json.dumps(event).encode())["Payload"].read())
                body = json.loads(res["body"]) if isinstance(res.get("body"), str) else (res.get("body") or {})
                if res.get("statusCode") == 200:
                    break
            except Exception as e:  # noqa: BLE001
                res, body = {"statusCode": None}, {"error": str(e)[:200]}
            time.sleep(2 * (attempt + 1))
        row = {"vid": v["vid"], "http": res.get("statusCode"), "predicted": body.get("category"),
               "confidence": body.get("category_confidence"), "probabilities": body.get("category_probabilities"),
               "needs_review": body.get("needs_review"), "model_version": body.get("model_version"),
               "request_id": body.get("request_id"), "error": body.get("error")}
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush(); n[0] += 1
            if n[0] % 100 == 0 or n[0] == len(todo):
                el = time.time() - t0
                print(f"  {n[0]}/{len(todo)}  {el/60:.1f} min  ~{el/n[0]*(len(todo)-n[0])/60:.1f} min left", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    out.close()


def boot(per_sentence, iters=2000, seed=SEED):
    ids = sorted(per_sentence)
    if not ids:
        return None
    vals = [per_sentence[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(vals) for _ in ids) / len(ids) for _ in range(iters))
    return [round(means[int(0.025 * iters)], 3), round(means[int(0.975 * iters) - 1], 3)]


def report(a):
    variants = {v["vid"]: v for v in json.load(open(VARIANTS, encoding="utf-8"))}
    raw = {}
    for l in open(RAW, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); raw[r["vid"]] = r
    rows = [{**variants[k], **raw[k]} for k in variants if k in raw]
    failed = [r for r in rows if r["http"] != 200 or not r["predicted"]]
    ok = [r for r in rows if r not in failed]

    def stats(sub):
        if not sub:
            return {"n": 0}
        by = collections.defaultdict(list)
        for r in sub:
            by[r["test_id"]].append(r)
        keep = {t: sum(r["predicted"] == r["expected"] for r in rs) / len(rs) for t, rs in by.items()}
        keep_conf = {t: sum(r["predicted"] == r["expected"] and r["confidence"] >= CONF_THRESHOLD for r in rs) / len(rs)
                     for t, rs in by.items()}
        follow = {}
        for t, rs in by.items():
            ds = [r for r in rs if r["donor"]]
            if ds:
                follow[t] = sum(r["predicted"] == r["donor"] for r in ds) / len(ds)
        return {"n": len(sub), "sentences": len(by),
                "keeps_original": round(sum(keep.values()) / len(keep), 3), "keeps_original_ci95": boot(keep),
                "keeps_original_confident": round(sum(keep_conf.values()) / len(keep_conf), 3),
                "keeps_original_confident_ci95": boot(keep_conf),
                "follows_donor": round(sum(follow.values()) / len(follow), 3) if follow else None,
                "follows_donor_ci95": boot(follow) if follow else None,
                "mean_confidence": round(sum(r["confidence"] for r in sub) / len(sub), 3),
                "needs_review_rate": round(sum(bool(r["needs_review"]) for r in sub) / len(sub), 3)}

    levels = [0.0] + LEVELS
    summary = {"tag": a.tag, "test_file": TEST_FILE, "requests": len(rows), "failed": len(failed),
               "model_versions": sorted({r["model_version"] for r in ok if r["model_version"]}),
               "by_level": {}, "cue_words_all_gone_by_level": {}, "cue_words_left_by_level": {}}
    had_cue = {r["test_id"] for r in ok if r["level"] == 0.0 and r["cues_left"]}
    for lv in levels:
        sub = [r for r in ok if r["level"] == lv]
        summary["by_level"][str(lv)] = stats(sub)
        if lv > 0:
            s2 = [r for r in sub if r["test_id"] in had_cue]
            summary["cue_words_all_gone_by_level"][str(lv)] = stats([r for r in s2 if not r["cues_left"]])
            summary["cue_words_left_by_level"][str(lv)] = stats([r for r in s2 if r["cues_left"]])
    gone_all = [r for r in ok if r["level"] > 0 and r["test_id"] in had_cue and not r["cues_left"]]
    summary["cue_words_all_gone_pooled"] = stats(gone_all)
    summary["sentences_with_own_cue_at_start"] = len(had_cue)
    base = [r for r in ok if r["level"] == 0.0]
    summary["original_accuracy"] = round(sum(r["predicted"] == r["expected"] for r in base) / max(1, len(base)), 4)
    path = os.path.join(HERE, f"results_shortcut_test4_{a.tag}.json")
    json.dump({"summary": summary, "rows": rows}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prepare")
    r = sp.add_parser("run")
    r.add_argument("--game-id", required=True)
    r.add_argument("--function", default="afterplay-inference")
    r.add_argument("--region", default="ap-northeast-2")
    r.add_argument("--workers", type=int, default=20)
    r.add_argument("--limit", type=int, default=0)
    rp = sp.add_parser("report")
    rp.add_argument("--tag", default=time.strftime("%Y%m%d"))
    a = ap.parse_args()
    {"prepare": prepare, "run": run, "report": report}[a.cmd](a)
