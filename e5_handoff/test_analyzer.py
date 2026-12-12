import json, os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5_engine
from e5_embed import E5


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = e5_engine.get_engine()

    def test_embedding_384_unit(self):
        v = E5(model_file=e5_engine.MODEL_FILE).encode(["테스트 문장"])
        self.assertEqual(v.shape, (1, 384)); self.assertAlmostEqual(float(np.linalg.norm(v[0])), 1.0, places=3)

    def test_classes(self):
        cases = {"보스전에서 회피 버튼을 누르면 캐릭터가 멈춰버립니다.": "bug_report",
                 "인벤 자동정렬 기능 추가해주세요.": "feature_request",
                 "보스 음악 진짜 좋다 소름 돋음": "praise",
                 "체험판 다운로드 링크 어디서 받나요?": "other"}
        for text, exp in cases.items():
            self.assertEqual(e5_engine.analyze(text)["category"], exp, text)

    def test_evidence_summary_keywords_are_verbatim(self):
        text = "보스전에서 회피 버튼을 누르면 캐릭터가 멈춰버립니다. 재접속해도 진행이 불가능합니다."
        r = e5_engine.analyze(text)
        self.assertIn(r["evidence"], text); self.assertIn(r["summary"], text)
        self.assertLessEqual(len(r["keywords"]), 3)
        for k in r["keywords"]:
            self.assertIn(k, text)

    def test_similar_search_and_embedding_roundtrip(self):
        a = e5_engine.analyze("좁은 길에서 굴렀더니 벽에 박혀서 못 움직임")
        b = e5_engine.analyze("보스 브금 진짜 좋다")
        recs = [{"request_id": "A", "input": "벽에 끼어서 움직일 수 없어요", "category": "bug_report", "embedding_b64": e5_engine.analyze("벽에 끼어서 움직일 수 없어요")["embedding_b64"]},
                {"request_id": "B", "input": "보스 음악 좋아요", "category": "praise", "embedding_b64": b["embedding_b64"]}]
        r = e5_engine.analyze("구르기 하다가 지형에 갇혀서 조작이 안 돼요", recs)
        self.assertEqual(r["similar_feedback"][0]["id"], "A")

    def test_classifier_numpy_matches_contract(self):
        from classifier_np import Classifier, char_wb_ngrams
        self.assertEqual(char_wb_ngrams("ab")[:3], [" a", "ab", "b "])
        c = Classifier()
        r = e5_engine.analyze("보스전에서 캐릭터가 멈춰요")
        self.assertAlmostEqual(sum(r["category_probabilities"].values()), 1.0, places=2)
        self.assertGreaterEqual(r["category_confidence"], 0.25)
        self.assertEqual(c.centroids.shape, (4, 384))

    def test_short_or_garbage_input_goes_to_review(self):
        for s in ["ㅋㅋ", "😀😀", "?"]:
            self.assertTrue(e5_engine.analyze(s)["needs_review"], s)

    def test_no_sentiment_fields(self):
        r = e5_engine.analyze("조작이 너무 불편해요")
        self.assertFalse(any("sentiment" in k for k in r))

    def test_empty_keywords_ok(self):
        self.assertIsInstance(e5_engine.analyze("ㅋㅋㅋㅋ")["keywords"], list)


if __name__ == "__main__":
    unittest.main()
