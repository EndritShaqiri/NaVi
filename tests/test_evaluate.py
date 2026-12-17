import unittest

from navisec.evaluate import completed_tokens, parse_answer, parse_completed_answer, score
from navisec.prepare_eval import split_eval


class EvaluationTests(unittest.TestCase):
    def test_batched_eos_and_padding(self):
        self.assertEqual(completed_tokens([7, 2, 0, 0], [2, 3], 4), ([7, 2], False))
        self.assertEqual(completed_tokens([7, 8, 9, 3], [2, 3], 4), ([7, 8, 9, 3], False))
        self.assertEqual(completed_tokens([7, 8, 9, 4], [2, 3], 4), ([7, 8, 9, 4], True))

    def test_strict_last_line(self):
        self.assertEqual(parse_answer("cti_mcq", "Reason.\nB"), "B")
        self.assertIsNone(parse_answer("cti_mcq", "Reason.\nAnswer: B"))
        self.assertEqual(parse_answer("cti_rcm", "Reason.\nCWE-416"), "CWE-416")
        self.assertIsNone(parse_answer("cti_rcm", "CWE-416 or CWE-119"))
        self.assertEqual(parse_answer("seceval", "Reason.\nCA"), "AC")
        self.assertIsNone(parse_answer("seceval", "AA"))

    def test_scoring_counts_invalid_as_wrong(self):
        result = score([{"task": "cti_mcq", "parsed": "A", "answer": "A"},
                        {"task": "cti_mcq", "parsed": None, "answer": "B"}])
        self.assertEqual(result["cti_mcq"]["accuracy"], 0.5)
        self.assertEqual(result["cti_mcq"]["invalid"], 1)

    def test_completed_answer_respects_generation_mode(self):
        self.assertEqual(parse_completed_answer("cti_mcq", "B", truncated=False, thinking=False), "B")
        self.assertIsNone(parse_completed_answer("cti_mcq", "B", truncated=False, thinking=True))
        self.assertEqual(parse_completed_answer("cti_mcq", "<think>x</think>\nB", truncated=False, thinking=True), "B")
        self.assertIsNone(parse_completed_answer("cti_mcq", "B", truncated=True, thinking=False))

    def test_fixed_split(self):
        rows = [{"id": str(i)} for i in range(120)]
        a, b = split_eval(rows)
        self.assertEqual((len(a), len(b)), (100, 20))
        self.assertEqual(({item["id"] for item in a} & {item["id"] for item in b}), set())


if __name__ == "__main__":
    unittest.main()
