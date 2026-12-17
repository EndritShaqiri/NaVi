import unittest

from navisec.tokenize import assistant_labels


class TokenMaskTests(unittest.TestCase):
    def test_only_assistant_contents_and_end_tokens(self):
        start, end = 10, 11
        assistant_header = [20, 21]
        ids = [start, 30, 21, 100, end, 21, start, 20, 21, 200, 201, end, 21]
        labels = assistant_labels(ids, start, end, assistant_header)
        self.assertEqual([index for index, value in enumerate(labels) if value != -100], [9, 10, 11])

    def test_rejects_unclosed(self):
        with self.assertRaises(ValueError):
            assistant_labels([10, 20, 21, 42], 10, 11, [20, 21])

    def test_every_assistant_turn_is_supervised(self):
        ids = [10, 30, 21, 100, 11, 21, 10, 20, 21, 200, 11, 21,
               10, 30, 21, 101, 11, 21, 10, 20, 21, 201, 11, 21]
        labels = assistant_labels(ids, 10, 11, [20, 21])
        self.assertEqual([value for value in labels if value != -100], [200, 11, 201, 11])

    def test_rejects_role_header_injection(self):
        with self.assertRaisesRegex(ValueError, "Nested"):
            assistant_labels([10, 30, 21, 10, 20, 21, 200, 11], 10, 11, [20, 21])


if __name__ == "__main__":
    unittest.main()
