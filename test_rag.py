import unittest
from unittest.mock import patch
import rag


class RetrievalTests(unittest.TestCase):
    def test_overlap_and_tail(self):
        rows = list(rag.passages("notes.txt", b"a b c d e", 3, 1))
        self.assertEqual([r[2] for r in rows], ["a b c", "c d e"])

    def test_empty(self):
        with self.assertRaises(ValueError):
            rag.build([("blank.txt", b" ")])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            list(rag.passages("file.txt", b"sample", 3, 3))

    @patch("rag.embed", side_effect=[[[0, 2], [4, 0]], [[1, 0]]])
    def test_rank_after_serialization(self, mock):
        index, count = rag.build([("a.txt", b"Room"), ("b.txt", b"Laptop")])
        self.assertEqual(count, 2)
        self.assertEqual(rag.search(index, "Computer", 1), [("b.txt", 1, "Laptop", 1.0)])

    @patch("rag.post")
    def test_citation_bounds(self, post):
        hits = [("a.txt", 1, "72 hours", 0.8)]
        for text in ["72 hours [9]", "72 hours", "72 hours [0]"]:
            post.return_value = {"message": {"content": text}}
            self.assertIn("couldn't find", rag.answer("How long?", hits))
        post.return_value = {"message": {"content": "72 hours [1]"}}
        self.assertEqual(rag.answer("How long?", hits), "72 hours [1]")

    def test_bad_vectors(self):
        for vec in [[0, 0], [float("nan")]]:
            with self.assertRaises(ValueError):
                rag.unit(vec)


if __name__ == "__main__":
    unittest.main()
