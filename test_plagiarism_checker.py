"""Unit tests for plagiarism_checker.py  -  run:  python -m unittest -v"""
import unittest
from plagiarism_checker import (AlignmentProblem, Node, preprocess, similarity,
                                astar_search, uniform_cost_search, SOURCE, TESTS)


class TestPlagiarismChecker(unittest.TestCase):

    def test_preprocess(self):
        self.assertEqual(preprocess("Hello, World!"), ["hello", "world"])

    def test_match_costs_zero(self):
        p = AlignmentProblem(["a"], ["a"])
        self.assertEqual(p.actions((0, 0))[0], "MATCH")
        self.assertEqual(p.action_cost((0, 0), "MATCH", (1, 1)), 0)

    def test_heuristic_admissible(self):
        p = AlignmentProblem(["a", "b", "c", "d"], ["a"])
        self.assertLessEqual(p.h(Node((0, 0))), uniform_cost_search(p)[0].path_cost)

    def test_astar_matches_ucs(self):
        p = AlignmentProblem(preprocess("the cat sat on the mat"), preprocess("a cat sat on a mat today"))
        self.assertEqual(astar_search(p)[0].path_cost, uniform_cost_search(p)[0].path_cost)

    def test_three_texts(self):
        A = preprocess(SOURCE)
        scores = []
        for t in TESTS.values():
            B = preprocess(t)
            scores.append(similarity(astar_search(AlignmentProblem(A, B))[0].path_cost, A, B))
        self.assertEqual(round(scores[0]), 100)   # copied
        self.assertEqual(round(scores[1]), 82)    # modified
        self.assertLess(scores[2], 40)            # different


if __name__ == "__main__":
    unittest.main()
