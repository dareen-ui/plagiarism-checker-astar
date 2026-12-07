# Plagiarism Checker Using A* Search

A course project for **SC370 Artificial Intelligence**, *Problem Solving Using an AI Algorithm* (Group 2).

The program compares a submitted text with a source text, word by word, and reports how similar they are. It treats the comparison as a search problem: **A\*** finds the cheapest way to turn one text into the other, and a low cost means the texts are similar.

## How it works

| Part | Definition |
|---|---|
| State | `(i, j)`: the first `i` words of the source and the first `j` words of the submission are aligned |
| Initial state | `(0, 0)` |
| Goal | `(n, m)`, where `n` and `m` are the word counts |
| Actions | MATCH (cost 0), SUBSTITUTE (cost 1), DELETE (cost 1), INSERT (cost 1) |
| Heuristic | `h(i, j) = abs((n - i) - (m - j))`, which is admissible, so A\* returns the optimal cost |

Similarity is `1 - cost / max(n, m)`. The team chose these thresholds:

- **70% or more**: PLAGIARIZED
- **40% to 70%**: PARTLY SIMILAR
- **Under 40%**: ORIGINAL

## Requirements

Python 3. Only the standard library is used, so there is nothing to install.

## Run it

```bash
python plagiarism_checker.py                # the three test texts
python plagiarism_checker.py --experiment   # A* vs Uniform-Cost Search
python -m unittest -v                       # 5 tests
```

## Results

| Test | Edit cost | Nodes expanded (A\*) | Similarity | Verdict |
|---|---|---|---|---|
| Copied | 0 | 11 | 100% | PLAGIARIZED |
| Modified (2 words changed) | 2 | 21 | 82% | PLAGIARIZED |
| Different | 12 | 83 | 0% | ORIGINAL |

A\* compared with Uniform-Cost Search (UCS, which is A\* with `h = 0`) on generated texts:

| Words | A\* nodes | UCS nodes | Same cost |
|---|---|---|---|
| 10 | 27 | 55 | Yes |
| 25 | 43 | 63 | Yes |
| 50 | 334 | 621 | Yes |
| 100 | 1042 | 2070 | Yes |
| 200 | 3549 | 6923 | Yes |

A\* expands about half as many nodes as UCS and always finds the same cost.

## Files

- `plagiarism_checker.py`: the program
- `test_plagiarism_checker.py`: unit tests

## Code references

- **aima-python** by aimacode (MIT License), `search4e`: https://github.com/aimacode/aima-python. The search framework (`Problem`, `Node`, `expand`, `PriorityQueue`, `best_first_search`, `astar_search`, `uniform_cost_search`) is adapted from it.
- **minSH** by P. Ivanov: https://github.com/pesho-ivanov/minSH. The idea of edit distance as a shortest path from `(0, 0)` to `(n, m)`.
- S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed.

Our changes: word-level actions and costs, the heuristic for words, node counting, preprocessing, the similarity score and verdict, the test texts and the A\* vs UCS experiment.

## Author

Uploaded by Dareen Al-Alyani. This was a group project for SC370 Artificial Intelligence.
