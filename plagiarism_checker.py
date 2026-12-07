"""
Plagiarism Checker using A* Search  -  SC370 Artificial Intelligence (Group 2)

Idea: turn plagiarism checking into a search problem. A* finds the cheapest
word-by-word alignment between a source text A and a submitted text B.
The cheaper the alignment, the more similar (plagiarized) the texts are.

Code references
  [1] aimacode, aima-python (MIT License), search4e:
      https://github.com/aimacode/aima-python
      The search framework below (Problem, Node, expand, PriorityQueue,
      best_first_search, astar_search, uniform_cost_search) is adapted from it.
  [2] P. Ivanov, minSH - A* for edit distance alignment:
      https://github.com/pesho-ivanov/minSH
      Idea: edit distance = shortest path from (0, 0) to (len(A), len(B)).

Our changes: word-level actions and costs, an admissible heuristic for words,
counting expanded nodes, preprocessing, similarity score and verdict,
the three test texts, and the A* vs UCS experiment.

Formulation (A has n words, B has m words)
  State        : (i, j)  -> the first i words of A and first j words of B are aligned
  Initial state: (0, 0)
  Actions      : MATCH/SUBSTITUTE (i, j) -> (i+1, j+1)  cost 0 if same word, else 1
                 DELETE           (i, j) -> (i+1, j)    cost 1
                 INSERT           (i, j) -> (i, j+1)    cost 1
  Goal test    : state == (n, m)
  Heuristic    : h(i, j) = |(n - i) - (m - j)|   (admissible)

Usage
  python plagiarism_checker.py                 # run the three test texts
  python plagiarism_checker.py --experiment    # A* vs UCS: time and nodes
"""

import heapq
import math
import random
import re
import time


# ========================================================================
# Search framework - adapted from aima-python [1]
# ========================================================================
class Problem:
    """Abstract search problem: subclasses define actions and result."""
    def __init__(self, initial=None, goal=None):
        self.initial, self.goal = initial, goal

    def actions(self, state): raise NotImplementedError
    def result(self, state, action): raise NotImplementedError
    def is_goal(self, state): return state == self.goal
    def action_cost(self, s, action, s1): return 1
    def h(self, node): return 0


class Node:
    """A node in the search tree: state, parent, action and path cost g."""
    def __init__(self, state, parent=None, action=None, path_cost=0):
        self.state, self.parent, self.action, self.path_cost = state, parent, action, path_cost

    def __lt__(self, other): return self.path_cost < other.path_cost


failure = Node("failure", path_cost=math.inf)


def expand(problem, node):
    """Generate the child nodes of a node."""
    s = node.state
    for action in problem.actions(s):
        s1 = problem.result(s, action)
        cost = node.path_cost + problem.action_cost(s, action, s1)
        yield Node(s1, node, action, cost)


def path_actions(node):
    """The list of actions that led to this node."""
    if node.parent is None:
        return []
    return path_actions(node.parent) + [node.action]


class PriorityQueue:
    """A queue that always pops the item with the lowest key(item)."""
    def __init__(self, items=(), key=lambda x: x):
        self.key, self.items = key, []
        for item in items:
            self.add(item)

    def add(self, item):
        heapq.heappush(self.items, (self.key(item), item))

    def pop(self):
        return heapq.heappop(self.items)[1]

    def __len__(self):
        return len(self.items)


def best_first_search(problem, f):
    """Expand the node with the lowest f(node) first.
    Returns (goal node, number of nodes expanded)."""
    node = Node(problem.initial)
    frontier = PriorityQueue([node], key=f)        # open list
    reached = {problem.initial: node}              # best node found per state
    expanded = 0                                   # our addition, for evaluation
    while frontier:
        node = frontier.pop()
        if node.path_cost > reached[node.state].path_cost:
            continue                               # our addition: skip outdated entries
        if problem.is_goal(node.state):
            return node, expanded
        expanded += 1
        for child in expand(problem, node):
            s = child.state
            if s not in reached or child.path_cost < reached[s].path_cost:
                reached[s] = child
                frontier.add(child)
    return failure, expanded


def g(n):
    return n.path_cost


def astar_search(problem, h=None):
    """A*: expand the node with the lowest f(n) = g(n) + h(n)."""
    h = h or problem.h
    return best_first_search(problem, f=lambda n: g(n) + h(n))


def uniform_cost_search(problem):
    """UCS: expand the node with the lowest path cost g(n) (h = 0)."""
    return best_first_search(problem, f=g)


# ========================================================================
# Student 1 - Problem formulation
# ========================================================================
class AlignmentProblem(Problem):
    """Word-by-word alignment of source text A with submitted text B."""
    def __init__(self, A, B):
        super().__init__(initial=(0, 0), goal=(len(A), len(B)))
        self.A, self.B = A, B

    # ====================================================================
    # Student 2 - Heuristic
    # ====================================================================
    def h(self, node):
        """h(i, j) = |(n - i) - (m - j)|: the difference between the words
        left in A and in B. Each extra word needs at least one DELETE or
        INSERT (cost 1), so h never overestimates -> admissible -> optimal."""
        i, j = node.state
        return abs((len(self.A) - i) - (len(self.B) - j))

    # ====================================================================
    # Student 3 - Actions, result and cost (the successor function)
    # ====================================================================
    def actions(self, state):
        i, j = state
        acts = []
        if i < len(self.A) and j < len(self.B):
            acts.append("MATCH" if self.A[i] == self.B[j] else "SUBSTITUTE")
        if i < len(self.A):
            acts.append("DELETE")
        if j < len(self.B):
            acts.append("INSERT")
        return acts

    def result(self, state, action):
        i, j = state
        if action in ("MATCH", "SUBSTITUTE"):
            return (i + 1, j + 1)
        if action == "DELETE":
            return (i + 1, j)
        return (i, j + 1)                          # INSERT

    def action_cost(self, s, action, s1):
        return 0 if action == "MATCH" else 1


# ========================================================================
# Student 4 - Preprocessing and similarity
# ========================================================================
def preprocess(text):
    """Lowercase, remove punctuation, split into words."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return text.split()


def similarity(cost, A, B):
    """Similarity % = 1 - edit cost / length of the longer text."""
    longest = max(len(A), len(B))
    return 100.0 if longest == 0 else 100 * (1 - cost / longest)


def verdict(score):
    if score >= 70:
        return "PLAGIARIZED"
    if score >= 40:
        return "PARTLY SIMILAR"
    return "ORIGINAL"


def describe(problem, goal_node):
    """Turn the solution path into readable lines (e.g. 'substitute a -> b')."""
    lines, node = [], goal_node
    steps = []
    while node.parent is not None:
        steps.append((node.parent.state, node.action))
        node = node.parent
    for (i, j), act in reversed(steps):
        A, B = problem.A, problem.B
        if act == "MATCH":
            lines.append(f"   match       {A[i]}")
        elif act == "SUBSTITUTE":
            lines.append(f"   substitute  {A[i]} -> {B[j]}")
        elif act == "DELETE":
            lines.append(f"   delete      {A[i]}")
        else:
            lines.append(f"   insert      {B[j]}")
    return lines


def check(source, submitted, show_alignment=True):
    """Run the full pipeline on two texts and print the result."""
    A, B = preprocess(source), preprocess(submitted)
    problem = AlignmentProblem(A, B)
    goal_node, expanded = astar_search(problem)
    cost = goal_node.path_cost
    score = similarity(cost, A, B)
    print(f"Words: source = {len(A)}, submitted = {len(B)}")
    if show_alignment:
        print("\n".join(describe(problem, goal_node)))
    print(f"Edit cost = {cost} | nodes expanded = {expanded}")
    print(f"Similarity = {score:.0f}%  ->  {verdict(score)}")
    return score


# ========================================================================
# Student 5 - Evaluation
# ========================================================================
def run_experiment(lengths=(10, 25, 50, 100, 200), seed=1):
    """Measure time and nodes expanded for A* and UCS on texts of
    different lengths (B = A with about 20% of words changed)."""
    rng = random.Random(seed)
    vocab = ("ai data model student text word search state cost goal path "
             "node copy source write read test plan graph value time "
             "result task method user report work").split()
    print(f"{'Words':>6}{'A* nodes':>10}{'UCS nodes':>11}{'A* ms':>9}"
          f"{'UCS ms':>9}{'Same cost':>11}")
    rows = []
    for n in lengths:
        A = [rng.choice(vocab) for _ in range(n)]
        B = []
        for w in A:
            r = rng.random()
            if r < 0.08:
                continue                                      # word deleted
            B.append(rng.choice(vocab) if r < 0.16 else w)    # substituted / kept
            if rng.random() < 0.06:
                B.append(rng.choice(vocab))                   # word inserted
        problem = AlignmentProblem(A, B)
        t0 = time.perf_counter(); na, ea = astar_search(problem); ta = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); nu, eu = uniform_cost_search(problem); tu = (time.perf_counter() - t0) * 1000
        same = na.path_cost == nu.path_cost
        rows.append((n, ea, eu, ta, tu, same))
        print(f"{n:>6}{ea:>10}{eu:>11}{ta:>9.1f}{tu:>9.1f}{str(same):>11}")
    return rows


# ========================================================================
# Test texts (from the report)
# ========================================================================
SOURCE = ("Artificial intelligence helps universities detect copied work "
          "in student reports quickly")
TESTS = {
    "Test 1: Copied": "Artificial intelligence helps universities detect copied work in student reports quickly",
    "Test 2: Modified": "Artificial intelligence helps universities find copied work in student essays quickly",
    "Test 3: Different": "The football team won the national championship after a dramatic final match",
}

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--experiment":
        run_experiment()
    else:
        print("Source:", SOURCE, "\n")
        for name, text in TESTS.items():
            print("=" * 60)
            print(name)
            print("=" * 60)
            check(SOURCE, text, show_alignment=(name != "Test 1: Copied"))
            print()
