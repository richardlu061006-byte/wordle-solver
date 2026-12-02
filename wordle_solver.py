"""Wordle solvers built on decision-tree ideas.

* ``TreeSolver``   – ID3-style: each guess is the split with the highest information gain.
* ``VotingForest`` – an ensemble of randomized ID3 trees (random guess subsets, optional
                     bootstrap) that vote on the next guess.
* ``RFSolver``     – a scikit-learn RandomForestRegressor learns how many guesses a set of
                     remaining words will still take; the solver looks one guess ahead with it.
"""
from __future__ import annotations

import zlib
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
ANSWERS = (DATA / "answers.txt").read_text().split()
GUESSES = ANSWERS + (DATA / "other_words.txt").read_text().split()
N_ANS, N_GUESS = len(ANSWERS), len(GUESSES)
ALL = np.arange(N_GUESS)
WIN = 242                                   # pattern id of 🟩🟩🟩🟩🟩
_LETTERS = np.array([[ord(c) - 97 for c in w] for w in ANSWERS], dtype=np.int8)
_INDEX = {w: i for i, w in enumerate(GUESSES)}


# ----------------------------------------------------------------- feedback patterns
def feedback(guess: str, answer: str) -> int:
    """Wordle colours as a base-3 number (0 grey, 1 yellow, 2 green), handling repeats."""
    res, left = [0] * 5, Counter()
    for i in range(5):
        if guess[i] == answer[i]:
            res[i] = 2
        else:
            left[answer[i]] += 1
    for i in range(5):
        if res[i] == 0 and left[guess[i]] > 0:
            res[i], left[guess[i]] = 1, left[guess[i]] - 1
    return sum(v * 3 ** (4 - i) for i, v in enumerate(res))


def _pattern_block(guesses, answers):
    g = np.array([[ord(c) - 97 for c in w] for w in guesses], dtype=np.int8)[:, None, :]
    a = np.array([[ord(c) - 97 for c in w] for w in answers], dtype=np.int8)[None, :, :]
    G, A = g.shape[0], a.shape[1]
    green = g == a
    res = np.where(green, 2, 0).astype(np.int8)
    left = np.zeros((G, A, 26), dtype=np.int8)
    ii, jj = np.indices((G, A))
    gb = np.broadcast_to(g, (G, A, 5))
    ab = np.broadcast_to(a, (G, A, 5))
    for i in range(5):                                  # letters of the answer not matched green
        m = ~green[:, :, i]
        left[ii[m], jj[m], ab[:, :, i][m]] += 1
    for i in range(5):                                  # yellows, left to right
        L = gb[:, :, i]
        y = ~green[:, :, i] & (left[ii, jj, L] > 0)
        res[:, :, i][y] = 1
        left[ii[y], jj[y], L[y]] -= 1
    return (res.astype(np.int16) * np.array([81, 27, 9, 3, 1], dtype=np.int16)).sum(-1).astype(np.uint8)


def pattern_matrix(cache: Path = DATA / "patterns.npy") -> np.ndarray:
    """P[g, a] = feedback(GUESSES[g], ANSWERS[a]) for every guess × answer (12,972 × 2,315)."""
    if cache.exists():
        return np.load(cache)
    P = np.vstack([_pattern_block(GUESSES[i:i + 500], ANSWERS) for i in range(0, N_GUESS, 500)])
    np.save(cache, P)
    return P


P = pattern_matrix()


def to_emoji(p: int) -> str:
    digits = [(p // 3 ** (4 - i)) % 3 for i in range(5)]
    return "".join("⬛🟨🟩"[d] for d in digits)


def from_colors(s: str) -> int:
    """'gy..g' / 'GY--G' / '21002' → pattern id. g/2 = green, y/1 = yellow, anything else grey."""
    m = {"g": 2, "2": 2, "y": 1, "1": 1}
    return sum(m.get(c.lower(), 0) * 3 ** (4 - i) for i, c in enumerate(s))


# ----------------------------------------------------------------- split criterion
def info_gain(guesses: np.ndarray, cand: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Entropy (bits) of the feedback distribution = expected information gain of each guess."""
    sub = P[np.ix_(guesses, cand)].astype(np.int64) + 243 * np.arange(len(guesses))[:, None]
    w = None if weights is None else np.tile(weights, len(guesses))
    c = np.bincount(sub.ravel(), weights=w, minlength=243 * len(guesses)).reshape(len(guesses), 243)
    p = c / c.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0).sum(1)


def best_split(guesses, cand, weights=None):
    h = info_gain(guesses, cand, weights) + 1e-9 * np.isin(guesses, cand)   # tie → a possible answer
    return guesses[np.argmax(h)]


# ----------------------------------------------------------------- solvers
class Solver:
    name = "solver"

    def __init__(self):
        self.cache: dict[bytes, int] = {}

    def choose(self, cand: np.ndarray) -> int:
        if len(cand) <= 2:                     # just guess one of them
            return int(cand[0])
        key = cand.tobytes()
        if key not in self.cache:
            self.cache[key] = int(self._choose(cand))
        return self.cache[key]

    def _choose(self, cand):
        raise NotImplementedError


class TreeSolver(Solver):
    """Greedy ID3: split on the guess with maximum information gain."""
    name = "Decision tree (ID3)"

    def _choose(self, cand):
        return best_split(ALL, cand)


class VotingForest(Solver):
    """Randomized ID3 trees vote. Each tree sees a random `max_features` share of guesses
    (plus the remaining answers) and, if `bootstrap`, a bootstrap-reweighted candidate set."""

    def __init__(self, n_trees=25, max_features=0.3, bootstrap=False, seed=0):
        super().__init__()
        self.T, self.m, self.bootstrap, self.seed = n_trees, max_features, bootstrap, seed
        self.name = f"Voting forest (T={n_trees}, max_features={max_features}, bootstrap={bootstrap})"

    def _choose(self, cand):
        votes, base, m = Counter(), zlib.crc32(cand.tobytes()), int(self.m * N_GUESS)
        for t in range(self.T):
            rng = np.random.default_rng([self.seed, t, base])
            gs = np.union1d(rng.choice(N_GUESS, m, replace=False), cand)
            w = (np.bincount(rng.integers(len(cand), size=len(cand)), minlength=len(cand)).astype(float)
                 if self.bootstrap else None)
            votes[best_split(gs, cand, w)] += 1
        top = max(votes.values())
        tied = np.array([g for g, v in votes.items() if v == top])
        return best_split(tied, cand) if len(tied) > 1 else tied[0]


# shortlist of strong guesses (by first-move information gain) used to keep features fast
SHORTLIST = ALL[np.argsort(-info_gain(ALL, np.arange(N_ANS)))[:500]]
FEATURES = ["n_left", "log2_n_left", "best_gain_answers", "fixed_positions",
            "distinct_letters", "best_gain_shortlist", "exp_bucket_after_best", "max_bucket_after_best"]
_FEAT_CACHE: dict[bytes, list] = {}


def state_features(cand: np.ndarray) -> list:
    """Describe a set of still-possible answers."""
    key = cand.tobytes()
    if key in _FEAT_CACHE:
        return _FEAT_CACHE[key]
    n = len(cand)
    if n == 1:
        f = [1, 0.0, 0.0, 5, 5, 0.0, 1.0, 1]
    else:
        pool = np.union1d(SHORTLIST, cand)
        h = info_gain(pool, cand)
        g = pool[np.argmax(h)]
        b = np.bincount(P[g, cand], minlength=243)
        sub = _LETTERS[cand]
        f = [n, np.log2(n), info_gain(cand, cand).max(),
             int(sum(len(np.unique(sub[:, i])) == 1 for i in range(5))),
             len(np.unique(sub)), h.max(), (b ** 2).sum() / n, b.max()]
    _FEAT_CACHE[key] = f
    return f


def collect_states(solver: Solver, answers) -> tuple[np.ndarray, np.ndarray]:
    """Play `answers` with `solver`; every visited state (n>1) → guesses that were still needed."""
    X, y = [], []
    for a in answers:
        cand, states = np.arange(N_ANS), []
        while True:
            states.append(cand)
            g = solver.choose(cand)
            p = P[g, a]
            if p == WIN:
                break
            cand = cand[P[g, cand] == p]
        for i, s in enumerate(states):
            if len(s) > 1:
                X.append(state_features(s))
                y.append(len(states) - i)
    return np.array(X, dtype=float), np.array(y, dtype=float)


class RFSolver(Solver):
    """One-step lookahead: pick the guess minimising expected guesses still needed,
    where a fitted RandomForestRegressor predicts that number for each feedback bucket."""
    name = "Random-forest lookahead"

    def __init__(self, model, k_all=15, k_cand=10):
        super().__init__()
        self.model, self.k_all, self.k_cand = model, k_all, k_cand
        self._v: dict[bytes, float] = {}

    def value(self, cand):
        if len(cand) == 1:
            return 1.0
        key = cand.tobytes()
        if key not in self._v:
            self._v[key] = float(self.model.predict(np.array([state_features(cand)]))[0])
        return self._v[key]

    def score(self, g, cand):
        pats, n, s = P[g, cand], len(cand), 0.0
        for p in np.unique(pats):
            if p != WIN:
                b = cand[pats == p]
                s += len(b) / n * self.value(b)
        return s

    def _choose(self, cand):
        top = ALL[np.argsort(-info_gain(ALL, cand))[: self.k_all]]
        top_c = cand[np.argsort(-info_gain(cand, cand))[: self.k_cand]]
        shortlist = np.unique(np.r_[top, top_c])
        scores = np.array([self.score(g, cand) - 1e-9 * (g in cand) for g in shortlist])
        return shortlist[np.argmin(scores)]


# ----------------------------------------------------------------- playing
def play(solver: Solver, answer: str | int, max_guesses: int = 20):
    a = answer if isinstance(answer, (int, np.integer)) else ANSWERS.index(answer)
    cand, hist = np.arange(N_ANS), []
    while True:
        g = solver.choose(cand)
        p = int(P[g, a])
        hist.append((GUESSES[g], p, len(cand)))
        if p == WIN or len(hist) >= max_guesses:
            return hist
        cand = cand[P[g, cand] == p]


def show(solver: Solver, answer: str):
    for i, (g, p, n) in enumerate(play(solver, answer), 1):
        print(f"{i}. {g.upper()}  {to_emoji(p)}   ({n} possible before this guess)")


def suggest(solver: Solver, history: list[tuple[str, str]] = ()):
    """Live helper. history = [("soare", "..y.g"), ...]  → next guess and words still possible."""
    cand = np.arange(N_ANS)
    for word, colors in history:
        cand = cand[P[_INDEX[word.lower()], cand] == from_colors(colors)]
    if len(cand) == 0:
        return "No answers match — double-check the colours."
    nxt = GUESSES[solver.choose(cand)]
    preview = ", ".join(ANSWERS[i] for i in cand[:12]) + (" …" if len(cand) > 12 else "")
    return f"{len(cand)} possible ({preview})  →  guess: {nxt.upper()}"
