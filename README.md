# Wordle Solver: Decision Tree vs. Random Forest

A Wordle strategy *is* a decision tree: each guess is a split and each colour pattern (⬛🟨🟩) is a branch. This project builds three solvers on that idea and plays every one of the 2,315 Wordle answers with each.

📓 **[Open the notebook](wordle_solver.ipynb)** · solver code in [`wordle_solver.py`](wordle_solver.py)

| Solver | Idea | Avg guesses | Max | Solved ≤ 6 |
|---|---|---|---|---|
| **Decision tree (ID3)** | guess the word with the highest information gain (entropy of the colour pattern) | 3.464 | 6 | 100% |
| Voting forest | 25 randomized ID3 trees (random guess subsets / bootstrap) vote on each guess | 3.477 – 3.543 | 6 – 7 | 99.9 – 100% |
| **Random-forest lookahead** | a `RandomForestRegressor` predicts *guesses still needed*; pick the guess that minimises it one step ahead | **3.433** | 6 | 100% |

On average, people needed **4.19** guesses on the 2022 puzzles. The solvers needed 3.35 (tree) and 3.32 (forest) on those same words.

**Main findings**
- Information gain (the ID3 split rule) on its own already solves every answer, starting with **SOARE**.
- A literal voting forest *hurts*. Bagging reduces variance, but an exact game with a known answer list has no noise, so the randomized trees are just weaker copies of the greedy tree.
- Using the forest as a learned **value function** fixes the tree's real weakness, its one-step myopia, and lowers the average. The gain holds on answers the forest never trained on (3.483 → 3.422).

## Web app
🌐 **[Play with the solver in your browser](https://richardlu061006-byte.github.io/wordle-solver/)**: type the word you played, tap the tiles to match the game's colours, and it shows the best next guess, the top alternatives by information gain, and every answer still possible. It runs the ID3 tree solver entirely in the browser (no server). Source: [`web/template.html`](web/template.html), built into `docs/index.html` by `python web/build.py`.

Run it locally:
```bash
python -m http.server 8765 --directory docs   # then open http://localhost:8765
```

## Use it from Python
```python
from wordle_solver import TreeSolver, show, suggest
solver = TreeSolver()
show(solver, "nymph")                                    # replay a game
suggest(solver, [("soare", "..y.."), ("clint", "...y.")]) # live help: g = green, y = yellow
```

## Run
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
jupyter notebook wordle_solver.ipynb
```
The first run builds a 12,972 × 2,315 pattern table, which takes about 3 seconds and is cached to `data/patterns.npy`. The full notebook takes about 10 minutes, mostly evaluating the forests.

## Data
- `data/answers.txt`, `data/other_words.txt`: original Wordle answer list (2,315) and the other accepted guesses (10,657)
- `data/Problem_C_Data_Wordle.xlsx`: 2022 daily player results from [2023 MCM Problem C](https://www.mathmodels.org/Problems/2023/MCM-C/index.html) (COMAP)
