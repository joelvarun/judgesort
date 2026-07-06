# judgesort

Rank a set of candidate answers with an LLM judge while spending as few pairwise comparisons as possible.

## Problem

LLM-as-judge is now the default way to rank candidate outputs: sampled answers, agent trajectories, prompt variants, model checkpoints. The reliable form of it is pairwise, you show the judge two options and ask which is better, because absolute 1 to 10 scoring is noisy and poorly calibrated. Pairwise is more trustworthy but the cost is quadratic. Ranking 16 candidates by comparing every pair is 120 judge calls. Every one of those calls is a full prompt with latency and dollar cost, and most teams either pay the full quadratic bill or fall back to a single noisy score.

The waste is that a fixed schedule spends the same effort everywhere. It keeps comparing two obviously bad answers long after their order stopped mattering, while the close contenders near the top never get enough attention. The comparisons are not where the uncertainty is.

## What it does

judgesort treats ranking as active inference. It keeps a Gaussian belief over each item's latent quality and, before every comparison, picks the single pair that will tell it the most. After the judge answers, it updates both beliefs with a moment matched Bayesian update (the TrueSkill one on one update, written out explicitly). It stops when the ranking has settled or a budget is spent.

- Bring your own judge: any callable that takes two items and returns the better one drops in, including a single LLM prompt.
- Active pair selection: score every pair by the binary entropy of its predicted outcome (high exactly when the model cannot yet call the winner) plus a bonus for pairs that are adjacent in the current order, since resolving neighbours is what fixes a ranking.
- Bayesian belief with real posterior variance, so the scheduler knows what it does not yet know.
- Early stop on ranking stability, so easy inputs finish fast and hard ones get the budget.

## Why it is interesting

Active learning for pairwise ranking is well studied in the abstract, but the LLM-as-judge setting has a specific shape that makes it worth building for directly: comparisons are expensive and discrete, the judge is noisy in a gap dependent way (confident on obvious pairs, near a coin flip on close ones), and you usually care about the top few items more than the exact tail. judgesort targets exactly this regime, and the payoff is measured below, not asserted. It is a small pure Python library with numpy and matplotlib as the only dependencies, so it drops into an existing eval harness without pulling in a framework.

## Architecture

FigJam board: https://www.figma.com/board/peK3QQtyqhVzwYGNlOSFc7

The diagram shows the closed loop: the belief state feeds the active selector, the selector picks the most informative pair, the judge decides it, the Bayesian update folds the result back into the belief, and a budget or stability check decides whether to loop again or emit the ranking.

![Architecture](docs/architecture.svg)

Code level view of the same loop:

```mermaid
graph TD
  A["Belief: mean and variance per item"] --> B["Score all pairs by outcome entropy plus adjacency"]
  B --> C["Compare the top scoring pair with the judge"]
  C --> D["Moment matched Bayesian update"]
  D --> A
  A --> E{"Settled or budget spent"}
  E -->|no| B
  E -->|yes| F["Emit ranking, best first"]
```

## Results

![Before vs After](docs/before_after.png)

The metric is the number of pairwise judge calls needed to reach a target ranking quality, averaged over 300 trials of 16 candidates with a noisy Bradley-Terry judge. Lower is better. Two common goals are shown: identifying the true top 3 candidates, and recovering the full ranking to a Kendall tau of at least 0.85 against ground truth. The baselines are a full round robin (the naive quadratic schedule) and random pair sampling (a budget matched control).

Full ranking recovery is where active selection pays off most. To reach Kendall tau 0.85, random sampling needs about 130 comparisons and a full round robin about 117, while judgesort needs about 83. That is 36 percent fewer judge calls than random and 29 percent fewer than round robin. For identifying the true top 3, judgesort needs about 72 comparisons versus 94 for random and 81 for round robin, a 24 percent reduction over random.

One honest caveat, visible in `docs/metrics.json`: finding the single best item is an easy problem, and here active selection is roughly on par with random (about 46 versus 43 comparisons), because the true best answer wins almost every comparison it enters regardless of how pairs are chosen. The advantage of judgesort grows with how much of the ranking you need to get right.

All numbers are produced by running `demo.py`, which writes `docs/metrics.json` and renders the chart. Nothing in this section is hand entered.

## How to run

```
pip install -r requirements.txt

# Reproduce the benchmark, metrics, and chart
python demo.py

# See it rank a small set of candidate answers with a plug in judge
python examples/rank_responses.py

# Run the tests
python tests/test_ranking.py
```

## Example output

From `python examples/rank_responses.py`, ranking 12 candidate answers where a full round robin would cost 66 comparisons:

```
candidates: 12
full round robin would cost: 66 comparisons
judgesort spent: 45 comparisons

ranking, best first:
   1. Detailed answer with a worked example and correct final result.
   2. Correct answer, slightly rambling.
   3. Clear, correct, well structured answer.
   4. Concise and correct with a short justification.
   5. Correct answer with a helpful caveat.
   6. Mostly correct, one factual slip.
   7. Partially correct, misses an edge case.
   8. Confident answer that is subtly wrong.
   9. Verbose answer that buries the correct point.
  10. Terse answer, correct but no reasoning.
  11. Plausible answer with a fabricated citation.
  12. Off topic answer.
```

From `python demo.py`:

```
judgesort benchmark
  items: 16   trials: 300   judge noise: 0.45
  full round robin pass: 120 comparisons
  top1         (target 1.0): round_robin 54.0  random 43.4  active 46.1  (-6% fewer than random)
  top3_recall  (target 1.0): round_robin 80.5  random 94.0  active 71.7  (24% fewer than random)
  kendall_tau  (target 0.925): round_robin 116.7  random 129.8  active 82.9  (36% fewer than random)
```

## Using your own judge

```python
from judgesort import rank, ActiveSelector

class LLMJudge:
    def compare(self, i, j):
        # Prompt your model: "Answer A or answer B, which is better?"
        # Return i if A wins, j if B wins.
        ...

order = rank(n=len(candidates), judge=LLMJudge(), budget=60,
             selector=ActiveSelector(len(candidates)), stop_patience=6)
# order is item indices, best first
```

## License

MIT
