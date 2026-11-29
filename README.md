# How Many Games Does It Take to Rate a Chess Player?

COMP 3106 A (Fall 2026) project, group 163: Jonathan Wang and Ray Fan.

We try to guess a Lichess blitz player's rating bracket from how they play: how they use their clock, and how good their moves are according to the chess engine. Then we check how quickly the guess becomes reliable when we combine more of their games using Bayes' rule.

## Setup

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Get the data

Lichess puts every rated game from each month on <https://database.lichess.org>, free to use. Games have clock times from April 2017 on, and about 6% of games also have engine scores (Stockfish).

- Pick a month from April 2017 or later. Older months are much smaller files, so 2017 or 2018 is a good start.
- Download the `.pgn.zst` file into `data/raw/`. Copy the link from the site. It looks something like
  `https://database.lichess.org/standard/lichess_db_standard_rated_2018-01.pgn.zst`.
- You don't need to unzip it. The code can read `.zst`, `.bz2` and plain `.pgn` files.

`data/` is in `.gitignore`, so these big files never get committed.

## 2. Build the features

```bash
python src/build_dataset.py data/raw/lichess_db_standard_rated_2018-01.pgn.zst --out data/features.csv
```

This keeps games that are:
- rated 5+0 blitz (5 minutes each, no time added per move)
- not from tournaments, and not played by bot accounts
- at least 15 moves per player
- showing both clocks and engine scores

It writes one row per player per game. At the end it prints how many games it skipped and why, and **how many players have 5, 10, 15, 25 and 50+ games**. That last part is the important one. We want 1,000+ players with 25+ games. If there aren't enough, give it more than one month:

```bash
python src/build_dataset.py data/raw/*.pgn.zst --out data/features.csv
```

`--max-games 200000` stops early, for a quick test. `--time-control 180+0` uses 3+0 games instead.

**What we used:** `lichess_db_standard_rated_2018-01.pgn.zst` (January 2018). It read 17,945,784 games and kept 171,108 of them, which gave 1,685 players with 25+ games and 409 with 50+. Everything in `results/` comes from this file with the default settings (`min_games = 25`, `seed = 42`).

## 3. Naive Bayes on its own (week 2)

```bash
python src/evaluate.py
```

The settings are at the top of `main()` in `src/evaluate.py`. Change them there before running:

| Setting | Default | What it does |
|---|---|---|
| `features_csv` | `"data/features.csv"` | the features file to read |
| `feature_set` | `"all"` | which features to use: `"all"`, `"time"` (clock only) or `"quality"` (move quality only) |
| `min_games` | `25` | how many games a player needs to be included |
| `n_brackets` | `4` | how many rating brackets |
| `seed` | `42` | changes which players end up in the test set |
| `results_dir` | `"results"` | where the results are saved |

To compare feature sets, run it once with each `feature_set`. The result files are named after the feature set, so the runs don't overwrite each other.

It prints these and saves them to `results_dir`:

- **Single game:** accuracy, macro F1 and off-by-one accuracy for Naive Bayes and the two baselines, plus the Naive Bayes confusion matrix.
- **Several games:** each test player's first 1, 5, 10, 25 and 50 games combined into one guess.
- **Games needed:** the fewest games where Naive Bayes is within 2 percentage points of its accuracy at the largest number of games.

## 4. Compare all the models (week 3)

```bash
python src/experiments.py   # tunes, trains and tests every model with all 3 feature sets
python src/plots.py         # makes the charts from what experiments.py saved
```

`experiments.py` does this for each feature set (all, time only, quality only):

1. Picks `k` for k-NN and `max_depth` for the decision tree with 5-fold cross-validation on the training players only.
2. Trains Naive Bayes, k-NN, the decision tree and the two baselines on all the training players.
3. Tests them on single games, then on each test player's first 1, 5, 10, 25 and 50 games combined.
4. Works out "games needed" for each model.

The settings are at the top of `main()` in `src/experiments.py`, the same as `evaluate.py`, plus `feature_sets`, `k_values` and `depths` (the values tried in tuning). It takes a few minutes on the real data, mostly k-NN.

It saves these to `results/`:

| File | What's in it |
|---|---|
| `all_models_single_game.csv` | accuracy, macro F1, off-by-one accuracy and probability on the right bracket, one game at a time |
| `all_models_several_games.csv` | the same scores after 1, 5, 10, 25 and 50 games |
| `games_needed.csv` | games needed for each model and feature set |
| `tuning.csv` | the 5-fold score for every `k` and `max_depth` we tried |
| `confusion_matrices.csv` | confusion matrices for every model (single game and each number of games) |
| `experiments_summary.json` | brackets, number of players and games, the picked `k` and `max_depth`, and how much each feature helped the tree |

`plots.py` then makes `accuracy_vs_games.png`, `confidence_vs_games.png`, `feature_comparison.png`, `confusion_matrices.png` and `tuning.png`.

## Testing without real data

`tools/make_fake_pgn.py` makes a fake Lichess-style file with random games. It also adds games our filters should throw out, to check they work. **The results from fake data mean nothing.** It's only for checking the code runs.

```bash
python tools/make_fake_pgn.py --out data/raw/fake.pgn.zst
python src/build_dataset.py data/raw/fake.pgn.zst --out data/fake_features.csv
python src/evaluate.py
```

Before the last command, set `features_csv = "data/fake_features.csv"` and `results_dir = "data/fake_results"` in `main()`, so the fake numbers don't overwrite the real ones in `results/`. Change them back afterwards. It's the same for `experiments.py`, and for `plots.py` set `results_dir = "data/fake_results"`.

Unit tests (features worked out by hand, Naive Bayes, k-NN, the tree, tuning, baselines, the split and the experiment tables):

```bash
pytest
```

## How it works

**Features** (`src/features.py`), one row per player per game:

| Feature | What it means |
|---|---|
| `avg_sec_per_move` | average seconds spent per move |
| `clock_used` | how much of the 5-minute clock was used by the end (0 to 1, and 1 if they ran out of time) |
| `close_vs_decided_time` | average time per move while the game is close (score within 1 pawn), minus average time once it's decided (3+ pawns ahead or behind) |
| `time_at_first_blunder` | seconds left on the clock right after their first blunder (empty if they never blundered) |
| `avg_cp_loss` | average centipawn loss: how much worse the engine score got after each of their moves, in hundredths of a pawn |
| `num_blunders` | number of moves that lost 2 or more pawns of score |

Engine scores are capped at 10 pawns either way, and a forced mate counts as 10. We never use the opponent's rating, because Lichess pairs people of similar rating, so it would give the answer away.

**Split** (`src/split.py`): we use a hold-out split by player. 80% of players are for training and 20% for testing, and all of a player's games stay on the same side. A player's rating is the middle (median) of their ratings over their games. The four brackets are set from the training players so each bracket has about the same number of players.

**Gaussian Naive Bayes** (`src/naive_bayes.py`, written from scratch like Assignment 2): for each bracket it stores the prior and the mean and variance of each feature. To combine games, we treat each game as separate evidence and multiply the probabilities. In the code we add logs instead, so the numbers don't round to 0. Missing features are left out.

**k-nearest neighbour** (`src/knn.py`, written from scratch): puts every feature on the same scale (subtract the training mean, divide by the training standard deviation), finds the `k` closest training games, and takes a vote. The share of votes for each bracket is its probability.

**Decision tree** (`src/decision_tree.py`): scikit-learn's `DecisionTreeClassifier` with `criterion="entropy"`, so it splits on information gain. Every leaf needs at least 20 training games.

k-NN and the tree can't handle missing features, so those are filled in with the training median first (`src/fill_missing.py`). To combine several games, they average their probabilities over the games.

**Tuning** (`src/tuning.py`): 5-fold cross-validation on the training players only, with each player's games kept in one fold (scikit-learn's `GroupKFold`). We pick the `k` and `max_depth` with the best average macro F1.

**Baselines** (`src/baselines.py`): always guess the most common bracket, or guess using centipawn loss alone (the bracket whose typical centipawn loss is closest).

## Files

```
src/
  pgn_reader.py      reads games out of .pgn / .zst / .bz2 files
  features.py        works out each player's features from one game
  build_dataset.py   Lichess files -> data/features.csv   (week 1)
  split.py           split by player + rating brackets
  naive_bayes.py     Gaussian Naive Bayes + combining games
  baselines.py       the two baselines
  metrics.py         accuracy, macro F1, off-by-one accuracy, confusion matrix
  evaluate.py        Naive Bayes + baselines, prints and saves the results   (week 2)
  fill_missing.py    fills in missing features with the training median
  knn.py             k-nearest neighbour
  decision_tree.py   decision tree
  tuning.py          5-fold cross-validation by player, to pick k and max_depth
  experiments.py     every model, every feature set, 1 to 50 games   (week 3)
  plots.py           charts for the report
tools/make_fake_pgn.py   fake data for testing
tests/                   unit tests
```

## Still to do

The random-split comparison, error analysis, and the demo. See `PLAN.md`.
