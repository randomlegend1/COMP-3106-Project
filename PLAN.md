# Project plan: rest of the term

Group 163 (Jonathan + Ray). Everything is due by **Dec 11**: demo (20%), code (16%) and report (52%).
For the code mark, the TA also looks at our GitHub commit history. They want to see **both of us committing regularly** and hitting the weekly goals from the proposal.

| Week | Goal from the proposal | Status |
|---|---|---|
| Nov 9–13 | Repo, download data, read and filter games, features | Done (Jan 2018: 1,685 players with 25+ games) |
| Nov 16–20 | Group by player, split, Naive Bayes + combining games, baselines | Done |
| Nov 23–27 | Decision tree + k-NN, 5-fold tuning, 1-to-50-game tests, feature comparisons | Done, results in `results/` |
| Nov 30–Dec 4 | Random-split comparison, error analysis, demo, start report | |
| Dec 7–11 | Demo, finish report + README, submit | |

## Who does what

About the same amount of work each, and each of us commits our own part from our own account.

| | Jonathan | Ray |
|---|---|---|
| Weeks 1–2 | Reading Lichess files, filtering, features (`pgn_reader`, `features`, `build_dataset`) | Split, Naive Bayes, baselines, scores (`split`, `naive_bayes`, `baselines`, `metrics`, `evaluate`) |
| Week 3 | k-NN + decision tree, 5-fold tuning, 1-to-50-game tests, feature comparisons, plots | Reviews the week 3 pull request |
| Week 4 | Reviews the week 4 pull requests | Random-split comparison, error analysis, demo |
| Report | Introduction + related work, dataset, half of results | Methods, discussion, half of results |
| Both | Unit tests for your own code, README sections for your own code, reviewing the other's pull requests, demo practice |

How to commit:
- Set `git config user.name` and `user.email` to match your own GitHub account, so your commits count as yours.
- Make small commits as you go, 2–4 a week each, not one big push at the end.
- Use a branch and a pull request for each piece, and have the other person look it over and merge it. That shows both of us working on the code.
- The report's statement of contributions has to say who did what, so keep it matching what we actually did.

---

## Now to Sunday Nov 22: catch up on weeks 1 and 2

**Jonathan**
- [ ] Make the GitHub repo and add Ray as a collaborator. Decide public or private. The TA has to be able to open it.
- [ ] Commit the week 1 files from your own account, a few at a time as you read through them:
  `pgn_reader.py` → `features.py` + `tests/test_features.py` → `build_dataset.py`, plus `README.md`, `requirements.txt`, `.gitignore`
- [ ] Download one Lichess month (2017 or 2018) and run `build_dataset.py` on it.
- [ ] **Look at the player count it prints at the end.** We want 1,000+ players with 25+ games. If it's less, see "If there aren't enough players" below.
- [ ] Send `data/features.csv` to Ray. It's small, so share it through Drive, not GitHub.

**Ray**
- [ ] Commit the week 2 files from your own account:
  `split.py` → `naive_bayes.py` → `baselines.py` + `metrics.py` + `tests/test_models.py` → `evaluate.py`
- [ ] Until the real CSV is ready, test with the fake data (`tools/make_fake_pgn.py`).
- [ ] Run `evaluate.py` on the real features (all, time and quality) and commit `results/`.

**Both:** read each other's half, because the TA can ask either of us about any part.

### If there aren't enough players
Try these in order:
1. Add another month or two (`build_dataset.py data/raw/*.pgn.zst`).
2. Lower the minimum: set `min_games = 15` at the top of `main()` in `evaluate.py` (and `experiments.py`). Then we won't be able to test 25 or 50 games.
3. Last resort: get engine scores for games that don't have them by running Stockfish ourselves (through python-chess). It's slow, so only do it on some games.

Whatever we change, the report should say it's a change from the proposal.

---

## Week 3 (Nov 23–27): the other two models and the main tests

**Jonathan: decision tree + k-NN** (`src/fill_missing.py`, `src/knn.py`, `src/decision_tree.py`, `src/tuning.py`)
- [ ] **k-NN:** write it ourselves, it's short. Put the features on the same scale first (subtract the training mean, divide by the training standard deviation), then take a majority vote of the k closest training games. Tune `k`.
- [ ] **Decision tree:** use scikit-learn's `DecisionTreeClassifier(criterion="entropy")`. The spec doesn't say every method has to be written from scratch, and writing a tree ourselves would eat the week. Tune `max_depth`.
- [ ] Both need missing values filled in first. Use each feature's median from the training set.
- [ ] Tune with **5-fold cross-validation on the training players only**, keeping each player's games in one fold (scikit-learn's `GroupKFold` does this).
- [ ] Combine games like the proposal says: average each model's probabilities over the n games.

**Jonathan: experiments + plots** (`src/experiments.py`, `src/plots.py`)
- [ ] Run the 1, 5, 10, 25 and 50-game test for all 3 models and both baselines.
- [ ] Compare features: time only vs quality only vs all, for every model.
- [ ] Plots saved to `results/` (matplotlib): accuracy vs number of games (one line per model), probability on the right bracket vs number of games, and the confusion matrix.
- [ ] Fill in "games needed" for each model.

Each of us should commit at least 2 or 3 times this week.

---

## Week 4 (Nov 30–Dec 4): extra analysis, the demo, start the report

**Analysis (Ray)**
- [ ] Random split by game vs split by player: how much better do the results look when the same player is on both sides?
- [ ] Error analysis: which brackets get mixed up, which features matter most (the decision tree shows this), and whether combining games makes Naive Bayes too confident. It assumes games are independent, and they aren't fully.
- [ ] Extra if there's time: tilt. Do players look weaker to the model right after a loss? The games have times, so we can find back-to-back games.

**Demo (Ray)**
- [ ] `src/demo.py`: type a Lichess username → download their recent 5+0 games from the Lichess API (`https://lichess.org/api/games/user/{name}?perfType=blitz&clocks=true&evals=true&max=50`) → work out the features → show the bracket probabilities changing game by game (`running_proba` in `naive_bayes.py`).
- [ ] Games without engine scores: run Stockfish at a low depth through `chess.engine`. Install Stockfish on the demo laptop from stockfishchess.org.
- [ ] Keep it simple and reliable: a clean printout in the terminal plus one chart is enough.
- [ ] **Backup plan:** save the output for 2 or 3 usernames ahead of time, in case the Wi-Fi or the Lichess site fails during the demo.

**Report (both):** start the doc and write the Methods and Dataset parts now, while the code is fresh in our heads.

---

## Week 5 (Dec 7–11): demo and submit

- [ ] Practise the demo twice with a timer (8 minutes, then 5 minutes of questions).
- [ ] Do the demo (the instructor assigns the time slot).
- [ ] Finish the report and save it as a PDF (10 pages max, including references).
- [ ] Last README check: someone else should be able to get every number in the report by following it.
- [ ] Submit the report PDF on Brightspace with the GitHub link **by Dec 11**.

---

## Demo outline (8 minutes)

1. **The problem (1 min):** ratings take a lot of games to settle. Can clock use and blunders show someone's level faster?
2. **Data and features (1.5 min):** Lichess, 5+0 games, clocks and engine scores, and the 6 features in plain words.
3. **Methods (1.5 min):** Naive Bayes and how we combine games (multiply the probabilities). Then the tree, k-NN, the baselines, and why we split by player.
4. **Results (2 min):** the accuracy vs number of games plot, the baselines, time vs quality features, and games needed.
5. **Live demo (2 min):** the TA picks a username and we watch the guess change game by game.

Questions to be ready for:
- Why does Naive Bayes assume independence, and is that true here?
- Why split by player?
- Why not use the opponent's rating?
- How is centipawn loss worked out?
- What does the confusion matrix show?

## Report outline (10 pages max)

| Section | Pages | Who starts it |
|---|---|---|
| Title, names, student numbers + statement of contributions | 0.5 | both |
| Introduction: background, goals, related work (Sigman 2010, Omori & Tadepalli 2024, Maia 2020 + 2 or 3 more papers) | 1.5 | Jonathan |
| Methods: features, Naive Bayes + combining games, tree, k-NN, baselines, dataset + filters, how we test | 2.5 | Ray (models), Jonathan (data) |
| Results: tables and plots (single game, 1 to 50 games, features, random vs player split), plus a few example players | 3 | split |
| Discussion: limits (only 6% of games have engine scores, the independence assumption, one time control), future work, what it means | 1.5 | both |
| References + GitHub link | 1 | both |

The rubric wants "many relevant peer-reviewed references", so aim for 8 or more.

## Things that could go wrong

| Problem | What to do |
|---|---|
| Not enough players with 25+ games | More months, a lower minimum, or Stockfish on some games |
| A month takes a long time to read | Use `--max-games` for testing, and run the full month overnight |
| The Lichess site fails during the demo | Use the saved backup outputs |
| Stockfish is too slow in the demo | Lower depth (like 10), or only use games Lichess already scored |
| One of us can't answer a question about the other's part | Explain your half to each other in week 4 |
