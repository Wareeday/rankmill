# rankmill

**Give it a document collection and examples of good search results. Let it find a better ranking formula on your CPU.**

Rankmill generates Python scoring functions, runs each one on the training queries and keeps the leader. A separate evaluation shows where the selected scorer beats BM25 and where it loses.

[Download Rankmill](https://github.com/Wareeday/rankmill/releases/latest) · [First issues](https://github.com/Wareeday/rankmill/issues?q=is%3Aopen+label%3A%22good+first+issue%22) · [Contribute](CONTRIBUTING.md) · [Report a bug](https://github.com/Wareeday/rankmill/issues/new/choose)

## Make your first contribution

Try the [six-document example](examples/tiny-offline/) from the main branch with Python 3.10 or newer.

    python -m pip install -e .
    python -m rankmill overnight examples/tiny-offline --trials 4 --seed 42 --out runs/tiny-offline
    python -m rankmill search examples/tiny-offline "bicycle" --out runs/tiny-offline --jsonl

Open **runs/tiny-offline/report.html** to inspect the results. The example uses fictional data and runs on a CPU.

[Good first issues](https://github.com/Wareeday/rankmill/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [Documentation](https://github.com/Wareeday/rankmill/issues?q=is%3Aissue+is%3Aopen+label%3Adocumentation) · [Help wanted](https://github.com/Wareeday/rankmill/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)

Check the issue for an existing PR, share your approach in a comment, then fork the repo and submit a focused change. Include the issue number and how you verified it. [See the experiment guidelines](CONTRIBUTING.md) for ranking changes.

## Run overnight

From the extracted project folder with Python 3.10 or newer:

```sh
python -m pip install .
rankmill fetch
rankmill overnight scifact --hours 8
```

For a quick run, use `rankmill overnight scifact --trials 64 --out runs/quick`. The timer starts after indexing and is checked between trials. The current trial and final evaluation can finish after the deadline. Search also stops when it exhausts the formula space. Keep the machine awake. The commands run in the foreground.

Use `rankmill progress --out runs/night` to read `progress.json` without
opening the trial database. Each committed trial updates the completed
count, best trial, training nDCG@10 and training recall@10. The snapshot
records `updated_at` in UTC and the last known `state`. A run is `running`
during search and final evaluation, `finished` after evaluation succeeds,
or `failed` if the writer catches an error or interruption.

Check `age_seconds` in the command output to see how long ago the snapshot
was written. A long trial or an abrupt process exit can leave an old
`running` snapshot. Before the first trial commits, the snapshot may be
missing. Older snapshots show `state: unknown` and `age_seconds: null`
until a compatible run resumes.

Open **runs/night/report.html** to inspect the winning code, score history and individual query regressions. The report includes query text. **history.json** records every candidate and score. **test.json** contains held-out measurements. **night.sqlite** checkpoints each completed trial. Repeating the command resumes with another time budget and the same cumulative trial cap. Use a fresh folder to change seed, engine or training data.

### Resume an interrupted run

Because `night.sqlite` checkpoints each completed trial, re-running `overnight` against the same `--out` directory picks up where the previous run stopped:

```sh
python -m rankmill overnight examples/tiny-offline --trials 4 --seed 42 --out runs/tiny-offline
python -m rankmill overnight examples/tiny-offline --trials 6 --seed 42 --out runs/tiny-offline
```

- **Why the second command adds two trials:** `--trials` sets a *cumulative* cap across previous and current runs in that output directory. After 4 trials are stored in `night.sqlite`, raising `--trials` to `6` keeps trials 1–4 unchanged and evaluates only trials 5 and 6, then refreshes `history.json`, `best.py`, `test.json`, and `report.html`.
- **How the time budget resets:** `--hours` applies per invocation (starting after indexing), so resuming gives the next run a fresh time budget while keeping the existing trial history.
- **When to choose a fresh output directory:** pass a new `--out` directory whenever you change the training dataset, `--seed`, `--low-memory` cache mode, or engine/formula code, or when switching between `tune` (`run.json`) and `overnight` (`night.sqlite`). Resuming with mismatched checkpoint settings fails with an error instead of mixing incompatible trials.

```sh
rankmill search scifact "statistical inference" --out runs/night
```

To reuse the winner, copy **runs/night/best.py** beside your script.

```python
from best import score
from rankmill import Index

docs = {"manual": {"title": "Backups", "text": "Restore a snapshot."},
        "faq": {"text": "Reset your password."}}
print(Index(docs).search("restore backups", score))
```

[The formula generator](rankmill/formulas.py) combines four term-frequency transforms, three rarity functions and three pooling rules with numerical parameters. It mutates the training leader and periodically samples a fresh combination. The compiler uses a fixed set of operations. Search writes new scorers in the run directory and leaves the installed source intact.

The `presence` transform counts a matching term once per document, even if the term appears only in the title. The title weight has no effect on this transform. For a single query term, a title-only match and repeated matches in the body give the same score.

### SciFact, 64 trials, seed 42

Trial 37 used fourfold title weight, length normalization 0.5 and a combination of sum and Euclidean norm. Across 300 held-out queries nDCG@10 changed from 0.6617 to 0.6682. Recall@10 moved from 0.7909 to 0.7897. There were 27 gains, 31 losses and 242 ties. The 95% paired bootstrap interval for the nDCG difference spans zero (−0.0075 to +0.0210). Treat the gain as uncertain.

[Winning scorer](benchmarks/best.py) · [All 64 trials](benchmarks/history.json)

## Parameter-only experiment

Python 3.10+ and NumPy. From the project directory:

```sh
python -m pip install .
rankmill fetch
rankmill tune scifact --trials 32 --seed 42
rankmill test scifact
rankmill search scifact "statistical inference"
```

Only one `rankmill tune` command can write to an output directory at a time.
This applies to both the default and `--min-baseline-recall` modes. Use separate
output directories for parallel runs. The hidden `.tune-lock.sqlite` file can
remain after a run exits. The operating system releases its lock, including
after an interrupted process, so a later tune can resume without removing it.

Open **runs/default/report.html** to filter improvements and regressions. The first command after installation downloads [SciFact from BEIR](https://github.com/beir-cellar/beir). The remaining steps run locally. The report includes query text, so review it before sharing. Pass `--redact-queries` to `rankmill test` or `rankmill overnight` to replace query text and IDs with opaque row numbers (`Query #1`, `Query #2`, ...) in **report.html** while keeping filters and scores usable. The redacted HTML also omits scorer settings and source code. Note that `--redact-queries` covers **report.html** only; **test.json** still records query IDs and **queries.jsonl** remains unchanged.

## What happened on SciFact?

5,183 documents. 809 queries for tuning. 300 separate queries for evaluation.

| Held-out metric | BM25 | Selected | Change |
| --- | ---: | ---: | ---: |
| nDCG@10 | 0.6617 | 0.6675 | +0.0058 |
| Recall@10 | 0.7909 | 0.7874 | −0.0035 |

The winner doubled title weight and raised length normalization from 0.75 to 1. It improved 24 queries, hurt 22 and tied on 254. The 95% paired bootstrap interval for mean nDCG change was −0.0046 to +0.0169 across 2,000 resamples. The measured gain is uncertain. If missing relevant results costs more than ranking them lower, inspect the recall loss first.

[Trial log](benchmarks/scifact.json) · [Selected recipe](benchmarks/recipe.json) · [Experiment guide](CONTRIBUTING.md)

## Use your data

Rankmill case-folds text and treats runs of letters, numbers and underscores as tokens. Apostrophes and hyphens split tokens. It does not normalize accents (`café` and `cafe\u0301` produce different tokens) or segment adjacent CJK characters without separators.

Create a directory with these four files. IDs must be consistent. Use actual tabs between judgment fields.

Strings in the UTF-8 JSONL files may contain literal characters such as 🚀 or equivalent escaped pairs such as `\ud83d\ude80`. A lone surrogate (even in a metadata field or key) is rejected with its file, line, field and code point before the training commands write output. Existing checkpoints from the preceding revision still resume on valid data.

```text
corpus.jsonl
{"_id":"d1","title":"Refunds","text":"Returns within 30 days."}
{"_id":"d2","title":"Shipping","text":"Delivery in two days."}

queries.jsonl
{"_id":"q1","text":"return window"}
{"_id":"q2","text":"delivery time"}

qrels/train.tsv
query-id	corpus-id	score
q1	d1	1

qrels/test.tsv
query-id	corpus-id	score
q2	d2	1
```

Use distinct query IDs across splits. Each evaluated query needs a positive integer judgment. Within a TSV file, Rankmill ignores repeated judgments for the same query and document if their scores agree. Different scores for the same pair raise an error, even if one score is zero.

Change "return window" to "returns window" to see the effect of literal token matching. The tokenizer normalizes Unicode to NFC, case-folds word sequences, and uses unique query terms. Canonically equivalent text matches consistently without changing the original text for display. This changes scoring for decomposed accents, so use a new output directory for runs created before NFC normalization. There is no stemming. The in-memory index and cached per-query postings suit small to medium collections.

```sh
rankmill tune mydata --out runs/store --trials 16
rankmill tune mydata --out runs/store --trials 64
rankmill test mydata --out runs/store
```

The second invocation resumes to 64 total trials. If the cap is at or below the saved count, both tuning modes report how many trials have finished and how to raise the cap. They still export the best recipe without running more trials. `tune` warns when there are fewer training queries than trials, because the best recipe may then fit only those queries. The run continues. Use a separate output directory per concurrent experiment or code change. Compare on test data after selecting your strategy. Re-run test after extending a run to refresh the report.

To run an offline paired comparison between two saved `test.json` files, use `rankmill compare`:

```sh
rankmill compare runs/run-a/test.json runs/run-b/test.json
```

Both `test.json` files must be evaluated on the **same dataset and judgments**; `compare` matches rows by query ID and rejects missing, duplicate, or mismatched query IDs. When both files record `dataset` or `test_dataset` fingerprints and a fingerprint differs, `compare` fails and names the mismatched field. Each recorded fingerprint must contain 64 hexadecimal digits. Older summaries without these fields are still compared by query ID alone.

### Walkthrough: a tiny custom dataset

This example builds a seven-document help desk dataset, tunes it and searches it. It does not download SciFact. Run the commands from the project folder after `python -m pip install -e .`, on Linux, macOS or Windows. Use `python3` if your system has no `python` command.

Create a folder named `help-desk` with a `qrels` folder inside it. Save the next four blocks as UTF-8 text files. The blank space between columns in the `.tsv` files is a single tab, so check that your editor does not turn it into spaces.

`help-desk/corpus.jsonl`, one document per line:

```json
{"_id":"d1","title":"Reset your password","text":"Open the sign-in page and choose Forgot password."}
{"_id":"d2","title":"Account security","text":"Change your password every year and turn on two-step sign-in."}
{"_id":"d3","title":"Refunds","text":"We return your money within 30 days of purchase."}
{"_id":"d4","title":"Shipping times","text":"Orders arrive in two to five days."}
{"_id":"d5","title":"Track an order","text":"Use the tracking link in your shipping email."}
{"_id":"d6","title":"Cancel an order","text":"You can cancel an order before it ships."}
{"_id":"d7","title":"Gift cards","text":"No refunds on gift cards and no refunds on sale items."}
```

`help-desk/queries.jsonl`, one search per line:

```json
{"_id":"q1","text":"forgot my password"}
{"_id":"q2","text":"refunds"}
{"_id":"q3","text":"where is my order"}
{"_id":"q4","text":"how long does shipping take"}
```

`help-desk/qrels/train.tsv`, the right answers that `tune` learns from (query ID, document ID, score):

```text
query-id	corpus-id	score
q1	d1	1
q2	d3	1
```

`help-desk/qrels/test.tsv`, right answers kept aside for `rankmill test`:

```text
query-id	corpus-id	score
q3	d5	1
q4	d4	1
```

Tune with eight trials:

```sh
python -m rankmill tune help-desk --trials 8 --seed 42 --out runs/help-desk
```

Expected output:

```text
7 documents | 2 training queries
  1  nDCG@10 0.81546  recall@10 1.00000  keep  Recipe(k1=1.2, b=0.75, title=1.0, rarity=1.0, coverage=0.0)
  2  nDCG@10 1.00000  recall@10 1.00000  keep  Recipe(k1=1.2, b=0.75, title=2.0, rarity=1.0, coverage=0.0)
  3  nDCG@10 1.00000  recall@10 1.00000  skip  Recipe(k1=1.2, b=0.75, title=2.0, rarity=1.0, coverage=0.25)
  4  nDCG@10 1.00000  recall@10 1.00000  skip  Recipe(k1=0.9, b=0.75, title=2.0, rarity=1.0, coverage=0.0)
  5  nDCG@10 1.00000  recall@10 1.00000  skip  Recipe(k1=1.2, b=0.75, title=2.0, rarity=0.5, coverage=0.0)
  6  nDCG@10 1.00000  recall@10 1.00000  skip  Recipe(k1=1.6, b=0.75, title=4.0, rarity=1.5, coverage=1.0)
  7  nDCG@10 1.00000  recall@10 1.00000  skip  Recipe(k1=1.2, b=1.0, title=2.0, rarity=1.0, coverage=0.0)
  8  nDCG@10 1.00000  recall@10 1.00000  skip  Recipe(k1=1.2, b=0.75, title=8.0, rarity=1.0, coverage=0.0)
Best: {'k1': 1.2, 'b': 0.75, 'title': 2.0, 'rarity': 1.0, 'coverage': 0.0}
```

Trial 1 is plain BM25. Trial 2 doubles the title weight and moves the `Refunds` document above `Gift cards` for the query `refunds`. The winning recipe is saved in `runs/help-desk/recipe.json`. Search with it:

```sh
python -m rankmill search help-desk "refunds" --out runs/help-desk
```

Expected output (document ID, then title):

```text
d3	Refunds
d7	Gift cards
```

A dataset this small only shows the workflow. It cannot tell you whether a recipe works better on new queries. To start over after editing the files, pass a new `--out` folder.

## Apply the recipe to new documents

```python
import json
from pathlib import Path
from rankmill import Index, Recipe

recipe = Recipe(**json.loads(Path("runs/default/recipe.json").read_text()))
index = Index({
    "manual": {"title": "Backups", "text": "Restore a snapshot."},
    "faq": {"text": "Reset your password."},
})
print(index.search("restore backups", recipe, k=3))
```

## How it works

[Ranking](rankmill/ranking.py) uses BM25 term saturation with title-weighted counts and unweighted document length. The rarity exponent changes the influence of rare words. Coverage rewards matching more of the known query terms. Ties follow corpus order. Queries without matches score zero. nDCG uses linear relevance gains. Recall counts the share of positively judged documents retrieved.

[Search policy](rankmill/strategy.py) proposes a new parameter combination from previous scores. [Evaluation](rankmill/experiment.py) records each trial, checks the dataset and engine when resuming, and loads test judgments only during the test command.

Inspired by [Andrej Karpathy’s autoresearch](https://github.com/karpathy/autoresearch). Rankmill searches a bounded parameter space. Contributors can replace the proposal policy in Python.

MIT license for the code. Dataset terms apply separately. [SciFact](https://github.com/allenai/scifact) by Wadden et al. and [BEIR](https://arxiv.org/abs/2104.08663) by Thakur et al.
