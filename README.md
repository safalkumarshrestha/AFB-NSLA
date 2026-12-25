# Tally Forests: Continual Intrusion Detection That Audits Its Own Forgetting

**Author:** Safal Kumar Shrestha

A detector that learns new attack families one after another must not lose the old ones. Existing methods reduce this
forgetting, but nobody can see what is lost: the old attack flows are gone, or the model has trained on the few it kept.
We call this gap between what a detector reports about itself and what it really detects **silent forgetting**.

The **tally forest** learns with at most 8,000 stored numbers and 200 stored benign flows. It stores no attack flow, and it does
not need to know how many attack families will come.

- **One small forest per attack family.** Every leaf holds two tallies, one for the family and one for benign traffic. All later
  benign flows are simply counted in all older forests.
- **One memory for all families.** When a new forest needs room, the least informative splits of all forests are merged. Tallies add
  up, so this needs no old data.
- **Receipts.** For a few withheld attack flows of each family, only the numbers of the leaves they fall into are kept. Leaves are
  only ever merged into larger ones, so these few bits are enough to score the flows again at any later time.
- **Self-audit.** At any time the model reports how much it still detects of the attacks that each family was learned from: an
  estimate, and a lower bound with 95 % confidence.
- **Certificate.** It also states how much of a family will survive any later training with up to *n* contradicting flows, for
  example old attacks that are labelled as benign by mistake. This holds until the forest is pruned again, and assumes that the
  alarm threshold does not rise.

```python
from shared import SharedTallyForest    # code/shared.py

model = SharedTallyForest()
model.fit_task(X, y)                    # one call per task; y = 1 for attacks, 0 for benign traffic
model.score(X_new) > 0                  # alarm?
model.audit()                           # per family: recall estimate, 95 % lower bound, number of receipts
model.audit(extra=100)                  # the same after any later training with 100 contradicting flows
```

This repository started as AFB-NSLA, a neural detector with one frozen specialist per task. That model is still here
as a baseline (`afb`).

## Results

Test results after the last task, mean over ten seeds. All methods may store 8,000 numbers and 200 flows, and each was
tuned with 40 configurations. Bold marks the best method, not counting joint training, which sees all data at once.

**Macro-F1 (%)**

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | CICIoT2023 | CICIoMT2024 | GeNIS | **Average** |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Frozen Task-0 | 61.1 | 83.2 | 54.2 | 81.3 | 64.5 | 67.4 | 76.5 | 76.3 | 70.6 |
| Naive fine-tuning | 53.4 | 74.4 | 67.1 | 71.7 | 54.1 | 65.2 | 88.4 | 98.5 | 71.6 |
| LwF | 69.5 | 80.8 | 74.9 | 84.2 | 76.1 | 68.3 | 86.6 | 93.8 | 79.3 |
| Replay+EWC | 68.8 | 79.6 | 89.3 | 88.0 | **95.8** | 71.4 | 89.4 | 99.8 | 85.3 |
| GPM | 61.5 | 79.1 | 64.1 | 71.0 | 68.0 | 60.5 | 84.1 | 97.6 | 73.2 |
| GPM+Replay | 66.1 | 80.5 | 86.9 | 76.7 | 94.8 | 61.4 | 79.6 | 99.1 | 80.6 |
| ER | 65.5 | 80.6 | 89.6 | 87.6 | 95.8 | 72.6 | 88.5 | 99.7 | 85.0 |
| DER++ | 69.7 | 80.9 | 91.1 | 88.9 | 95.5 | **73.6** | 91.1 | 99.9 | 86.3 |
| AFB-NSLA (our earlier neural model) | 74.0 | 82.8 | 96.1 | 90.1 | 95.4 | 70.1 | 89.4 | 99.3 | 87.2 |
| Incremental forest | 61.7 | 83.8 | 90.2 | 87.0 | 90.7 | 73.6 | 90.7 | 99.9 | 84.7 |
| Tally forest, equal shares (our first version) | 73.8 | 90.0 | 93.1 | **92.6** | 91.9 | 73.3 | 91.1 | 99.9 | 88.2 |
| **Tally forest (ours)** | **74.4** | **90.2** | **99.1** | 91.8 | 87.5 | 73.1 | **91.9** | **99.9** | **88.5** |
| Joint training (reference) | 68.9 | 79.9 | 96.9 | 92.4 | 98.4 | 74.8 | 93.1 | 100.0 | 88.0 |

**Accuracy (%)**

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | CICIoT2023 | CICIoMT2024 | GeNIS | **Average** |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Frozen Task-0 | 75.5 | 85.5 | 82.4 | 83.1 | 83.4 | 74.2 | 83.7 | 77.3 | 80.6 |
| Naive fine-tuning | 67.7 | 76.3 | 96.4 | 75.1 | 75.2 | 73.1 | 93.6 | 98.7 | 82.0 |
| LwF | 78.4 | 82.8 | 96.6 | 87.6 | 88.7 | 73.4 | 92.2 | 94.5 | 86.8 |
| Replay+EWC | 79.1 | 82.2 | 99.1 | 90.8 | 99.8 | 76.3 | 94.2 | 99.8 | 90.2 |
| GPM | 73.2 | 81.3 | 98.3 | 75.3 | 79.5 | 65.6 | 90.4 | 97.9 | 82.7 |
| GPM+Replay | 76.3 | 82.9 | 98.8 | 81.1 | 99.8 | 66.0 | 86.3 | 99.3 | 86.3 |
| ER | 76.4 | 83.0 | 99.2 | 90.7 | 99.9 | 79.3 | 93.3 | 99.8 | 90.2 |
| DER++ | 80.1 | 83.3 | 99.4 | 91.7 | **99.9** | **80.3** | 94.9 | 99.9 | 91.2 |
| AFB-NSLA (our earlier neural model) | 82.4 | 85.2 | 99.8 | 92.5 | 99.8 | 76.8 | 94.3 | 99.4 | 91.3 |
| Incremental forest | 74.8 | 86.2 | 99.1 | 90.1 | 99.3 | 79.0 | 94.7 | 99.9 | 90.4 |
| Tally forest, equal shares (our first version) | 82.2 | 91.5 | 99.4 | **94.2** | 99.5 | 79.9 | 94.9 | 99.9 | **92.7** |
| **Tally forest (ours)** | **82.6** | **91.7** | **99.9** | 93.8 | 97.8 | 79.8 | **95.5** | **99.9** | 92.6 |
| Joint training (reference) | 79.9 | 82.6 | 99.9 | 94.4 | 100.0 | 80.5 | 96.1 | 100.0 | 91.7 |

**How much do the detectors overstate their own recall on older attack families?** (percentage points, lower is better)

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | CICIoT2023 | CICIoMT2024 | GeNIS | **Average** | Error in both directions |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Naive fine-tuning | 53.5 | 26.7 | 69.7 | 21.8 | 35.9 | 15.9 | 0.7 | 10.3 | 29.3 | 30.6 |
| LwF | 30.9 | 13.7 | 25.9 | 6.7 | 16.5 | 6.9 | 1.5 | 17.2 | 14.9 | 15.3 |
| GPM | 41.6 | 18.3 | 87.5 | 19.8 | 44.6 | 12.7 | 5.6 | 3.2 | 29.1 | 29.4 |
| GPM+Replay | 33.9 | 13.5 | 3.1 | 8.6 | 2.6 | 9.7 | 7.8 | 0.4 | 10.0 | 10.5 |
| ER | 36.4 | 13.2 | 3.7 | 3.5 | 2.5 | 12.3 | 5.1 | 0.1 | 9.6 | 9.7 |
| DER++ | 27.1 | 5.9 | 2.8 | 2.1 | 2.5 | 10.2 | 2.7 | 0.1 | 6.7 | 7.0 |
| Replay+EWC | 32.6 | 4.0 | 2.7 | 4.2 | 2.3 | 7.8 | 2.8 | 0.1 | 7.1 | 7.4 |
| Incremental forest | 38.1 | 1.7 | 0.7 | 10.6 | 1.4 | 6.3 | 4.2 | 0.1 | 7.9 | 8.2 |
| Frozen Task-0 | 8.7 | 2.7 | 0.4 | 3.8 | 0.7 | 2.5 | 2.5 | 0.3 | 2.7 | 4.8 |
| AFB-NSLA (our earlier neural model) | 24.4 | 4.3 | 0.6 | 0.3 | 2.0 | 5.2 | 0.1 | 0.1 | 4.6 | 6.2 |
| Tally forest, equal shares (our first version) | 23.6 | 0.1 | 0.3 | 0.1 | 0.2 | 0.2 | 0.2 | 0.0 | 3.1 | 8.1 |
| **Tally forest (ours)** | 22.9 | 0.2 | 0.4 | 1.5 | 0.1 | 1.2 | 2.6 | 0.0 | 3.6 | 4.9 |
| Replay+EWC, checking itself on half of its memory | 29.5 | 4.8 | 0.9 | 3.0 | 0.7 | 4.3 | 2.0 | 0.1 | 5.7 | 7.3 |

The last row is measured per attack pattern, like ours (near-identical flows count once). In that unit Replay+EWC overstates by
10.2 points if it trains on all of its memory.

**How to read this**

- **Detection:** the tally forest has a higher average accuracy and macro-F1 than all ten baselines. In 80 comparisons with them it is
  significantly better in 60 (accuracy) and 56 (macro-F1), and significantly worse in 6 and 6.
- **Where it loses:** all losses are on CSE-CIC-IDS2018, where six baselines reach a macro-F1 of 90.7 to 95.8 % and ours 87.5 %.
  Tuning chose a threshold rule for our model that lets too many false alarms through there.
- **Where it is level:** on NSL-KDD, TON_IoT, CICIoT2023 and GeNIS the best baseline is not significantly different.
- **CICIoMT2024 and GeNIS** were never used before the final design was fixed. On CICIoMT2024 the tally forest is significantly more
  accurate than all ten baselines. GeNIS is easy for most methods.
- **Shared memory** does not improve detection on average over our first version, which gives every family an equal share. It
  removes the need to know the number of families, and helps when there are many.
- **Self-audit:** on the seven datasets other than NSL-KDD the tally forest overstates its recall by 0.9 points on average, the nine baselines
  that keep learning by 1.8 to 27.4. Its 95 % lower bound was never too high there. Its reports are also the closest to the truth on average
  (2.4 points in either direction, 3.2 for the next best), but not on every dataset.
- **NSL-KDD:** the audit fails there. It reports 99.6 % where the truth is 76.7 %. The test set contains new attack types and a
  different mix of old ones, and an audit of past attacks cannot see that.
- **Many small families:** with 33 tasks, one per attack type, the tally forest is level with the best baselines (macro-F1 74.5 %, DER++
  74.8 %), but its audit reports far too little (42.8 % instead of 53.9 %). With 18 tasks it beats all five baselines tested (90.3 %, next best
  87.2 %). No method uses a threshold rule here. With the rules tuned on fewer tasks, DER++ is ahead of ours on the 18 tasks (84.5 against 80.2 %).
- **ECBRS (NeurIPS 2023)**, a replay method for intrusion detection, was added after we had seen the first test results, so it is compared
  separately. Our implementation of it, tuned like all others, has an average macro-F1 of 84.6 %. The tally forest is significantly better on
  7 of the eight datasets and worse on 1.
- **SSF (INFOCOM 2025)**, run through its authors' code on the six older datasets, stores about 200 to 500 times as many flows but sees
  labels for only 1 % or 10 % of the later ones. It is significantly behind on six and five of the six datasets, and ahead on none.
- **For users of replay methods:** never train on half of the stored flows and use them to check the model. On the seven datasets this cuts the
  overstatement of Replay+EWC from 6.8 to 2.3 points, at a cost of 0.6 points of macro-F1 on average.

Recall, false-positive rates, significance tests, ablations and hidden attacks are in [`results/SUMMARY.md`](results/SUMMARY.md).
[`results/PROTOCOL.md`](results/PROTOCOL.md) records every round of this work, including the failed ones, and what we expected before each test.

## Reproduce

Needs Python 3.10 or newer. Everything runs on a CPU.

```bash
pip install -r requirements.txt
python code/download_data.py      # checksum-verified; or name some of: nsl unsw cic ton cic18 iot iomt genis
python -m pytest tests            # invariants behind the paper's claims

python code/benchmark.py final    # ten-seed test evaluation with the stored configurations
python code/benchmark.py hidden   # old attacks reappear, labelled as benign
python code/benchmark.py check    # baselines that keep half of their memory for checking themselves
python code/benchmark.py long     # CICIoT2023 with 33 tasks, CICIoMT2024 with 18
python code/benchmark.py ablate
python code/benchmark.py budget   # optional alarm budget
python code/benchmark.py final --data nsl unsw --dedup   # duplicate test rows removed
python code/extra.py types        # why the audit fails on NSL-KDD (also: memory, hidden)
python code/report.py             # rebuilds the paper's tables and SUMMARY.md
```

Add `--data nsl` (or any other names) to run a subset. `python code/benchmark.py tune` repeats the validation-only
hyper-parameter search. `code/compare_ssf.py` runs SSF through its authors' public code, which you have to clone yourself.
`code/compare_ecbrs.py tune`, `final` and `long` run our implementation of ECBRS.
Small numerical differences between BLAS libraries can shift individual seeds.

Build the paper with `cd paper && latexmk -pdf fb_nsla_paper.tex` (or `tectonic fb_nsla_paper.tex`).

## Layout

| Path | Contents |
|:--|:--|
| `code/shared.py` | The tally forest |
| `code/tally.py` | Its first version with equal shares for all families, and the incremental forest as a baseline |
| `code/learners.py` | AFB-NSLA, all neural baselines and the boosted trees |
| `code/nids_data.py` | Task streams, near-duplicate-aware splits, normalisation |
| `code/benchmark.py`, `code/report.py` | Experiments; tables and statistics |
| `code/compare_ssf.py`, `code/compare_ecbrs.py` | Comparisons with SSF and ECBRS |
| `code/latency.py`, `code/extra.py` | Training and scoring time; small checks |
| `code/fb_nsla_real.py` | The first version of AFB-NSLA, used as a baseline |
| `paper/` | `fb_nsla_paper.tex` (article) and `fb_nsla_paper_ieee.tex` (IEEE) share `body.tex` |
| `results/` | Evaluation record, tuned configurations and per-seed results |
| `legacy/` | Superseded scripts and report, with [the reasons they were replaced](legacy/README.md) |

[![AFB-NSLA on VouchHunt](https://vouchunt.lokoon.com/badge/afb-nsla?variant=featured&theme=light)](https://vouchunt.lokoon.com/afb-nsla)
