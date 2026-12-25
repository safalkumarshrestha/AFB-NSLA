"""Three small checks behind single sentences of the paper. Nothing was chosen from them.

    python code/extra.py types     # why the self-audit fails on NSL-KDD: recall by attack type (test data)
    python code/extra.py memory    # do replay methods stop overstating with a larger memory? (validation data)
    python code/extra.py hidden    # how many old attacks really reappear: small families run out of flows

Each writes results/extra_<name>.json. ``types`` was made after the final test, to explain its result.
"""

import argparse
import functools
import json
from concurrent.futures import ProcessPoolExecutor

import benchmark as B  # sets BLAS to one thread before importing numpy
import nids_data as N
import numpy as np
import pandas as pd

SEEDS, MEMORY = range(20, 30), (200, 1000, 5000)


def tuned(data):
    return json.loads((B.RESULTS / f"tuned_{data}.json").read_text())


def labels(name):
    return pd.read_csv(N.resolve_data_file(f"nsl_kdd/{name}.txt"), header=None)[41].astype(str).str.strip().to_numpy()


def types_of(seed):
    """What the tally forest reports about an older family, against its recall per pattern on all test attacks, on types
    that occur in the training file, on types that do not, and on the known types weighted as in training."""
    tasks, d = B.stream("nsl", seed, "test")
    rng = np.random.default_rng([seed, 11])  # the split of load_stream again, now with the row numbers
    (_, f, _, train), (_, fte, test) = N._split_tasks("nsl", seed, rng, 120_000)
    rows = [(rng.permutation(a), rng.permutation(b)) for a, b in zip(train, test)]
    for t, (a, b) in zip(tasks, rows):
        assert ((f[a] >= 0) == t["train"][1]).all() and ((fte[b] >= 0) == t["test"][1]).all()
    ltr, lte = labels("KDDTrain+"), labels("KDDTest+")
    model, out = B.build("shared", d, seed, tuned("nsl")["shared"], len(tasks)), []
    for t, task in enumerate(tasks):
        model.fit_task(*task["train"])
        audit = model.audit()
        for j in range(t):
            (X, y), (a, b) = tasks[j]["test"], rows[j]
            A, types = X[y == 1], lte[b][y == 1]
            hit, known = model.score(A) > 0, np.isin(types, np.unique(ltr))
            recall = {k: B.pattern_recall(hit[types == k], A[types == k]) for k in np.unique(types)}
            Xtr, ytr = tasks[j]["train"]
            old = ltr[a][ytr == 1]
            weight = {k: len(np.unique(np.round(Xtr[ytr == 1][old == k], 2), axis=0)) for k in np.unique(old)}
            both = [k for k in weight if k in recall]
            out.append(dict(
                seed=seed, task=t, family=N.TASK_NAMES["nsl"][j], audit=audit[j][0], bound=audit[j][1],
                all=B.pattern_recall(hit, A), known=B.pattern_recall(hit[known], A[known]), new=B.pattern_recall(hit[~known], A[~known]),
                as_trained=sum(weight[k] * recall[k] for k in both) / sum(weight[k] for k in both),
                share_new=float((~known).mean()), share_kept=sum(weight[k] for k in both) / sum(weight.values()),
                types={k: [recall[k], int((types == k).sum()), int((ltr == k).sum())] for k in recall}))
    return out


def types(run):
    R = [r for q in run(types_of, SEEDS) for r in q]
    keys, out = ("audit", "bound", "all", "known", "new", "as_trained", "share_new", "share_kept"), {}
    for name in ("all", *N.TASK_NAMES["nsl"][:3]):
        rs = [r for r in R if name in ("all", r["family"])]
        out[name] = {k: float(np.mean([r[k] for r in rs])) for k in keys} | {"cases": len(rs)}
        print(f"{name:6s}" + "  ".join(f"{k} {100 * out[name][k]:.1f}" for k in keys))
    last = [r for r in R if r["task"] == 3]
    out["types"] = {r["family"]: {k: [float(np.mean([q["types"][k][0] for q in last if q["family"] == r["family"]])), *v[1:]]
                                  for k, v in r["types"].items()} for r in last if r["seed"] == SEEDS[0]}
    return out


@functools.lru_cache(maxsize=1)
def validation(data, seed):
    tasks, d = B.load_tuning_stream(data, seed=seed)
    return [{"train": t["train"], "test": t["val"]} for t in tasks], d


def memory_of(job):
    data, seed = job
    B.stream = lambda data, seed, kind: validation(data, seed)
    out = []
    for m in ("er", "derpp", "ewc"):
        for n in MEMORY:
            r = B.run((data, m, {**tuned(data)[m], "b_mem": n}, seed, "test"))
            out.append({k: r[k] for k in ("data", "method", "seed", "acc", "f1", "known")} | {"b_mem": n})
    return out


def memory(run):
    R = [r for q in run(memory_of, [(d, s) for d in B.DATASETS for s in (1000, 1001, 1002)]) for r in q]
    out = {}
    for m in ("er", "derpp", "ewc"):
        for n in MEMORY:
            v = [[r for r in R if (r["data"], r["method"], r["b_mem"]) == (d, m, n)] for d in B.DATASETS]
            over = [float(np.mean([np.mean([max(0, k[2] - k[4]) for k in r["known"] if k[1] < k[0] and k[2] is not None]) for r in x])) for x in v]
            out[f"{m}.{n}"] = dict(f1=float(np.mean([np.mean([r["f1"] for r in x]) for x in v])), over=float(np.mean(over)), per=dict(zip(B.DATASETS, over)))
            print(f"{m:6s}{n:5d} stored flows: macro-F1 {100 * out[f'{m}.{n}']['f1']:.1f}, overstatement {100 * np.mean(over):.1f}, per dataset " + " ".join(f"{100 * x:.1f}" for x in over))
    return out


def hidden_of(job):
    data, seed = job
    tasks, pools = B.set_aside(B.stream(data, seed, "test")[0], seed)
    out = {}
    for share in (0.05, 0.2):  # as in benchmark.reappear
        b = [int((t["train"][1] == 0).sum()) for t in tasks]
        out[share] = float(np.mean([sum(min(int(share * b[t] / t), len(P)) for P in pools[:t]) / b[t] for t in range(1, len(tasks))]))
    return data, out


def hidden(run):
    R, out = list(run(hidden_of, [(d, s) for d in B.DATASETS for s in SEEDS])), {}
    for d in B.DATASETS:
        out[d] = {str(s): float(np.mean([o[s] for q, o in R if q == d])) for s in (0.05, 0.2)}
        print(d, {k: f"{100 * v:.1f} %" for k, v in out[d].items()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["types", "memory", "hidden"])
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        res = globals()[a.check](ex.map)
    (B.RESULTS / f"extra_{a.check}.json").write_text(json.dumps(res, indent=1))
