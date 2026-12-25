"""Corrected benchmark: validation-only tuning, then one multi-seed test evaluation.

    python code/benchmark.py tune  --data nsl unsw cic     # writes results/tuned.json
    python code/benchmark.py final --data nsl unsw cic     # writes results/final_<data>.json
    python code/benchmark.py ablate --data nsl unsw cic    # writes results/ablate_<data>.json
    python code/benchmark.py budget --data nsl unsw cic    # writes results/budget_<data>.json
    python code/benchmark.py hidden --data nsl unsw cic    # writes results/hidden_<data>.json
    python code/benchmark.py long                          # writes results/long_iot33.json

`tune` sees training files only. Every network and every forest may store up to 8,000 numbers; the
boosted trees (TREES) have no such limit. `--methods` restricts `final` to some methods and keeps the other rows.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learners import (AFBNSLA, BoostedTrees, GroupCalibrated, PublishedAFBNSLA, SelfChecked, SingleHead, SlicePath,
                      withheld_groups)
from nids_data import LONG, _row_hash, load_stream, load_tuning_stream
from shared import SharedTallyForest
from tally import IncrementalForest, TallyForest

RESULTS = Path(__file__).resolve().parent.parent / "results"
DATASETS = ["nsl", "unsw", "cic", "ton", "cic18", "iot", "iomt", "genis"]
MAX_PARAMS = 8000
BUDGETS = (0.01, 0.05, 0.10)  # false-alarm budgets of the optional alarm-budget mode
HIDDEN = (0.0, 0.05, 0.20)  # attacks of earlier families among the benign-labelled flows, relative to the benign flows
REPLAY = ("er", "derpp", "ewc")  # the strongest networks that store flows
CONTRADICTIONS = (0, 10, 100, 1000)  # flows for which the resistance of a new family is certified
SEEDS = range(20, 30)  # reporting seeds
TUNING_SEEDS = range(1000, 1008)
CALIB = [None, ("set", 0.01), ("set", 0.03), ("limit", 0.01), ("limit", 0.03)]
SHARED = dict(calib=CALIB, pos_cap=[1.0, 5.0])
LRS = [1e-3, 2e-3, 5e-3, 1e-2]
THR = [0.90, 0.95, 0.97, 0.99]

# 40 configurations per method.
GRIDS = {
    "frozen": dict(lr=LRS, **SHARED),
    "ft": dict(lr=LRS, **SHARED),
    "ewc": dict(lam=[1.0, 10.0, 100.0, 1000.0], **SHARED),
    "lwf": dict(lam=[0.5, 1.0, 2.0, 5.0], **SHARED),
    "gpm": dict(thr=THR, **SHARED),
    "gpmr": dict(thr=THR, **SHARED),
    "er": dict(beta=[0.5, 1.0, 2.0, 4.0], **SHARED),
    "derpp": dict(ab=[(0.1, 0.5), (0.5, 0.5), (0.5, 1.0), (1.0, 1.0)], **SHARED),
    "joint": dict(lr=LRS, **SHARED),
}
CORES = [("ewc", 100.0), ("ewc", 1000.0), ("lwf", 2.0), ("lwf", 5.0)]
AFB_GRID = [dict(core=None, limit=e, pos_cap=c) for e in (None, 0.01, 0.03, 0.05) for c in (1.0, 5.0)] + [
    dict(core=k, limit=0.03, pos_cap=c, fusion=f, calib=q)
    for k in CORES for f in ("mean", "min") for c in (1.0, 5.0) for q in (None, ("set", 0.03))
]
# Forests whose leaves count: ours, and the closest earlier idea. ``shape``: trees per task, share of features per split.
FORESTS = {"shared": SharedTallyForest, "tally": TallyForest, "irf": IncrementalForest}
OURS = ("shared", "tally")
FOREST_GRID = dict(shape=[(3, 0.25), (3, 0.5), (6, 0.25), (6, 0.5)], **SHARED)
METHODS = [*GRIDS, "afb", "irf", "tally", "shared"]
# Boosted trees: refitted with 200 stored flows, fitted on all data, or one frozen ensemble per task.
TREES = {"hgb": "replay", "hgb_joint": "joint", "hgb_spec": "spec"}
TREE_GRID = dict(tree=[(0.1, 15), (0.1, 31), (0.05, 31), (0.2, 31)], **SHARED)
JOINT = ("joint", "hgb_joint")
REFIT_FREE = (*TREES, *FORESTS)  # the threshold rule can be changed after fitting


def configs(method):
    if method == "afb":
        return AFB_GRID
    grid = TREE_GRID if method in TREES else FOREST_GRID if method in FORESTS else GRIDS[method]
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]


def forest_ablations(cfg):
    """Variants of the tuned tally forest with shared memory, each without one part."""
    return {"no_later": {**cfg, "later": False}, "no_memory": {**cfg, "memory": 0}, "stored_only": {**cfg, "kappa": 0.0},
            "max_pool": {**cfg, "pool": "max"}, "one_tree": {**cfg, "shape": (1, cfg["shape"][1])},
            "no_receipts": {**cfg, "receipts": 0}}


def ablations(cfg, rows):
    """Variants of the tuned AFB-NSLA. ``rows``: tuning log, used to pick the best model of the other type."""
    plan = {"no_nullspace": {**cfg, "null_space": False}}
    if cfg["limit"] is None:
        plan["with_limit"] = {**cfg, "limit": 0.03}
    else:
        plan["no_limit"] = {**cfg, "limit": None}
    other = best_config(rows, [c for c in AFB_GRID if bool(c["core"]) != bool(cfg["core"])])
    if cfg["core"]:
        plan["slices_only"] = other
        plan["core_only"] = {**cfg, "drop": "slices"}
        plan["two_cores"] = {**cfg, "drop": "twin"}
        plan["other_fusion"] = {**cfg, "fusion": "min" if cfg["fusion"] == "mean" else "mean"}
    else:
        plan["with_core"] = other
        plan["two_cores"] = {**other, "drop": "twin"}
    return plan


def build(method, d, seed, cfg, n_tasks=4):
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    if "group_eps" in cfg:
        eps = cfg.pop("group_eps")
        return GroupCalibrated(build(method, d, seed, cfg, n_tasks), eps, seed)
    if cfg.pop("self_check", False):
        model = build(method, d, seed, {**cfg, "b_mem": 100}, n_tasks)
        return SelfChecked(model, n_tasks, seed)
    if method in TREES:
        return BoostedTrees(TREES[method], seed=seed, **cfg)
    if method in FORESTS:
        return FORESTS[method](n_tasks, seed=seed, **cfg)
    if method == "afb_v1":
        return PublishedAFBNSLA(d, seed=seed)
    if method == "afb":
        return build_afb(d, seed, n_tasks=n_tasks, **cfg)
    if "ab" in cfg:
        cfg["alpha"], cfg["beta"] = cfg.pop("ab")
    return SingleHead(d, (MAX_PARAMS - 1) // (d + 2), method, seed=seed, **cfg)


def build_afb(d, seed, core, limit, pos_cap, fusion="mean", calib=None, null_space=True, drop=None, h=32, n_tasks=4):
    """Splits the budget evenly between the paths. ``drop`` builds the ablation controls:
    'slices' keeps only the half-size core, 'twin' replaces the slices by a second core."""
    size, n = MAX_PARAMS // (2 if core else 1), n_tasks - 1

    def make_core(s):
        return SingleHead(d, (size - 1) // (d + 2), core[0], seed=s, pos_cap=pos_cap, lam=core[1])

    rank = (size - (h * (d + 2) + 1) - n * (h + 1)) // (n * (d + h + 1))
    stable = SlicePath(d, h=h, rank=rank, n_slices=n, seed=seed + 500, limit=limit, pos_cap=pos_cap,
                       null_space=null_space)
    if drop:
        stable = make_core(seed + 500) if drop == "twin" else None
    return AFBNSLA(stable, make_core(seed) if core else None, fusion, calib)


@functools.lru_cache(maxsize=1)
def stream(data, seed, kind):
    if kind == "tune":
        return load_tuning_stream(data, seed=seed)
    return load_stream(data, seed=seed, drop_test_duplicates=kind == "dedup")


def evaluate(s, y):
    p, a = s > 0, y == 1
    tp, fp, fn, tn = (p & a).sum(), (p & ~a).sum(), (~p & a).sum(), (~p & ~a).sum()
    f1 = 0.5 * (2 * tp / max(1, 2 * tp + fp + fn) + 2 * tn / max(1, 2 * tn + fp + fn))
    return dict(acc=(tp + tn) / len(y), f1=f1, tpr=tp / max(1, tp + fn), fpr=fp / max(1, fp + tn),
                pr=average_precision_score(a, s))


def recall_at(s, y, fpr=0.01):
    """Highest recall that any threshold reaches without exceeding the given false-positive rate."""
    f, r, _ = roc_curve(y, s)
    return float(r[f <= fpr].max())


def benign_alarms(model, tasks, split):
    """False-alarm rate over all benign flows, and over distinct groups of near-identical ones."""
    X = np.concatenate([t[split][0][t[split][1] == 0] for t in tasks])
    a = model.score(X) > 0
    k = np.unique(np.round(X, 2), axis=0, return_inverse=True)[1].ravel()
    return float(a.mean()), float((np.bincount(k, a) / np.bincount(k)).mean())


def pattern_recall(alarms, X):
    """Recall in which every group of near-identical attack flows counts once."""
    k = np.unique(_row_hash(np.round(X, 2) + 0.0), return_inverse=True)[1]
    return float((np.bincount(k, alarms) / np.bincount(k)).mean())


def beliefs(model, first):
    """What a detector can tell about its own recall on every family it has learned.

    Ours reads its receipts and adds a lower confidence bound; so do replay methods that withhold flows for
    this purpose. Other replay methods test themselves on their stored attack flows. The rest can only
    repeat their last measurement (``first``), made right after learning.
    """
    if hasattr(model, "audit"):
        return [(p if n else None, lo) for p, lo, n in model.audit()]
    if hasattr(getattr(model, "buf", None), "slots"):
        stored = [X[y == 1] for X, y, _ in model.buf.slots]
        return [(float((model.score(X) > 0).mean()) if len(X) else None, None) for X in stored]
    return [(r, None) for r in first]


def set_aside(tasks, seed, share=0.3):
    """Removes ``share`` of the attack patterns of every family from its training data. These flows
    can reappear later, labelled as benign. Returns the new tasks and the removed flows per family."""
    rng, out, pools = np.random.default_rng([seed, 71]), [], []
    for t in tasks:
        X, y = t["train"]
        atk = np.where(y == 1)[0]
        gone, _ = withheld_groups(rng, X[atk], share, len(atk), 0)
        keep = np.ones(len(y), bool)
        keep[atk[gone]] = False
        out.append({**t, "train": (X[keep], y[keep])})
        pools.append(X[atk[gone]])
    return out, pools


def reappear(rng, X, y, pools, share):
    """Adds attacks of the earlier families, in equal parts and labelled as benign, up to ``share`` times the benign flows."""
    n = int(share * (y == 0).sum() / len(pools))
    H = np.concatenate([P[rng.choice(len(P), min(n, len(P)), False)] for P in pools])
    p = rng.permutation(len(y) + len(H))
    return np.concatenate([X, H])[p], np.concatenate([y, np.zeros(len(H), y.dtype)])[p]


def without_calib(cfg):
    return json.dumps({k: v for k, v in cfg.items() if k != "calib"}, sort_keys=True)


@functools.lru_cache(maxsize=2)
def fitted(data, method, cfg, seed):
    """Fitted once for all threshold rules, which do not affect the fit. Tuning streams only."""
    tasks, d = stream(data, seed, "tune")
    model = build(method, d, seed, json.loads(cfg), len(tasks))
    if method in JOINT:
        tasks = [{"train": tuple(np.concatenate([t["train"][i] for t in tasks]) for i in (0, 1))}]
    for t in tasks:
        model.fit_task(*t["train"])
    return model


def run(job):
    data, method, cfg, seed, kind = job
    given, cfg = cfg, dict(cfg)
    hidden, filtered = cfg.pop("hidden", None), cfg.pop("filter", False)
    tasks, d = stream(data, seed, kind)
    if hidden is not None:
        (tasks, pools), rng = set_aside(tasks, seed), np.random.default_rng([seed, 73])
    split = "val" if kind == "tune" else "test"
    T, shared = len(tasks), method in REFIT_FREE and kind == "tune"
    if shared:
        model = fitted(data, method, without_calib(cfg), seed)
        model.calib = cfg["calib"]
    else:
        model = build(method, d, seed, cfg, T)
    acc, rec, fpr = (np.full((T, T), np.nan) for _ in range(3))
    first, known, resists, stored = [], [], [], []
    if method in JOINT and not shared:
        model.fit_task(*(np.concatenate([t["train"][i] for t in tasks]) for i in (0, 1)))
    for t in () if shared else range(T):
        X, y = tasks[t]["train"]
        if hidden and t:
            X, y = reappear(rng, X, y, pools[:t], hidden)
        if filtered and t:  # the usual defence: benign-labelled flows that already raise an alarm are not learned
            keep = (y == 1) | (model.score(X) <= 0)
            X, y = X[keep], y[keep]
        if method not in JOINT:
            model.fit_task(X, y)
        pattern = []
        for j in range(t + 1):
            Xj, yj = tasks[j][split]
            s = model.score(Xj)
            m = evaluate(s, yj)
            acc[t, j], rec[t, j], fpr[t, j] = m["acc"], m["tpr"], m["fpr"]
            if kind != "tune" and method not in JOINT:
                pattern.append(pattern_recall(s[yj == 1] > 0, Xj[yj == 1]))
        if pattern:  # what the detector believes about each family, and the truth per flow and per pattern
            first.append(float((model.score(X[y == 1]) > 0).mean()))
            known += [(t, j, *b, rec[t, j], pattern[j]) for j, b in enumerate(beliefs(model, first))]
            if method in OURS:
                if method == "shared":  # the share of flagged receipts according to their stored leaves alone
                    stored += [float((np.log(model.evidence(j)) > model.offset()).mean()) if len(model.receipt[j][0]) else None for j in range(len(model.receipt))]
                resists.append([model.audit(n)[-1][:2] for n in CONTRADICTIONS])
    per = [evaluate(model.score(t[split][0]), t[split][1]) for t in tasks]

    def forgetting(R):
        return float(np.mean([np.nanmax(R[j : T - 1, j]) - R[-1, j] for j in range(T - 1)]))

    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    out.update(cf=None if shared else forgetting(acc), rf=None if shared else forgetting(rec), params=int(model.param_count()),
               per_acc=[float(p["acc"]) for p in per], per_tpr=[float(p["tpr"]) for p in per],
               per_fpr=[float(p["fpr"]) for p in per])
    if kind != "tune":
        out["r1"] = float(np.mean([recall_at(model.score(t[split][0]), t[split][1]) for t in tasks]))
        out["flow_fpr"], out["group_fpr"] = benign_alarms(model, tasks, split)
        if method in OURS:  # share of the detected attacks for which the right family has the highest score
            A = [t[split][0][(t[split][1] == 1) & (model.score(t[split][0]) > 0)] for t in tasks]
            out["family"] = [float((model.family_scores(X).argmax(1) == i).mean()) if len(X) else None for i, X in enumerate(A)]
        if known:
            out["known"] = [[None if v is None else round(float(v), 4) for v in k] for k in known]
        if stored:
            out["stored"] = stored
            out["receipts"] = [sum(len(w) for w, _ in model.receipt), model._receipt_size()]  # how many, and the numbers they take
        if resists:  # per family: recall that survives so many contradicting flows, and its lower bound
            out["resists"] = np.round(resists, 4).tolist()
        # after each task: mean over the tasks seen so far
        out["steps"] = {k: [float(np.mean(R[t, : t + 1])) for t in range(T)] for k, R in (("acc", acc), ("tpr", rec), ("fpr", fpr))}
    if kind == "tune":
        sh = [evaluate(model.score(t["shift"][0]), t["shift"][1]) for t in tasks if len(t["shift"][1])]
        tpr = [m["tpr"] for m, t in zip(sh, tasks) if t["shift"][1].sum() >= 5]
        out["shift"] = float(0.5 * (np.mean(tpr) + 1 - np.mean([m["fpr"] for m in sh])))
        out["select"] = 0.5 * (out["f1"] + out["shift"])
    return dict(data=data, method=method, cfg=given, seed=seed, **out)


def run_batch(jobs):
    return [run(j) for j in jobs]


def make_batches(jobs, workers):
    """Loading a stream is slow, so a batch holds jobs of one stream only (networks: of few streams).
    Jobs of trees that can share a fit stay together."""
    jobs = sorted(jobs, key=lambda j: (j[0], j[3], j[4]))
    nets = [j for j in jobs if j[1] not in REFIT_FREE]
    size = max(1, len(nets) // (workers * 6))
    streams = {}
    for j in jobs:
        if j[1] in REFIT_FREE:
            streams.setdefault((j[0], j[3], j[4]), {}).setdefault((j[1], without_calib(j[2])), []).append(j)
    parts = -(-workers // max(1, len(streams)))
    batches = [[j for fit in list(s.values())[i::parts] for j in fit] for s in streams.values() for i in range(parts)]
    return [b for b in batches if b] + [nets[i : i + size] for i in range(0, len(nets), size)]


def run_all(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return [r for b in ex.map(run_batch, make_batches(jobs, workers)) for r in b]


def key(method, cfg):
    return json.dumps([method, cfg])


def ranked(rows, method, cfgs):
    score = {}
    for r in rows:
        score.setdefault(key(r["method"], r["cfg"]), []).append(r["select"])
    return sorted(cfgs, key=lambda c: -np.mean(score[key(method, c)]))


def best_config(rows, cfgs, method="afb"):
    """Best configuration among those that were run on every tuning seed."""
    n = {}
    for r in rows:
        n[key(r["method"], r["cfg"])] = n.get(key(r["method"], r["cfg"]), 0) + 1
    full = [c for c in cfgs if n.get(key(method, c), 0) == len(TUNING_SEEDS)]
    return ranked(rows, method, full or cfgs)[0]


def select_afb(rows):
    """One-standard-error rule: add the core only if it clearly beats the simpler slice path.

    "Clearly" means that the mean paired gain of the best model with a core over the best model
    without one exceeds its standard error over the tuning seeds.
    """
    plain, cored = (best_config(rows, [c for c in AFB_GRID if bool(c["core"]) == k]) for k in (False, True))
    a, b = ({r["seed"]: r["select"] for r in rows if key(r["method"], r["cfg"]) == key("afb", c)} for c in (plain, cored))
    gain = np.array([b[s] - a[s] for s in TUNING_SEEDS])
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    print(f"      core gain on validation {100*gain.mean():+.2f} (s.e. {100*se:.2f})", flush=True)
    return cored if gain.mean() > se else plain


def tune(data, workers, old=(), methods=(*METHODS, *TREES)):
    """Every configuration of every method on every tuning seed. There is no shortlist: scores differ so much
    between seeds that a shortlist made from few of them dropped good configurations.

    ``old`` holds rows of an earlier, interrupted or smaller run; matching jobs are not repeated.
    """
    done = {(key(r["method"], r["cfg"]), r["seed"]) for r in old}
    jobs = [(data, m, c, s, "tune") for m in methods for c in configs(m) for s in TUNING_SEEDS]
    rows = [*old, *run_all([j for j in jobs if (key(j[1], j[2]), j[3]) not in done], workers)]
    best = {}
    for m in methods:
        best[m] = select_afb(rows) if m == "afb" else ranked(rows, m, configs(m))[0]
        sel = [r for r in rows if key(r["method"], r["cfg"]) == key(m, best[m])]
        assert len(sel) == len(TUNING_SEEDS), (m, len(sel))
        print(f"{data:5s} {m:7s} n={len(sel)} val " + " ".join(f"{k}={100*np.mean([r[k] for r in sel]):6.2f}" for k in ("select", "f1", "acc", "tpr", "fpr", "shift")), best[m], flush=True)
    return best, rows


def budget_plan(best):
    """The tally forest with an alarm budget, against replay baselines given the same calibration."""
    plan = {m: best[m] for m in ("shared", "derpp", "ewc")}
    for e in BUDGETS:
        plan[f"shared:budget{e:g}"] = {**best["shared"], "calib": ("limit", e)}
        plan[f"derpp:budget{e:g}"] = {**best["derpp"], "calib": None, "group_eps": e}
        plan[f"ewc:budget{e:g}"] = {**best["ewc"], "calib": None, "group_eps": e}
    return plan


def hidden_plan(best):
    """Attacks of earlier families reappear in the benign-labelled traffic. No method uses a threshold rule here,
    because such rules would learn from the wrong labels too. All methods run with and without a filter, the
    replay networks also with half of their memory reserved for checking themselves."""
    plan = {}
    for m in (*REPLAY, "irf", "afb", "shared"):
        for h in HIDDEN:
            cfg = {**best[m], "calib": None, "hidden": h}
            plan[f"{m}:hidden{h:g}"] = cfg
            plan[f"{m}:hidden{h:g}:filter"] = {**cfg, "filter": True}
            if m in REPLAY:
                plan[f"{m}:hidden{h:g}:self_check"] = {**cfg, "self_check": True}
    return plan


def long_plan(best):
    """Many tasks. The settings come from the streams with four to seven tasks, and a threshold rule chosen there can
    silence a detector here, whatever the method. The main comparison therefore uses no rule for anyone. Methods
    that chose a rule are also run with it (``:rule``)."""
    ms = (*REPLAY, "irf", "afb", *OURS, "joint")
    return {m: {**best[m], "calib": None} for m in ms} | {f"{m}:rule": best[m] for m in ms if best[m].get("calib")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "final", "ablate", "budget", "hidden", "check", "long"])
    ap.add_argument("--data", nargs="+", choices=DATASETS)
    ap.add_argument("--long", nargs="+", choices=list(LONG), help="long: only these streams")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="reuse stored rows with the same settings")
    ap.add_argument("--dedup", action="store_true", help="drop test rows whose features also occur in training")
    ap.add_argument("--methods", nargs="+", choices=[*METHODS, *TREES, "afb_v1"], help="tune, final: only these methods")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for data in (a.long or list(LONG)) if a.stage == "long" else a.data or DATASETS:
        path = RESULTS / f"tuned_{LONG.get(data, data)}.json"  # the long streams use the settings of their dataset
        if a.stage == "tune":
            log = RESULTS / f"tuning_log_{data}.json"
            old = json.loads(log.read_text()) if a.resume and log.exists() else ()
            best, rows = tune(data, a.workers, old, methods=a.methods or (*METHODS, *TREES))
            if a.methods and path.exists():  # keep the choices already made for the other methods
                best = {**json.loads(path.read_text()), **best}
            path.write_text(json.dumps(best, indent=1))
            log.write_text(json.dumps(rows))
            continue
        best = json.loads(path.read_text())
        plan = {**best, "afb_v1": {}}
        if a.methods:
            plan = {m: plan[m] for m in a.methods}
        if a.stage == "ablate":
            old = ablations(best["afb"], json.loads((RESULTS / f"tuning_log_{data}.json").read_text()))
            plan = {m: best[m] for m in ("shared", "afb")}
            plan |= {f"shared:{k}": v for k, v in forest_ablations(best["shared"]).items()} | {f"afb:{k}": v for k, v in old.items()}
            if a.methods:
                plan = {m: c for m, c in plan.items() if m.split(":")[0] in a.methods}
        if a.stage == "budget":
            plan = budget_plan(best)
        if a.stage == "hidden":
            plan = hidden_plan(best)
        if a.stage == "check":  # replay methods that keep half of their stored flows for checking themselves
            plan = {f"{m}:self_check": {**best[m], "self_check": True} for m in REPLAY}
        if a.stage == "long":
            plan = long_plan(best)
        kind = "dedup" if a.dedup else "test"
        dest = RESULTS / f"{a.stage}_{data}{'_dedup' if a.dedup else ''}.json"
        old = json.loads(dest.read_text()) if dest.exists() else []
        jobs = [(data, m.split(":")[0], c, s, kind) for m, c in plan.items() for s in SEEDS]
        rows = []
        if a.resume:  # results are deterministic, so rows with the same settings need not be computed again
            wanted = {(key(j[1], j[2]), j[3]) for j in jobs}
            rows = [r for r in old if (key(r["method"], r["cfg"]), r["seed"]) in wanted]
            done = {(key(r["method"], r["cfg"]), r["seed"]) for r in rows}
            jobs = [j for j in jobs if (key(j[1], j[2]), j[3]) not in done]
        rows += run_all(jobs, a.workers)
        names = {key(m.split(":")[0], c): m for m, c in reversed(plan.items())}
        for r in rows:
            r["variant"] = names[key(r["method"], r["cfg"])]
        if a.methods:
            rows += [r for r in old if r["variant"] not in plan]
        dest.write_text(json.dumps(rows))
        for m in plan:
            sel = [r for r in rows if key(r["method"], r["cfg"]) == key(m.split(":")[0], plan[m])]
            print(f"{data:5s} {m:18s} P={sel[0]['params']} " + " ".join(f"{k}={100*np.mean([r[k] for r in sel]):6.2f}±{100*np.std([r[k] for r in sel], ddof=1):4.2f}" for k in ("acc", "f1", "tpr", "fpr", "pr", "r1", "cf", "rf", "flow_fpr", "group_fpr")), flush=True)


if __name__ == "__main__":
    main()
