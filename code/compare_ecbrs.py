"""ECBRS (Amalapuram et al., NeurIPS 2023), a replay method made for intrusion detection, on our task streams.

    python code/compare_ecbrs.py tune     # training files only, 40 configurations on eight seeds, as for all methods
    python code/compare_ecbrs.py final    # writes results/ecbrs_final_<data>.json
    python code/compare_ecbrs.py long     # the streams with many tasks, without and with the chosen threshold rule

This is our implementation of the memory policy, following the paper and the authors' code
(https://github.com/amalapuram/CLbasedNIDS, commit 0fa7ac9, no licence file, so it is not included here). The policy
decides which flows are kept and which are replayed. Everything else is as for the other networks of this benchmark:
size, 200 stored flows, optimiser, class weights and threshold rules. Like the other replay methods it updates its
memory after each task. Its classes are benign traffic and the attack families, because no method here is told the
attack types within a family. The second idea of the paper, PAPA, approximates the search for interfering samples (MIR)
to save training time. It is not used.

This baseline was added after the first test results of round 7 had been seen (see results/PROTOCOL.md).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import benchmark as B  # sets BLAS to one thread before importing numpy
import numpy as np
from learners import SingleHead, _add, _backward, _forward, class_weights, fpr_offset, sigmoid, train

GRID = [dict(share=s, calib=q, pos_cap=c) for s in (0.1, 0.3, 0.5, 0.7) for q in B.CALIB for c in (1.0, 5.0)]


class BalancedReservoir:
    """Extended class-balancing reservoir sampling.

    When the memory is full and a flow of a class arrives that has never been the largest, a stored flow has to go.
    It is taken from the class that is most frequent in the stream, as long as this class holds more than ``share``
    of the memory, and otherwise from the class with the most stored flows among the rest. Classes that have once
    been chosen are ``full``: from then on they keep their number of flows, renewed by reservoir sampling.
    """

    def __init__(self, cap, share):
        self.cap, self.least = cap, int(share * cap)
        self.X, self.c = None, np.zeros(0, int)
        self.seen, self.held, self.full = {}, {}, set()

    def __len__(self):
        return len(self.c)

    @property
    def slots(self):
        """Stored attack flows per family, in the form of the other buffers."""
        return [(self.X[self.c == j], np.ones(int((self.c == j).sum()), int), None) for j in range(1, max(self.seen) + 1)]

    def add(self, rng, X, c):
        """Offer flows with their classes (0: benign, j: attack family j), one after another."""
        if self.X is None:
            self.X = np.zeros((0, X.shape[1]), X.dtype)
        n = min(self.cap - len(self), len(X))
        self.X, self.c = np.concatenate([self.X, X[:n]]), np.concatenate([self.c, c[:n]])
        for k in c[:n].tolist():
            self.seen[k], self.held[k] = self.seen.get(k, 0) + 1, self.held.get(k, 0) + 1
        u = rng.random((len(X), 2))
        for i, k in enumerate(c[n:].tolist(), n):
            self.seen[k] = self.seen.get(k, 0) + 1
            if k in self.full:
                if u[i, 0] > self.held.get(k, 0) / self.seen[k]:
                    continue
                out = k
            else:
                top = max(self.seen, key=self.seen.get)
                rest = [q for q in self.held if q != top]
                out = top if self.held.get(top, 0) > self.least or not rest else max(rest, key=self.held.get)
                self.full.add(out)
            rows = np.flatnonzero(self.c == out)
            r = rows[int(u[i, 1] * len(rows))]
            self.X[r], self.c[r] = X[i], k
            self.held[out] -= 1
            self.held[k] = self.held.get(k, 0) + 1

    def weights(self):
        """Replay probabilities. Every class is drawn equally often; the most frequent one more often once it is at its minimum."""
        top = max(self.seen, key=self.seen.get)
        w = {k: 1.0 if k == top and n == self.least else 1.0 / n for k, n in self.held.items() if n}
        w = np.array([w[k] for k in self.c.tolist()])
        return w / w.sum()


class ECBRS(SingleHead):
    """The shared network, trained with one loss over current and replayed flows. ``replay``: 75 % of the memory, as published."""

    def __init__(self, d, h, share=0.1, b_mem=200, **kw):
        super().__init__(d, h, "ecbrs", **kw)
        self.buf, self.replay = BalancedReservoir(b_mem, share), int(0.75 * b_mem)

    def fit_task(self, X, y):
        w, p, mem = class_weights(y, self.pos_cap), self.p, self.buf
        q = mem.weights() if len(mem) else None

        def grad(b):
            r = self.rng.choice(len(mem), min(self.replay, len(mem)), False, p=q) if q is not None else []
            n = len(b) + len(r)
            z, pre, h = _forward(p, X[b])
            g = _backward(p, X[b], pre, h, w[b] * (sigmoid(z) - y[b]) / n)
            if len(r):
                z, pre, h = _forward(p, mem.X[r])
                _add(g, _backward(p, mem.X[r], pre, h, (sigmoid(z) - (mem.c[r] > 0)) / n))
            return g

        train(p, grad, len(X), self.rng, self.epochs, self.lr)
        self.t += 1
        order = self.rng.permutation(len(X))
        mem.add(self.rng, X[order], np.where(y[order] == 1, self.t, 0))
        self.offset = fpr_offset(_forward(p, X)[0], y, self.calib)


_build = B.build


def build(method, d, seed, cfg, n_tasks=4):
    if method != "ecbrs":
        return _build(method, d, seed, cfg, n_tasks)
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    return ECBRS(d, (B.MAX_PARAMS - 1) // (d + 2), seed=seed, **cfg)


B.build = build  # so that benchmark.run can evaluate it like every other method, also in worker processes


def run_batch(jobs):
    return [B.run(j) for j in jobs]


def run_all(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return [r for b in ex.map(run_batch, B.make_batches(jobs, workers)) for r in b]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "final", "long"])
    ap.add_argument("--data", nargs="+", choices=B.DATASETS, default=B.DATASETS)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    tuned = B.RESULTS / "ecbrs_tuned.json"
    best = json.loads(tuned.read_text()) if tuned.exists() else {}
    for data in list(B.LONG) if a.stage == "long" else a.data:
        if a.stage == "tune":
            rows = run_all([(data, "ecbrs", c, s, "tune") for c in GRID for s in B.TUNING_SEEDS], a.workers)
            (B.RESULTS / f"ecbrs_tuning_log_{data}.json").write_text(json.dumps(rows))
            best[data] = B.ranked(rows, "ecbrs", GRID)[0]
            tuned.write_text(json.dumps(best, indent=1))
            rows = [r for r in rows if B.key("ecbrs", r["cfg"]) == B.key("ecbrs", best[data])]
        else:
            cfg = best[B.LONG.get(data, data)]
            plan = {"ecbrs": cfg}
            if a.stage == "long":  # as in benchmark.long_plan
                plan = {"ecbrs": {**cfg, "calib": None}} | ({"ecbrs:rule": cfg} if cfg["calib"] else {})
            rows = run_all([(data, "ecbrs", c, s, "test") for c in plan.values() for s in B.SEEDS], a.workers)
            names = {B.key("ecbrs", c): m for m, c in plan.items()}
            for r in rows:
                r["variant"] = names[B.key("ecbrs", r["cfg"])]
            (B.RESULTS / f"ecbrs_{a.stage}_{data}.json").write_text(json.dumps(rows))
        print(f"{data:6s} n={len(rows)} " + " ".join(f"{k}={100 * np.mean([r[k] for r in rows]):.2f}" for k in ("acc", "f1", "tpr", "fpr")), best[B.LONG.get(data, data)], flush=True)


if __name__ == "__main__":
    main()
