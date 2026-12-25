"""Continual learners for the corrected benchmark.

All methods share one trainer (Adam, cosine decay, class-weighted BCE), one replay buffer
implementation and one threshold-calibration option, so differences come from the
continual-learning mechanism rather than from the training recipe.
"""

import numpy as np
from scipy.stats import beta

EPS = 1e-8
SILENT = 1e6  # threshold of a model that may never raise an alarm; finite, so that scores can still be ranked


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _init(rng, d, h):
    return {
        "W1": rng.normal(0, np.sqrt(2.0 / d), (d, h)).astype(np.float32),
        "b1": np.zeros(h, np.float32),
        "W2": rng.normal(0, np.sqrt(2.0 / h), (h, 1)).astype(np.float32),
        "b2": np.zeros(1, np.float32),
    }


def _forward(p, X):
    pre = X @ p["W1"] + p["b1"]
    h = np.maximum(pre, 0.0)
    return (h @ p["W2"] + p["b2"]).ravel(), pre, h


def _backward(p, X, pre, h, dz):
    dz = dz[:, None].astype(np.float32)
    dp = (dz @ p["W2"].T) * (pre > 0)
    return {"W1": X.T @ dp, "b1": dp.sum(0), "W2": h.T @ dz, "b2": dz.sum(0)}


def _add(g, g2):
    for k in g:
        g[k] = g[k] + g2[k]


def train(params, grad_fn, n, rng, epochs=20, lr=5e-3, batch=256, post=None):
    """Adam with cosine decay. ``post(params, before)`` sees the realised update."""
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v2 = {k: np.zeros_like(v) for k, v in params.items()}
    total, step = epochs * int(np.ceil(n / batch)), 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            step += 1
            g = grad_fn(order[s : s + batch])
            rate = lr * 0.5 * (1.0 + np.cos(np.pi * step / total))
            before = {k: a.copy() for k, a in params.items()} if post else None
            for k, a in params.items():
                gk = np.clip(g[k], -5.0, 5.0)
                m[k] = 0.9 * m[k] + 0.1 * gk
                v2[k] = 0.999 * v2[k] + 0.001 * gk * gk
                a -= (rate * (m[k] / (1 - 0.9**step)) / (np.sqrt(v2[k] / (1 - 0.999**step)) + EPS)).astype(a.dtype)
            if post:
                post(params, before)


def class_weights(y, cap=5.0):
    pos = min(cap, max(1.0, (y == 0).sum() / max(1, (y == 1).sum())))
    return np.where(y == 1, pos, 1.0).astype(np.float32)


def fpr_offset(z, y, calib):
    """Decision offset from benign training logits.

    None: keep 0. ("set", e): make the empirical FPR exactly e. ("limit", e): only raise the
    threshold, and only if the FPR would otherwise exceed e.
    """
    if calib is None:
        return 0.0
    kind, e = calib
    c = float(np.quantile(z[y == 0], 1.0 - e))
    return max(0.0, c) if kind == "limit" else c


def withheld_groups(rng, B, frac=0.2, cap=5000, least=1):
    """Withhold whole groups of near-identical flows, for calibration or for checking.

    Traffic arrives in bursts of near-identical flows, so single flows are not exchangeable;
    groups are a better unit. Returns the mask of the withheld rows and one random
    representative of each withheld group. At least one group always remains for training.
    """
    k = np.unique(np.round(B, 2), axis=0, return_inverse=True)[1].ravel()
    n = k.max() + 1
    out = np.isin(k, rng.permutation(n)[: min(n - 1, max(least, min(cap, int(frac * n))))])
    p = rng.permutation(np.where(out)[0])
    return out, B[p[np.unique(k[p], return_index=True)[1]]]


def recall_bound(k, n, level=0.95):
    """One-sided lower confidence bound (Clopper-Pearson) on the recall if k of n withheld patterns are detected."""
    return float(beta.ppf(1 - level, k, n - k + 1)) if k else 0.0


def withhold_groups(rng, X, y):
    """The rows that remain for training, and the representatives of the withheld groups."""
    ben = np.where(y == 0)[0]
    out, reps = withheld_groups(rng, X[ben])
    keep = np.ones(len(y), bool)
    keep[ben[out]] = False
    return X[keep], y[keep], reps


class Buffer:
    """Class-stratified replay memory, at most ``cap`` rows split evenly over seen tasks."""

    def __init__(self, cap=200):
        self.cap, self.slots = cap, []

    def __len__(self):
        return sum(len(s[0]) for s in self.slots)

    def data(self):
        return tuple(np.concatenate([s[i] for s in self.slots]) for i in range(3))

    def add(self, rng, X, y, z):
        q = self.cap // (len(self.slots) + 1)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        na = min(len(pos), q // 2)
        sel = rng.permutation(np.concatenate([rng.choice(pos, na, False), rng.choice(neg, min(len(neg), q - na), False)]))
        self.slots = [self._shrink(s, q) for s in self.slots] + [(X[sel], y[sel], z[sel])]

    @staticmethod
    def _shrink(slot, q):
        X, y, z = slot
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        na = min(len(pos), max(q // 2, q - len(neg)))
        keep = np.concatenate([pos[:na], neg[: q - na]])
        return X[keep], y[keep], z[keep]


class SingleHead:
    """One shared MLP. ``mode``: ft | frozen | joint | ewc | lwf | gpm | gpmr | er | derpp."""

    REPLAY = ("ewc", "gpmr", "er", "derpp")

    def __init__(self, d, h, mode, seed=0, calib=None, pos_cap=5.0, b_mem=200, epochs=20, lr=5e-3, **hp):
        self.rng = np.random.default_rng([seed, 23])
        self.p, self.mode, self.calib, self.pos_cap, self.hp = _init(self.rng, d, h), mode, calib, pos_cap, hp
        self.epochs, self.lr, self.offset, self.t = epochs, lr, 0.0, 0
        self.buf = Buffer(b_mem) if mode in self.REPLAY else None
        self.old = self.fisher = None
        self.U = {"W1": np.zeros((d + 1, 0)), "W2": np.zeros((h + 1, 0))}  # bias-augmented bases

    def param_count(self):
        return sum(a.size for a in self.p.values())

    def score(self, X):
        return _forward(self.p, X)[0] - self.offset

    def fit_task(self, X, y):
        if self.mode == "frozen" and self.t > 0:
            return
        w, p, hp = class_weights(y, self.pos_cap), self.p, self.hp
        mem = self.buf.data() if self.buf is not None and len(self.buf) else None
        teacher = {k: a.copy() for k, a in p.items()} if self.mode == "lwf" and self.t else None

        def grad(b):
            Xb = X[b]
            z, pre, h = _forward(p, Xb)
            q = sigmoid(z)
            dz = w[b] * (q - y[b]) / len(b)
            if teacher is not None:
                dz = dz + hp["lam"] * (q - sigmoid(_forward(teacher, Xb)[0])) / len(b)
            g = _backward(p, Xb, pre, h, dz)
            if mem is not None:
                r = self.rng.choice(len(mem[0]), min(64, len(mem[0])), False)
                Xm, ym, zm = (a[r] for a in mem)
                z, pre, h = _forward(p, Xm)
                dz = hp.get("beta", 1.0) * (sigmoid(z) - ym)
                if self.mode == "derpp":
                    dz = dz + hp["alpha"] * (z - zm)
                _add(g, _backward(p, Xm, pre, h, dz / len(r)))
            if self.fisher is not None:
                for k in g:
                    g[k] = g[k] + hp["lam"] * self.fisher[k] * (p[k] - self.old[k])
            return g

        gpm = self.mode in ("gpm", "gpmr") and self.t > 0
        train(p, grad, len(X), self.rng, self.epochs, self.lr, post=self._project if gpm else None)
        self._consolidate(X, y)
        self.offset = fpr_offset(_forward(p, X)[0], y, self.calib)
        self.t += 1

    def _project(self, p, before):
        # Project the realised Adam step (not just the gradient): Adam's per-coordinate
        # scaling would otherwise leave the null space. Biases are part of the basis.
        for w, b in (("W1", "b1"), ("W2", "b2")):
            U = self.U[w]
            step = np.vstack([p[w] - before[w], (p[b] - before[b])[None, :]])
            step -= U @ (U.T @ step)
            p[w][:] = before[w] + step[:-1]
            p[b][:] = before[b] + step[-1]

    def _consolidate(self, X, y):
        p = self.p
        if self.mode in ("gpm", "gpmr"):
            s = self.rng.choice(len(X), min(512, len(X)), False)
            for k, R in (("W1", X[s]), ("W2", _forward(p, X[s])[2])):
                R = np.hstack([R, np.ones((len(R), 1))]).T.astype(np.float64)
                U, tot = self.U[k], (R**2).sum()
                res = R - U @ (U.T @ R)
                Q, S, _ = np.linalg.svd(res, full_matrices=False)
                have = tot - (res**2).sum()
                need = int(np.sum(have + np.concatenate([[0], np.cumsum(S**2)[:-1]]) < self.hp["thr"] * tot))
                need = min(need, R.shape[0] - U.shape[1])
                self.U[k] = np.linalg.qr(np.hstack([U, Q[:, :need]]))[0]
        if self.mode == "ewc":
            s = self.rng.choice(len(X), min(2000, len(X)), False)
            z, pre, h = _forward(p, X[s])
            dz = (sigmoid(z) - y[s])[:, None]
            dp = (dz @ p["W2"].T) * (pre > 0)
            F = {"W1": (X[s] ** 2).T @ dp**2 / len(s), "b1": (dp**2).mean(0),
                 "W2": (h**2).T @ dz**2 / len(s), "b2": (dz**2).mean(0)}
            self.fisher = F if self.fisher is None else {k: self.fisher[k] + F[k] for k in F}
            self.old = {k: a.copy() for k, a in p.items()}
        if self.buf is not None:
            self.buf.add(self.rng, X, y, _forward(p, X)[0])


class SlicePath:
    """Stable path: a frozen Task-0 network plus isolated low-rank specialist slices.

    Score = max_j (z_j - c_j). Slice j is trained on task j only, so nothing teaches it to fire
    on other tasks' benign traffic, and no flow has to be stored: of each task we keep only a
    basis of its attack directions. c_j >= 0 is raised only if slice j exceeds its FPR limit.
    Frozen slices can only add detections, so this path's attack recall never drops, and its
    false-positive rate is at most the sum of the slices' rates.
    """

    def __init__(self, d, h=32, rank=8, n_slices=3, seed=0, limit=0.03, pos_cap=1.0, epochs=20, lr=5e-3, null_space=True):
        self.rng = np.random.default_rng([seed, 23])
        self.d, self.h, self.rank, self.r_max = d, h, rank, rank * n_slices
        self.calib = None if limit is None else ("limit", limit)
        self.pos_cap, self.epochs, self.lr, self.null_space = pos_cap, epochs, lr, null_space
        self.p0, self.slices, self.offsets = _init(self.rng, d, h), [], []
        self.U, self.mu, self.buf = np.zeros((d, 0)), None, None

    def param_count(self):
        return sum(a.size for a in self.p0.values()) + self.r_max * (self.d + self.h + 1) + len(self.slices) * (self.h + 1)

    def _slice_forward(self, s, X, base):
        za = X @ s["A"].T + s["a"]
        ha = np.maximum(za, 0.0)
        pre = base + ha @ s["B"].T
        h = np.maximum(pre, 0.0)
        return (h @ s["W2"] + s["b2"]).ravel(), za, ha, pre, h

    def slice_logits(self, X):
        base = X @ self.p0["W1"] + self.p0["b1"]
        z = [(np.maximum(base, 0.0) @ self.p0["W2"] + self.p0["b2"]).ravel()]
        z += [self._slice_forward(s, X, base)[0] for s in self.slices]
        return np.stack(z, 1) - np.array(self.offsets)

    def score(self, X):
        return self.slice_logits(X).max(1)

    def fit_task(self, X, y):
        w = class_weights(y, self.pos_cap)
        if not self.offsets:
            def grad(b):
                z, pre, h = _forward(self.p0, X[b])
                return _backward(self.p0, X[b], pre, h, w[b] * (sigmoid(z) - y[b]) / len(b))

            train(self.p0, grad, len(X), self.rng, self.epochs, self.lr)
            self.mu = X[y == 0].mean(0)
            z = _forward(self.p0, X)[0]
        else:
            z = self._fit_slice(X, y, w)
        self.offsets.append(fpr_offset(z, y, self.calib))
        self._update_subspace(X[y == 1])

    def _fit_slice(self, X, y, w):
        if (len(self.slices) + 1) * self.rank > self.r_max:
            raise ValueError("Rank pool exhausted: raise r_max or lower rank")
        P = np.eye(self.d) - self.U @ self.U.T if self.null_space else np.eye(self.d)
        P = P.astype(np.float32)
        s = {"A": self.rng.normal(0, 0.2, (self.rank, self.d)).astype(np.float32) @ P, "a": np.zeros(self.rank, np.float32),
             "B": self.rng.normal(0, 0.2, (self.h, self.rank)).astype(np.float32),
             "W2": self.p0["W2"].copy(), "b2": self.p0["b2"].copy()}
        base = X @ self.p0["W1"] + self.p0["b1"]

        def grad(b):
            z, za, ha, pre, h = self._slice_forward(s, X[b], base[b])
            dz = (w[b] * (sigmoid(z) - y[b]) / len(b))[:, None].astype(np.float32)
            dp = (dz @ s["W2"].T) * (pre > 0)
            da = (dp @ s["B"]) * (za > 0)
            return {"A": da.T @ X[b], "a": da.sum(0), "B": dp.T @ ha, "W2": h.T @ dz, "b2": dz.sum(0)}

        def post(p, _):
            p["A"][:] = p["A"] @ P

        train(s, grad, len(X), self.rng, self.epochs, self.lr, post=post if self.null_space else None)
        self.slices.append(s)
        return self._slice_forward(s, X, base)[0]

    def _update_subspace(self, A):
        A = A[self.rng.choice(len(A), min(100, len(A)), False)]
        C = (A - self.mu).astype(np.float64)
        res = C.T - self.U @ (self.U.T @ C.T)
        Q, S, _ = np.linalg.svd(res, full_matrices=False)
        if (S**2).sum() > EPS:
            k = int(np.searchsorted(np.cumsum(S**2) / (S**2).sum(), 0.80)) + 1
            k = min(k, max(0, self.d - 10 - self.U.shape[1]))
            self.U = np.linalg.qr(np.hstack([self.U, Q[:, :k]]))[0]


class AFBNSLA:
    """Stable slice path plus an optional plastic consensus core.

    The core is a small regularised network that keeps learning. ``fusion='mean'`` averages the
    two clipped logits; ``fusion='min'`` alerts only if both paths do, so its false-positive
    rate is at most that of either path. Without a core the model is the slice path alone.
    """

    CLIP = 8.0

    def __init__(self, stable, core=None, fusion="mean", calib=None):
        self.paths = [m for m in (stable, core) if m is not None]
        self.fusion, self.calib, self.offset = fusion, calib, 0.0

    @property
    def buf(self):
        return next((m.buf for m in self.paths if m.buf is not None), None)

    @property
    def epochs(self):
        return self.paths[0].epochs

    @epochs.setter
    def epochs(self, n):
        for m in self.paths:
            m.epochs = n

    def param_count(self):
        return sum(m.param_count() for m in self.paths)

    def _fused(self, X):
        if len(self.paths) == 1:
            return self.paths[0].score(X)
        Z = np.stack([np.clip(m.score(X), -self.CLIP, self.CLIP) for m in self.paths], 1)
        return Z.min(1) if self.fusion == "min" else Z.mean(1)

    def score(self, X):
        return self._fused(X) - self.offset

    def fit_task(self, X, y):
        for m in self.paths:
            m.fit_task(X, y)
        self.offset = fpr_offset(self._fused(X), y, self.calib)


class GroupCalibrated:
    """Gives a baseline the calibration data of the alarm-budget mode: its threshold is reset
    after every task to the 1 - eps quantile over withheld benign groups, and never below 0."""

    def __init__(self, model, eps, seed=0):
        self.m, self.eps, self.rng, self.offset = model, eps, np.random.default_rng([seed, 29]), 0.0

    @property
    def buf(self):
        return self.m.buf

    def param_count(self):
        return self.m.param_count()

    def fit_task(self, X, y):
        X, y, C = withhold_groups(self.rng, X, y)
        self.m.fit_task(X, y)
        z = np.sort(self.m.score(C))
        self.offset = max(0.0, float(z[-max(1, int(self.eps * (len(z) + 1)))])) if len(z) else SILENT

    def score(self, X):
        return self.m.score(X) - self.offset


class SelfChecked:
    """A replay method that keeps half of its 200 stored flows for checking itself: withheld attack
    flows that it never trains on, evenly divided over the families. The control for the receipts."""

    def __init__(self, model, n_tasks, seed=0):
        self.m, self.quota, self.rng, self.kept = model, 100 // n_tasks, np.random.default_rng([seed, 31]), []

    def param_count(self):
        return self.m.param_count()

    def fit_task(self, X, y):
        atk = np.where(y == 1)[0]
        out, reps = withheld_groups(self.rng, X[atk], 0.1, self.quota, 0)
        keep = np.ones(len(y), bool)
        keep[atk[out]] = False
        self.kept.append(reps)
        self.m.fit_task(X[keep], y[keep])

    def score(self, X):
        return self.m.score(X)

    def audit(self):
        """Per family: share of the withheld flows that raise an alarm, a lower bound on the recall, their number."""
        k = [int((self.m.score(R) > 0).sum()) if len(R) else 0 for R in self.kept]
        return [(a / len(R) if len(R) else 0.0, recall_bound(a, len(R)), len(R)) for a, R in zip(k, self.kept)]


class BoostedTrees:
    """Gradient-boosted trees, not limited to 8,000 parameters.

    ``mode``: 'replay' refits on each task plus 200 stored flows, 'joint' is fitted once on all
    data, 'spec' keeps one frozen ensemble per task and takes the maximum, as the slice path does.
    Trees overfit their training rows, so thresholds always come from withheld benign groups.
    ``calib`` can therefore be changed after fitting.
    """

    def __init__(self, mode, seed=0, tree=(0.1, 31), calib=None, pos_cap=5.0, iters=100):
        self.mode, self.seed, self.tree, self.calib, self.pos_cap, self.iters = mode, seed, tree, calib, pos_cap, iters
        self.rng, self.models, self.cal = np.random.default_rng([seed, 31]), [], []
        self.buf = Buffer(200) if mode == "replay" else None

    def param_count(self):  # a split stores a feature and a threshold, a leaf stores a value
        nodes = [p.nodes["is_leaf"] for m in self.models for it in m._predictors for p in it]
        return int(sum(2 * (1 - a.astype(int)).sum() + a.sum() for a in nodes))

    def fit_task(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier

        X, y, C = withhold_groups(self.rng, X, y)
        X0, y0 = X, y
        if self.buf is not None and len(self.buf):
            a, b, _ = self.buf.data()
            k = max(1, len(X) // (4 * len(a)))  # stored flows make up about a fifth of the weight
            X, y = np.concatenate([X] + [a] * k), np.concatenate([y] + [b] * k)
        m = HistGradientBoostingClassifier(max_iter=self.iters, learning_rate=self.tree[0], max_leaf_nodes=self.tree[1],
                                           early_stopping=False, random_state=self.seed)
        m.fit(X, y, sample_weight=class_weights(y, self.pos_cap))
        if self.mode != "spec":
            self.models, self.cal = [], []
        self.models.append(m)
        self.cal.append(m.decision_function(C))
        if self.buf is not None:
            self.buf.add(self.rng, X0, y0, np.zeros(len(y0), np.float32))

    def score(self, X):
        offsets = [fpr_offset(z, np.zeros(len(z)), self.calib) for z in self.cal]
        return np.max([m.decision_function(X) - c for m, c in zip(self.models, offsets)], axis=0)


class PublishedAFBNSLA:
    """The model and hyper-parameters of the original manuscript, unchanged."""

    def __init__(self, d, seed=0):
        from fb_nsla_real import FBNSLA

        self.rank = 6 if d >= 70 else 8
        self.m = FBNSLA(d, hid_dim=64, r_max=3 * self.rank, seed=seed)

    def param_count(self):
        return self.m.param_count()

    def fit_task(self, X, y):
        t = len(self.m.task_slices)
        self.m.fit_task(t, X.astype(np.float64), y, rank_alloc=self.rank, epochs=25, lr=0.008)

    def score(self, X):
        q = np.clip(self.m.predict_proba(X.astype(np.float64)), 1e-12, 1 - 1e-12)
        return np.log(q / (1 - q))
