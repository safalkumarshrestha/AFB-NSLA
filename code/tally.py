"""Tally forests: continual intrusion detection by counting.

Every attack family gets its own small forest, which is grown once and never reshaped. Each leaf
keeps two tallies, the mass of that family and the mass of benign traffic. Later benign flows are
dropped through all older forests, counted and discarded. Benign traffic is the common reference of
all families, so the odds of the families add up to the odds of "any attack".

The leaves never change, so a leaf number is a permanent address. Every family keeps the addresses of
a few withheld attack flows, its receipts. They tell at any later time how much of the family is still
detected, although the flows themselves are gone.
"""

import numpy as np
from scipy.special import gammaln
from sklearn.tree import DecisionTreeClassifier

from learners import SILENT, Buffer, class_weights, recall_bound, withheld_groups

TRUST = np.array([0.3, 1, 3, 10, 30, 100, 300, 1e3, 3e3, 1e4, 1e5])


class Forest:
    """Randomised trees that only serve as partitions of the feature space."""

    def __init__(self, X, y, w, trees, features, leaves, rng):
        self.trees = [
            DecisionTreeClassifier(max_leaf_nodes=leaves, max_features=features, min_samples_leaf=3,
                                   random_state=int(rng.integers(2**31))).fit(X, y, sample_weight=w * rng.exponential(size=len(w)))
            for _ in range(trees)
        ]

    def leaves(self, X):
        return [t.apply(X) if len(X) else np.zeros(0, int) for t in self.trees]

    def count(self, X, w=1.0):
        """Mass of the rows of X in every leaf, one array per tree."""
        return [w * np.bincount(i, minlength=t.tree_.node_count) for i, t in zip(self.leaves(X), self.trees)]

    def size(self):
        """A split stores a feature and a threshold, a leaf two tallies, the shape one bit per node."""
        n = [t.tree_.node_count for t in self.trees]
        return sum(2 * k for k in n) + int(np.ceil(sum(n) / 32))


def leaves_for(values, trees):
    """Largest number of leaves per tree such that the forest stores at most ``values`` numbers."""
    return max(2, int(((values - 1) / trees / (2 + 1 / 32) + 1) / 2))


def trust(current, stored):
    """How far the current benign traffic can stand in for older traffic, decided from the data.

    Model: the older traffic is spread over the leaves of a tree like a draw from a Dirichlet
    distribution that is centred on the current traffic and has concentration kappa; the stored
    flows are a sample of it. Returns the kappa with the highest marginal likelihood over all trees.
    A large kappa means that the traffic has not changed.
    """
    ll = np.zeros(len(TRUST))
    for c, s in zip(current, stored):
        p, seen = (c + 0.5) / (c + 0.5).sum(), s > 0
        a = TRUST[:, None] * p[seen]
        ll += gammaln(TRUST) - gammaln(TRUST + s.sum()) + (gammaln(a + s[seen]) - gammaln(a)).sum(1)
    return TRUST[ll.argmax()]


class Tallies:
    """Shared by both forests: thresholds from withheld groups, chosen after fitting if desired.

    Counting further benign flows can only lower a score. The withheld flows can therefore be
    counted as well once their scores are known, and the false-alarm rate stays bounded.
    """

    calib, cal = None, None

    def offset(self):
        """None: 0. ("set", e): alarms for at most a share e of benign groups. ("limit", e): the
        same, but never below 0."""
        if self.calib is None:
            return 0.0
        kind, e = self.calib
        k = int(e * (len(self.cal) + 1))
        c = float(np.sort(self.cal)[len(self.cal) - k]) if k else SILENT
        return max(0.0, c) if kind == "limit" else c

    def score(self, X):
        return self.raw(X) - self.offset()


class TallyForest(Tallies):
    """One forest per attack family; the odds of the families against benign traffic add up.

    Benign traffic from before a forest was grown cannot be counted. It is estimated from the current
    traffic and from ``memory`` stored flows, and ``kappa`` says how far the current traffic can stand
    in for it: None decides from the data, 0 uses the stored flows only. Without stored flows the
    current traffic is all there is. For the ablation, ``later=False`` stops counting once a forest is
    grown and ``pool='max'`` replaces the sum of the odds.

    ``receipts``: a tenth of the attack patterns of every family, at most this many, is neither used for
    growing nor counted. Only the leaves of one flow per pattern are kept, for ``audit``.
    """

    def __init__(self, n_tasks, seed=0, shape=(6, 0.5), calib=None, pos_cap=5.0, values=8000, memory=200,
                 kappa=None, pool="sum", later=True, receipts=100):
        self.trees, self.features = shape
        values, self.receipts, self.receipt = values // n_tasks, receipts, []
        self.bits = int(np.ceil(np.log2(leaves_for(values, self.trees))))
        self.leaves = leaves_for(values - self._receipt_size(receipts), self.trees)
        self.calib, self.pos_cap, self.memory, self.kappa, self.pool, self.later = calib, pos_cap, memory, kappa, pool, later
        self.rng = np.random.default_rng([seed, 53])
        self.family = []  # one (forest, attack tallies, benign tallies) per attack family
        self.buf, self.seen = None, 0  # uniform sample of all earlier benign flows, and their number

    def _receipt_size(self, n):
        """A receipt is one leaf number per tree; given in numbers of 32 bits."""
        return int(np.ceil(n * self.trees * self.bits / 32))

    def param_count(self):
        return sum(f.size() for f, _, _ in self.family) + sum(self._receipt_size(len(r[0])) for r in self.receipt)

    def _tally(self, B):
        for f, _, b in self.family:
            for t, c in zip(b, f.count(B)):
                t += c

    def _trust(self, current, stored):
        return trust(current, stored) if self.kappa is None else self.kappa

    def fit_task(self, X, y):
        A, B = X[y == 1], X[y == 0]
        if not len(B):
            raise ValueError("every task needs benign traffic")
        if not len(A):  # no new attack: there is only traffic to count
            self._tally(B)
            self._store(B)
            return
        gone, R = withheld_groups(self.rng, A, 0.1, self.receipts, 0)
        A = A[~gone]
        out, C = withheld_groups(self.rng, B)
        T, S, old, N = B[~out], B[:0] if self.buf is None else self.buf, self.family, self.seen
        n, m = len(T), len(S)

        def share(current, stored):
            """Weight of the current and of the stored flows in the estimate of the older traffic."""
            k = self._trust(current, stored) if m else 1.0
            return k / (k + m) / n, 1 / (k + m)

        # the older forests show how much the benign traffic has changed
        u, v = share([c for f, _, _ in old for c in f.count(T)], [c for f, _, _ in old for c in f.count(S)]) if N else (0.0, 0.0)
        if self.later:
            self._tally(T)
        up = min(self.pos_cap, max(1.0, len(B) / max(1, len(A))))  # rare families count more
        P = np.concatenate([A, T, S])
        f = Forest(P, np.arange(len(P)) < len(A), np.repeat([up, 1 + N * u, N * v], [len(A), n, m]), self.trees,
                   self.features, self.leaves, self.rng)
        b, s = f.count(T), f.count(S)
        if N:
            u, v = share(b, s)
            b = [c + N * (u * c + v * q) for c, q in zip(b, s)]
        self.family.append((f, f.count(A, up), b))
        self.receipt.append(f.leaves(R))
        self.cal = self.raw(C)
        if self.later:
            self._tally(B[out])
        self._store(B)

    def _store(self, B):
        """Keep a uniform sample of all benign flows seen so far."""
        self.buf = B[:0] if self.buf is None else self.buf
        n, m = len(B), min(self.memory, self.seen + len(B))
        k = min(n, max(m - len(self.buf), self.rng.binomial(m, n / (n + self.seen))))
        old = self.buf[self.rng.choice(len(self.buf), m - k, False)] if m > k else self.buf[:0]
        self.buf = np.concatenate([old, B[self.rng.choice(n, k, False)]])
        self.seen += n

    @staticmethod
    def _odds(leaves, at, bt, extra=0):
        """Log-odds of one family against benign traffic in the given leaves, averaged over the trees."""
        return np.mean([np.log((a[i] + 0.05) / (b[i] + 1 + extra)) for i, a, b in zip(leaves, at, bt)], axis=0)

    def family_scores(self, X):
        """Log-odds of every attack family against benign traffic: which family raises an alarm?"""
        return np.stack([self._odds(f.leaves(X), at, bt) for f, at, bt in self.family], axis=1)

    def audit(self, extra=0, level=0.95):
        """How much of every family is still detected, told from its receipts and the tallies alone.

        Returns for every family the share of receipts that its own forest flags, a lower confidence
        bound on the recall for new patterns of the family, and the number of receipts. Other families
        only add evidence, so the recall of the whole detector is at least as high.
        ``extra``: the same after any further learning that counts at most that many benign-labelled
        flows, whatever they are and whatever else is learned, if the threshold does not rise.
        """
        out = []
        for (_, at, bt), r in zip(self.family, self.receipt):
            n, k = len(r[0]), int((self._odds(r, at, bt, extra) > self.offset()).sum())
            out.append((k / n if n else 0.0, recall_bound(k, n, level), n))
        return out

    def raw(self, X):
        z = self.family_scores(X)
        top = z.max(1)
        return top if self.pool == "max" else top + np.log(np.exp(z - top[:, None]).sum(1))


class IncrementalForest(Tallies):
    """The closest earlier idea, as a baseline: every task adds trees grown together with 200 stored
    flows, all later flows of both classes update the class counts in the leaves of all trees, and the
    posteriors of all trees are averaged (compare hi-RF, CIRF and XForest-Zero)."""

    def __init__(self, n_tasks, seed=0, shape=(6, 0.5), calib=None, pos_cap=5.0, values=8000):
        self.trees, self.features = shape
        self.leaves = leaves_for(values // n_tasks, self.trees)
        self.calib, self.pos_cap = calib, pos_cap
        self.rng, self.buf, self.grown = np.random.default_rng([seed, 47]), Buffer(200), []

    def param_count(self):
        return sum(f.size() for f, _ in self.grown)

    def _tally(self, X, y, up):
        for f, h in self.grown:
            for c in (0, 1):
                if (y == c).any():
                    for t, q in zip(h[c], f.count(X[y == c], up if c else 1.0)):
                        t += q

    def fit_task(self, X, y):
        ben = np.where(y == 0)[0]
        out, C = withheld_groups(self.rng, X[ben])
        keep = np.ones(len(y), bool)
        keep[ben[out]] = False
        up = float(class_weights(y, self.pos_cap)[y == 1][0])
        X0, y0, H = X, y, X[~keep]
        X, y = X[keep], y[keep]
        self._tally(X, y, up)
        w = np.where(y == 1, up, 1.0)
        if len(self.buf):  # stored flows make up a fifth of the weight, as for the boosted trees
            a, b, _ = self.buf.data()
            X, y, w = np.concatenate([X, a]), np.concatenate([y, b]), np.concatenate([w, np.full(len(a), w.sum() / 4 / len(a))])
        f = Forest(X, y, w, self.trees, self.features, self.leaves, self.rng)
        leaves = f.leaves(X)
        self.grown.append((f, [[np.bincount(i, w * (y == c), minlength=t.tree_.node_count) for i, t in zip(leaves, f.trees)] for c in (0, 1)]))
        self.cal = self.raw(C)
        self._tally(H, np.zeros(len(H)), up)
        self.buf.add(self.rng, X0, y0, np.zeros(len(y0), np.float32))

    def raw(self, X):
        p = np.mean([(a[i] + 0.05) / (a[i] + b[i] + 0.1) for f, (bt, at) in self.grown for i, a, b in zip(f.leaves(X), at, bt)], axis=0)
        return np.log(p / (1 - p))
