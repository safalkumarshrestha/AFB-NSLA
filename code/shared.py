"""The tally forest with shared memory: all families draw on one budget, and nobody has to know how many will come.

Tallies add up. Two sibling leaves can therefore be merged at any time without any old data, and the result is
exactly the tree that would have counted without that split. After every task a new forest is grown generously;
then the least informative splits of all forests are removed until everything fits the budget again.

A receipt stays valid, because a merged leaf is still a permanent address. It is also more than an address: the
leaves of a flow bound every feature, so a receipt is a box in feature space. The box can be sent through the
forests of all other families, which tells how much evidence they add, although the flow itself is gone.
"""

import heapq

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from learners import recall_bound, withheld_groups
from tally import TallyForest, leaves_for


class Tree:
    """A partition that can only become coarser. Its tallies (a: attacks, b: benign) sit at the current leaves."""

    def __init__(self, X, y, w, features, leaves, rng):
        self.fitted = DecisionTreeClassifier(max_leaf_nodes=leaves, max_features=features, min_samples_leaf=3,
                                             random_state=int(rng.integers(2**31))).fit(X, y, sample_weight=w * rng.exponential(size=len(w)))
        t = self.fitted.tree_
        self.n, self.left, self.right, self.feature, self.cut = t.node_count, t.children_left, t.children_right, t.feature, t.threshold
        inner = np.where(self.left >= 0)[0]
        self.parent = np.full(self.n, -1)
        self.parent[self.left[inner]] = self.parent[self.right[inner]] = inner
        self.leaf = self.left < 0
        self.now = np.arange(self.n)  # current leaf that contains a leaf of the grown tree
        self.a, self.b = np.zeros(self.n), np.zeros(self.n)

    def grown_leaves(self, X):
        return self.fitted.apply(X) if len(X) else np.zeros(0, int)

    def count(self, X, w=1.0):
        return w * np.bincount(self.now[self.grown_leaves(X)], minlength=self.n)

    def mergeable(self, p):
        return p >= 0 and self.left[p] >= 0 and self.leaf[self.left[p]] and self.leaf[self.right[p]]

    def merge(self, p):
        pair = [self.left[p], self.right[p]]
        for z in (self.a, self.b):
            z[p] = z[pair].sum()
            z[pair] = 0
        self.leaf[pair], self.leaf[p] = False, True
        self.now[np.isin(self.now, pair)] = p

    def cost(self, p):
        """Information about the class, in nats times mass, that is lost if the children of p are merged."""
        def entropy(a, b):
            return sum(-np.where(z > 0, z * np.log(np.maximum(z, 1e-300) / np.maximum(a + b, 1e-300)), 0.0) for z in (a, b))

        pair = [self.left[p], self.right[p]]
        a, b = self.a[pair], self.b[pair]
        return float(entropy(a.sum(), b.sum()) - entropy(a, b).sum())

    def odds(self, extra=0):
        return np.log((self.a + 0.05) / (self.b + 1 + extra))

    def narrow(self, leaves, lo, hi):
        """Intersect the boxes (lo, hi] with the given current leaves, one per box."""
        for v in np.unique(leaves):
            rows, u = leaves == v, v
            while (p := self.parent[u]) >= 0:
                j, c = self.feature[p], self.cut[p]
                if self.left[p] == u:
                    hi[rows, j] = np.minimum(hi[rows, j], c)
                else:
                    lo[rows, j] = np.maximum(lo[rows, j], c)
                u = p

    def reachable(self, lo, hi):
        """Which current leaves a flow in each box can fall into (boxes x nodes)."""
        M = np.zeros((len(lo), self.n), bool)
        M[:, 0] = True
        for p in np.where(~self.leaf & (self.left >= 0))[0]:  # parents come before their children
            if M[:, p].any():
                j, c = self.feature[p], self.cut[p]
                M[:, self.left[p]] = M[:, p] & (lo[:, j] < c)
                M[:, self.right[p]] = M[:, p] & (hi[:, j] > c)
        return M & self.leaf


class SharedTallyForest(TallyForest):
    """See the module text. ``n_tasks`` is accepted for a common interface and ignored.

    ``grow``: share of the budget that a new forest may use before all forests are pruned together.
    ``earlier``: number of earlier families, those with the strongest evidence, whose leaves a receipt also stores.
    ``share``: largest part of the budget that receipts may take; every family keeps the same number of them.
    ``kappa``, ``pool`` and ``later`` are ablation controls, see ``TallyForest``.
    """

    def __init__(self, n_tasks=None, seed=0, shape=(6, 0.5), calib=None, pos_cap=5.0, values=8000, memory=200,
                 receipts=100, grow=0.5, earlier=1, share=0.2, kappa=None, pool="sum", later=True):
        self.trees, self.features = shape
        self.calib, self.pos_cap, self.values, self.memory = calib, pos_cap, values, memory
        self.receipts, self.grow, self.earlier, self.share = receipts, grow, earlier, share
        self.kappa, self.pool, self.later = kappa, pool, later
        self.rng = np.random.default_rng([seed, 53])
        self.family = []  # one list of trees per attack family
        self.receipt = []  # per family: (families, leaves), arrays of n x e and n x e x trees; the first is the own family
        self.buf, self.seen = None, 0

    # ---- storage in numbers of 32 bits: a split has a feature and a threshold, a leaf two tallies, the shape one bit per node
    def _forest_size(self):
        k = [int(t.leaf.sum()) for f in self.family for t in f]
        return sum(4 * n - 2 for n in k) + int(np.ceil(sum(2 * n - 1 for n in k) / 32))

    def _receipt_size(self, n=None):
        """Every stored leaf costs its number, every earlier family its name."""
        leaf = int(np.ceil(np.log2(max([2, *(t.leaf.sum() for f in self.family for t in f)]))))
        bits = 0
        for j, (who, _) in enumerate(self.receipt):
            e = who.shape[1]
            bits += (len(who) if n is None else min(n, len(who))) * (e * self.trees * leaf + (e - 1) * int(np.ceil(np.log2(max(2, j)))))
        return int(np.ceil(bits / 32))

    def param_count(self):
        return self._forest_size() + self._receipt_size()

    # ---- learning
    def _tally(self, B):
        for f in self.family:
            for t in f:
                t.b += t.count(B)

    def fit_task(self, X, y):
        A, B = X[y == 1], X[y == 0]
        if not len(B):
            raise ValueError("every task needs benign traffic")
        if not len(A):
            self._tally(B)
            self._store(B)
            return
        gone, R = withheld_groups(self.rng, A, 0.1, self.receipts, 0)
        A = A[~gone]
        out, C = withheld_groups(self.rng, B)
        T, S, N = B[~out], B[:0] if self.buf is None else self.buf, self.seen
        n, m = len(T), len(S)

        def share(trees):
            """Weight of the current and of the stored flows in the estimate of the older traffic."""
            k = self._trust([t.count(T)[t.leaf] for t in trees], [t.count(S)[t.leaf] for t in trees]) if m else 1.0
            return k / (k + m) / n, 1 / (k + m)

        u, v = share([t for f in self.family for t in f]) if N and self.family else (0.0, 0.0)
        if self.later:
            self._tally(T)
        up = min(self.pos_cap, max(1.0, len(B) / max(1, len(A))))
        P = np.concatenate([A, T, S])
        w = np.repeat([up, 1 + N * u, N * v], [len(A), n, m])
        f = [Tree(P, np.arange(len(P)) < len(A), w, self.features, leaves_for(self.values * self.grow, self.trees), self.rng)
             for _ in range(self.trees)]
        u, v = share(f) if N else (0.0, 0.0)
        for t in f:
            t.a, t.b = t.count(A, up), (1 + N * u) * t.count(T) + N * v * t.count(S)
        self.family.append(f)
        self.receipt.append(self._issue(R))
        self._prune()
        self.cal = self.raw(C)
        if self.later:
            self._tally(B[out])
        self._store(B)

    def _issue(self, R):
        """Receipts of the newest family for the withheld flows R."""
        j, n = len(self.family) - 1, len(R)
        who = np.full((n, 1), j)
        if n and j:
            Z = self.family_scores(R)[:, :j]
            who = np.concatenate([who, np.argsort(-Z, axis=1)[:, : self.earlier]], axis=1)
        L = np.stack([np.stack([t.grown_leaves(R) for t in f], 1) for f in self.family], 1)  # n x families x trees
        return who, np.take_along_axis(L, who[:, :, None], 1)

    def _prune(self):
        """Merge the pairs of leaves whose split tells least, over all forests, until everything fits."""
        n = max(len(who) for who, _ in self.receipt)
        while n and self._receipt_size(n) > self.share * self.values:
            n -= 1
        self.receipt = [(who[:n], at[:n]) for who, at in self.receipt]  # they are in random order
        trees = [t for f in self.family for t in f]
        heap = [(t.cost(p), i, int(p)) for i, t in enumerate(trees) for p in np.where(t.left >= 0)[0] if t.mergeable(p)]
        heapq.heapify(heap)
        while heap and (over := self.param_count() - self.values) > 0:
            for _ in range(max(1, over // 5)):  # a merge frees just over four numbers
                if heap:
                    _, i, p = heapq.heappop(heap)
                    trees[i].merge(p)
                    if trees[i].mergeable(q := trees[i].parent[p]):
                        heapq.heappush(heap, (trees[i].cost(q), i, int(q)))

    # ---- detection
    def family_scores(self, X):
        return np.stack([np.mean([t.odds()[t.now[t.grown_leaves(X)]] for t in f], axis=0) for f in self.family], axis=1)

    # ---- self-audit
    def evidence(self, j, extra=0):
        """Odds of family j's receipts that follow from their stored leaves alone (never too high)."""
        who, at = self.receipt[j]
        Z = np.zeros(who.shape)
        for k in np.unique(who):
            row, col = np.where(who == k)
            Z[row, col] = np.mean([t.odds(extra)[t.now[at[row, col, i]]] for i, t in enumerate(self.family[k])], axis=0)
        return np.exp(Z).sum(1)

    def estimate(self, j, draws=50):
        """Expected share of family j's receipts that the whole detector flags. Where a leaf is not stored, it is
        drawn from the leaves that the box of the receipt can reach, in proportion to the traffic in them."""
        who, at = self.receipt[j]
        n, d = len(who), self.family[j][0].fitted.n_features_in_
        rng, lo, hi = np.random.default_rng(j), np.full((n, d), -np.inf), np.full((n, d), np.inf)
        for k in np.unique(who):
            row, col = np.where(who == k)
            l, h = lo[row], hi[row]
            for i, t in enumerate(self.family[k]):
                t.narrow(t.now[at[row, col, i]], l, h)
            lo[row], hi[row] = l, h
        total = np.repeat(self.evidence(j)[:, None], draws, axis=1)
        for k, f in enumerate(self.family):
            rows = np.where((who != k).all(1))[0]
            if len(rows):
                z = np.zeros((len(rows), draws))
                for t in f:
                    c = (t.reachable(lo[rows], hi[rows]) * (t.a + t.b + 1e-9)).cumsum(1)
                    r = rng.random((len(rows), draws)) * c[:, -1:]
                    z += t.odds()[[np.searchsorted(ci, ri, side="right").clip(max=t.n - 1) for ci, ri in zip(c, r)]]
                total[rows] += np.exp(z / len(f))
        return float((np.log(total) > self.offset()).mean())

    def audit(self, extra=0, level=0.95):
        """Per family: estimated recall, lower confidence bound, and number of receipts.

        The bound only uses stored leaves; further families can only add evidence. ``extra``: both values after any
        further learning that counts at most that many contradicting flows, as long as the threshold does not rise
        and the forests involved are not pruned further. The estimate then also uses stored leaves only.
        """
        out = []
        for j, (who, _) in enumerate(self.receipt):
            n = len(who)
            k = int((np.log(self.evidence(j, extra)) > self.offset()).sum()) if n else 0
            out.append(((k / n if extra else max(k / n, self.estimate(j))) if n else 0.0, recall_bound(k, n, level), n))
        return out
