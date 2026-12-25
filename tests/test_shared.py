"""Invariants of the tally forest with shared memory. Synthetic data only."""

import copy
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import shared
from shared import SharedTallyForest
from test_core import D, make_tasks


def noisy(T, n=2000, seed=3):
    """Streams whose labels are partly wrong, so that forests want many leaves and have to be pruned."""
    rng = np.random.default_rng(seed)
    return [(X, np.where(rng.random(len(y)) < 0.2, 1 - y, y)) for X, y in make_tasks(T, n, seed)]


@pytest.fixture
def withheld(monkeypatch):
    """The attack flows behind the receipts, which the model itself does not keep."""
    kept, split = [], shared.withheld_groups

    def spy(rng, B, *a):
        out = split(rng, B, *a)
        if a:
            kept.append(out[1])
        return out

    monkeypatch.setattr(shared, "withheld_groups", spy)
    return kept


def fit(tasks, **k):
    m = SharedTallyForest(seed=1, **k)
    for t in tasks:
        m.fit_task(*t)
    return m


@pytest.mark.parametrize("T,shape", [(1, (6, 0.5)), (4, (3, 0.25)), (9, (6, 0.5))])
def test_everything_fits_the_budget_after_every_task(T, shape):
    m = SharedTallyForest(shape=shape)
    for t in noisy(T):
        m.fit_task(*t)
        assert m.param_count() <= 8000 and m._receipt_size() <= 0.2 * 8000 and len(m.buf) <= 200


def test_the_number_of_tasks_is_not_used():
    a, b = SharedTallyForest(2, seed=4), SharedTallyForest(33, seed=4)
    for t in noisy(3):
        a.fit_task(*t)
        b.fit_task(*t)
    X = make_tasks()[0][0]
    assert np.array_equal(a.raw(X), b.raw(X)) and "n_tasks" not in inspect.getsource(SharedTallyForest).split('"""', 2)[2].split("):", 1)[1]


def test_a_merged_tree_has_the_tallies_of_a_tree_that_never_had_the_split():
    m = fit(noisy(2))
    t = copy.deepcopy(m.family[0][0])
    B, before = noisy(1, seed=8)[0][0], copy.deepcopy(t)
    p = next(p for p in range(t.n) if t.mergeable(p))
    # merging and then counting is the same as counting and then merging
    t.merge(p)
    t.b += t.count(B)
    before.b += before.count(B)
    before.merge(p)
    assert np.array_equal(t.a, before.a) and np.allclose(t.b, before.b) and np.array_equal(t.now, before.now)


def test_pruning_keeps_all_mass_and_removes_the_least_informative_splits_first():
    m = fit(noisy(3))
    big = fit(noisy(3), values=80_000, grow=0.05)  # the same forests, never pruned
    for f, g in zip(m.family[:1], big.family[:1]):
        for t, u in zip(f, g):
            assert t.a.sum() == pytest.approx(u.a.sum()) and (t.a[~t.leaf] == 0).all() and (t.b[~t.leaf] == 0).all()
    t = m.family[-1][0]
    costs = [t.cost(p) for p in range(t.n) if t.mergeable(p)]
    assert min(costs) >= -1e-9


def test_receipts_follow_the_withheld_flows_through_every_pruning(withheld):
    m = SharedTallyForest(seed=2)
    for t in noisy(6):
        m.fit_task(*t)
        for j, (who, at) in enumerate(m.receipt):
            R = withheld[j][: len(who)]
            Z = np.exp(m.family_scores(R))
            assert np.allclose(m.evidence(j), np.take_along_axis(Z, who, 1).sum(1))  # exact for the stored families
            assert (m.evidence(j) <= Z.sum(1) + 1e-9).all()  # and never more than the whole detector sees


def test_the_box_of_a_receipt_contains_its_flow_and_reaches_the_true_leaves(withheld):
    m = fit(noisy(5))
    for j, (who, at) in enumerate(m.receipt):
        n = len(who)
        R, lo, hi = withheld[j][:n], np.full((n, D), -np.inf), np.full((n, D), np.inf)
        for i, t in enumerate(m.family[j]):
            t.narrow(t.now[at[:, 0, i]], lo, hi)
        assert ((R > lo) & (R <= hi)).all()
        for f in m.family:
            for t in f:
                M = t.reachable(lo, hi)
                assert M[np.arange(n), t.now[t.grown_leaves(R)]].all() and not M[:, ~t.leaf].any()


def test_the_audit_is_repeatable_and_its_bound_stays_below_its_estimate():
    m = fit(noisy(5))
    a = m.audit()
    assert a == m.audit()
    for (p, lo, n), (q, lo2, _) in zip(a, m.audit(extra=100)):
        assert 0 <= lo <= p <= 1 and n > 0 and q <= p and lo2 <= lo


def test_the_bound_covers_the_true_recall_as_often_as_promised():
    hits, runs = 0, 100
    for seed in range(runs):
        rng = np.random.default_rng([seed, 5])

        def draw(n, attack):
            return (rng.normal(size=(n, 4)) + (1.2 if attack else 0.0)).astype(np.float32)

        m = SharedTallyForest(seed=seed, shape=(3, 0.5), values=1500)
        for _ in range(3):
            m.fit_task(np.vstack([draw(300, True), draw(300, False)]), np.repeat([1, 0], 300))
        hits += m.audit()[0][1] <= (m.score(draw(3000, True)) > 0).mean()
    assert hits / runs >= 0.90


@pytest.mark.parametrize("n", [5, 50])
def test_resistance_holds_against_worst_case_flows_if_nothing_is_pruned(withheld, n):
    tasks, rng = make_tasks(), np.random.default_rng(0)
    m = SharedTallyForest(seed=2, values=80_000, grow=0.05)
    m.fit_task(*tasks[0])
    old, R, promised = tasks[0][0][tasks[0][1] == 1], withheld[0], m.audit(extra=n)[0]
    new = tasks[1][0][tasks[1][1] == 1]
    for bad in (np.repeat(R[:1], n, 0), old[rng.integers(len(old), size=n)]):
        k = copy.deepcopy(m)
        k.fit_task(np.vstack([new, bad]), np.repeat([1, 0], [len(new), n]))
        assert (k.evidence(0) > 1).mean() >= promised[0] and k.audit()[0][1] >= promised[1]


def test_tasks_without_a_new_attack_or_with_very_few():
    X, y = make_tasks()[0]
    m = SharedTallyForest()
    m.fit_task(X[y == 0], y[y == 0])
    assert not m.family
    a = np.where(y == 1)[0][:3]
    rows = np.concatenate([a, np.where(y == 0)[0]])
    m.fit_task(X[rows], y[rows])
    assert m.audit()[0][2] == 0 and np.isfinite(m.score(X)).all()
