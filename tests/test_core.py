"""Invariants the paper relies on. Synthetic data only; run with `pytest tests`."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import benchmark
import download_data
import learners
import nids_data
from benchmark import AFB_GRID, MAX_PARAMS, METHODS, ablations, build, configs, evaluate
from fb_nsla_real import binary_pr_auc
from learners import AFBNSLA, BoostedTrees, GroupCalibrated, SingleHead, SlicePath, fpr_offset, withhold_groups
from tally import IncrementalForest, TallyForest, trust

D = 20


def make_tasks(T=4, n=600, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(T):
        X = rng.normal(size=(n, D)).astype(np.float32)
        y = (rng.random(n) < 0.3).astype(np.int64)
        X[y == 1, 2 * t : 2 * t + 2] += 3.0
        out.append((X, y))
    return out


@pytest.fixture(scope="module")
def tasks():
    return make_tasks()


def test_slice_path_never_loses_a_detection(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3, limit=0.02)
    X = np.vstack([t[0] for t in tasks])
    prev = np.zeros(len(X), bool)
    for Xt, yt in tasks:
        m.fit_task(Xt, yt)
        now = m.score(X) > 0
        assert not np.any(prev & ~now)
        prev = now


def test_slice_path_false_positives_obey_union_bound(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3, limit=0.02)
    for t in tasks:
        m.fit_task(*t)
    ben = np.vstack([X[y == 0] for X, y in make_tasks(seed=9)])
    assert (m.score(ben) > 0).mean() <= (m.slice_logits(ben) > 0).mean(0).sum() + 1e-12


def test_old_slices_are_frozen_and_new_ones_blind_to_old_attack_directions(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3)
    X = tasks[0][0]
    m.fit_task(*tasks[0])
    m.fit_task(*tasks[1])
    z, U = m.slice_logits(X).copy(), m.U.copy()
    m.fit_task(*tasks[2])
    np.testing.assert_array_equal(m.slice_logits(X)[:, :2], z)
    assert np.abs(m.slices[-1]["A"] @ U).max() < 1e-4


def test_gpm_updates_stay_in_null_space_including_bias(tasks):
    m = SingleHead(D, 16, "gpm", thr=0.95, epochs=3)
    m.fit_task(*tasks[0])
    U = {k: v.copy() for k, v in m.U.items()}
    before = {k: v.copy() for k, v in m.p.items()}
    m.fit_task(*tasks[1])
    for w, b in (("W1", "b1"), ("W2", "b2")):
        step = np.vstack([m.p[w] - before[w], (m.p[b] - before[b])[None]])
        assert np.abs(step).max() > 1e-4
        assert np.abs(U[w].T @ step).max() < 1e-3


@pytest.mark.parametrize("method", METHODS)
def test_budgets(tasks, method):
    for d in (52, 39, 78, 36):
        for cfg in configs(method)[::7]:
            m = build(method, d, 0, cfg)
            m.epochs = 1
            for X, y in tasks:
                m.fit_task(np.pad(X, ((0, 0), (0, d - D))), y)
            assert m.param_count() <= MAX_PARAMS
            if method not in benchmark.FORESTS:  # trees stop growing once their leaves are pure
                assert m.param_count() > 0.9 * MAX_PARAMS
            if m.buf is not None:
                assert len(m.buf) <= 200


def test_slice_path_stores_no_flows(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=1)
    for t in tasks:
        m.fit_task(*t)
    assert m.buf is None
    assert m.U.shape[1] < D  # only a basis of attack directions is kept


def test_min_fusion_raises_no_alert_that_either_path_rejects(tasks):
    def pair(fusion):
        m = AFBNSLA(SlicePath(D, h=16, rank=4, epochs=3), SingleHead(D, 16, "ewc", lam=100.0, epochs=3), fusion)
        for t in tasks:
            m.fit_task(*t)
        return m

    X = np.vstack([X for X, _ in make_tasks(seed=9)])
    m = pair("min")
    a, b = (p.score(X) > 0 for p in m.paths)
    np.testing.assert_array_equal(m.score(X) > 0, a & b)
    avg = pair("mean").score(X) > 0
    assert not np.any(avg & ~(a | b)) and not np.any(a & b & ~avg)


def test_ablation_controls_respect_the_budget(tasks):
    rows = [dict(method="afb", cfg=c, select=0.0, seed=0) for c in AFB_GRID]
    for cfg in (AFB_GRID[0], AFB_GRID[-1]):
        for name, c in ablations(cfg, rows).items():
            m = build("afb", 52, 0, c)
            m.epochs = 1
            for X, y in tasks:
                m.fit_task(np.pad(X, ((0, 0), (0, 52 - D))), y)
            assert m.param_count() <= MAX_PARAMS, name
            assert len(m.paths) == (2 if c["core"] and c.get("drop") != "slices" else 1)


def test_core_is_added_only_if_its_gain_exceeds_one_standard_error():
    plain, cored = AFB_GRID[0], AFB_GRID[-1]
    noise = np.tile([-0.02, 0.02], 4)

    def pick(gain):
        rows = [dict(method="afb", cfg=c, seed=s, select=0.7 + k * (gain + noise[i]))
                for i, s in enumerate(benchmark.TUNING_SEEDS) for k, c in ((0, plain), (1, cored))]
        return benchmark.select_afb(rows)

    assert pick(0.005) == plain and pick(-0.05) == plain and pick(0.05) == cored


def test_fpr_limit_is_one_sided():
    y, z = np.zeros(1000, int), np.random.default_rng(0).normal(size=1000)
    assert ((z - fpr_offset(z, y, ("limit", 0.05))) > 0).mean() == pytest.approx(0.05, abs=0.002)
    assert fpr_offset(z - 10, y, ("limit", 0.05)) == 0.0
    assert fpr_offset(z - 10, y, ("set", 0.05)) < 0
    assert fpr_offset(z, y, None) == 0.0


def test_rank_pool_overflow_is_an_error(tasks):
    m = SlicePath(D, h=16, rank=4, n_slices=2, epochs=1)
    for t in tasks[:3]:
        m.fit_task(*t)
    with pytest.raises(ValueError):
        m.fit_task(*tasks[3])


def test_seed_changes_result(tasks):
    s = []
    for seed in (0, 0, 1):
        m = SlicePath(D, h=16, rank=4, epochs=1, seed=seed)
        m.fit_task(*tasks[0])
        m.fit_task(*tasks[1])
        s.append(m.score(tasks[0][0]))
    np.testing.assert_array_equal(s[0], s[1])
    assert not np.allclose(s[0], s[2])


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.2).astype(int)
    s = rng.normal(size=500) + y
    assert evaluate(s, y)["f1"] == pytest.approx(f1_score(y, s > 0, average="macro"))
    assert binary_pr_auc(y, s) == pytest.approx(average_precision_score(y, s))


def test_seven_task_models_respect_the_budget():
    for cfg in configs("afb"):
        m = build("afb", 57, 0, cfg, n_tasks=7)
        stable = m.paths[0]
        final = m.param_count() + stable.r_max // stable.rank * (stable.h + 1)  # heads of the six later slices
        assert 0.9 * MAX_PARAMS < final <= MAX_PARAMS


def test_split_keeps_near_duplicates_together():
    X = np.repeat(np.random.default_rng(0).integers(10, 99, size=(2000, 4)) * 1.0, 3, axis=0)
    X *= 1 + np.tile([0.0, 1e-4, -1e-4], 2000)[:, None]
    u = nids_data._side(nids_data._near_key(X), 0, 1).reshape(-1, 3)
    assert np.all(u == u[:, :1])
    assert abs((u[:, 0] < 0.2).mean() - 0.2) < 0.04
    assert not np.array_equal(u, nids_data._side(nids_data._near_key(X), 1, 1).reshape(-1, 3))


DATASETS = {"nsl": 52, "unsw": 39, "cic": 78, "ton": 36, "cic18": 78, "iot": 57, "iot33": 57, "iomt": 79, "iomt18": 79, "genis": 65}


@pytest.mark.parametrize("data", DATASETS)
def test_streams_have_no_leakage(data):
    try:
        tasks, d = nids_data.load_stream(data, seed=0, cic_cap=20_000)
        tuning, _ = nids_data.load_tuning_stream(data, seed=0, cap=20_000)
    except FileNotFoundError:
        pytest.skip(f"{data} not downloaded")
    assert d == DATASETS[data] and len(tasks) == len(tuning) == len(nids_data.TASK_NAMES[data])
    assert abs(tasks[0]["train"][0].mean()) < 0.05  # normalised on Task 0

    if data not in ("nsl", "unsw"):  # these two have official test files, used as they are
        rng = np.random.default_rng([0, 11])
        (X, _, _, tr), (Xte, _, te) = nids_data._split_tasks(data, 0, rng, 20_000)
        keys = nids_data._near_key(X)
        assert not np.isin(keys[np.concatenate(te)], keys[np.concatenate(tr)]).any()


@pytest.mark.parametrize("long", nids_data.LONG)
def test_long_stream_has_one_attack_type_per_task_in_an_order_that_depends_on_the_seed(long):
    data, T = nids_data.LONG[long], len(nids_data.TASK_NAMES[long])
    try:
        (_, f, g, tr), _ = nids_data._split_tasks(long, 0, np.random.default_rng(0), 120_000)
        _, f0, _ = nids_data._cached(data, nids_data.RAW[data])
    except FileNotFoundError:
        pytest.skip(f"{data} not downloaded")
    names = [np.unique(g[r][f[r] >= 0]) for r in tr]
    assert all(len(n) == 1 for n in names) and len(np.unique(np.concatenate(names))) == T
    for r in tr:  # benign flows come from the period of the type's category, and no row is used twice
        a, b = r[f[r] >= 0], r[f[r] < 0]
        assert len(b) and set(-1 - f0[b]) == {f0[a[0]]}
    assert len(np.unique(np.concatenate(tr))) == sum(map(len, tr))
    other = nids_data._split_tasks(long, 1, np.random.default_rng(1), 120_000)[0]
    assert [n[0] for n in names] != [np.unique(other[2][r][other[1][r] >= 0])[0] for r in other[3]]


def test_tuning_never_reads_the_official_test_files(monkeypatch):
    try:
        data = nids_data._cached("nsl", nids_data._raw_nsl)
    except FileNotFoundError:
        pytest.skip("nsl not downloaded")
    a = nids_data.load_tuning_stream("nsl", seed=3)[0]
    data[3], data[4] = data[3] * 0 + 7.0, data[4]
    monkeypatch.setattr(nids_data, "_cached", lambda *_: data)
    b = nids_data.load_tuning_stream("nsl", seed=3)[0]
    for x, y in zip(a, b):
        for k in x:
            np.testing.assert_array_equal(x[k][0], y[k][0])


# ---- calibration on withheld groups, and tree baselines ----


def test_withheld_groups_do_not_leak_into_training():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(200, D)).round(1).astype(np.float32)
    X = np.repeat(base, rng.integers(1, 30, 200), axis=0)
    y = np.zeros(len(X), int)
    y[:50] = 1
    Xt, yt, C = withhold_groups(rng, X, y)
    rows = lambda A: {tuple(r) for r in np.round(A, 2)}
    assert len(rows(C)) == len(C)  # one representative per group
    assert not rows(C) & rows(Xt[yt == 0])
    assert (yt == 1).sum() == 50  # attacks are never withheld


def test_group_calibrated_baseline_only_raises_its_threshold(tasks):
    m = GroupCalibrated(SingleHead(D, 16, "er", epochs=3), 0.05)
    for t in tasks:
        m.fit_task(*t)
        assert m.offset >= 0.0


@pytest.mark.parametrize("mode", ["replay", "joint", "spec"])
def test_boosted_trees(tasks, mode):
    m = BoostedTrees(mode, calib=("limit", 0.03), iters=20)
    for t in tasks[:2]:
        m.fit_task(*t)
    assert len(m.models) == (2 if mode == "spec" else 1)
    assert (m.buf is not None and len(m.buf) <= 200) == (mode == "replay")
    assert m.param_count() > 0
    X, y = tasks[1]
    assert evaluate(m.score(X), y)["acc"] > 0.9


def test_recall_at_fixed_false_positive_rate():
    s, y = np.arange(200.0), np.r_[np.zeros(100, int), np.ones(100, int)]
    assert benchmark.recall_at(s, y) == 1.0
    assert benchmark.recall_at(-s, y) == 0.0


def test_iot_families_match_the_published_attack_list():
    names = [a for f in nids_data.IOT_FAMILIES.values() for a in f]
    assert len(names) == len(set(names)) == 33 and len(nids_data.IOT_FAMILIES) == 7
    assert {*names, *nids_data.IOT_BENIGN} == set(download_data.IOT_SHA)


# ---- tally forests ----


def benign_mass(m):
    return [t.copy() for _, _, b in m.family for t in b]


def test_tallies_count_every_later_benign_flow_exactly_once_and_in_any_order(tasks):
    a, b = TallyForest(4, seed=1), TallyForest(4, seed=1)
    for m, order in ((a, (1, 2)), (b, (2, 1))):
        m.fit_task(*tasks[0])
        first = [(f, [t.copy() for t in tb]) for f, _, tb in m.family]
        for i in order:
            m.fit_task(*tasks[i])
        later = np.concatenate([tasks[i][0][tasks[i][1] == 0] for i in (1, 2)])
        for (f, before), (_, _, after) in zip(first, m.family):
            for p, q, r in zip(before, f.count(later), after):
                assert np.array_equal(p + q, r)
    assert all(np.array_equal(p, q) for p, q in zip(a.family[0][2], b.family[0][2]))


def test_a_new_attack_family_never_lowers_a_score_only_benign_flows_do(tasks):
    X = np.vstack([t[0] for t in tasks])
    m = TallyForest(4, later=False)
    m.fit_task(*tasks[0])
    for t in tasks[1:]:
        z = m.raw(X)
        m.fit_task(*t)
        assert (m.raw(X) >= z - 1e-9).all()
    z = m.raw(X)
    m._tally(tasks[0][0][tasks[0][1] == 0])
    assert (m.raw(X) <= z + 1e-9).all() and (m.raw(X) < z).any()


def test_a_score_falls_only_if_later_benign_flows_share_a_leaf(tasks):
    X = np.vstack([t[0] for t in tasks])
    m = TallyForest(4)
    m.fit_task(*tasks[0])
    z, f = m.raw(X), m.family[0][0]
    B = tasks[1][0][tasks[1][1] == 0][:40]
    m._tally(B)
    shared = np.any([np.isin(i, j) for i, j in zip(f.leaves(X), f.leaves(B))], axis=0)
    assert np.array_equal(m.raw(X)[~shared], z[~shared]) and (m.raw(X)[shared] < z[shared]).all()


def test_the_odds_of_the_families_add_up(tasks):
    m = TallyForest(4)
    for t in tasks:
        m.fit_task(*t)
    X = tasks[2][0]
    assert np.allclose(np.exp(m.raw(X)), np.exp(m.family_scores(X)).sum(1))
    # on one shared partition the sum is the odds of all attacks pooled
    f, B = m.family[0][0], np.vstack([X[y == 0] for X, y in tasks])
    a = [f.count(X[y == 1])[0] for X, y in tasks]
    pooled = f.count(np.vstack([X[y == 1] for X, y in tasks]))[0]
    assert np.allclose(sum(q / (f.count(B)[0] + 1) for q in a), pooled / (f.count(B)[0] + 1))


def test_alarm_budget_holds_on_average_after_every_task_and_counting_keeps_it():
    rng = np.random.default_rng(0)
    rate, raised = {0.05: [], 0.2: []}, 0
    for run in range(25):
        m = TallyForest(3, seed=run, shape=(2, 0.5), values=600)
        for t in range(3):
            y = (rng.random(400) < 0.3).astype(int)
            X = rng.normal(size=(400, 4)).astype(np.float32)
            X[y == 1, t] += 1.0  # strong overlap: without a budget there are many false alarms
            m.fit_task(X, y)
            Z = rng.normal(size=(2000, 4)).astype(np.float32)
            for e in rate:
                m.calib = ("set", e)
                rate[e].append((m.score(Z) > 0).mean())
            m.calib = None
            raised += (m.score(Z) > 0).mean() / 75
    for e, r in rate.items():
        assert np.mean(r) <= e + 2 * np.std(r) / np.sqrt(len(r)) and np.mean(r) > e / 4
    assert raised > 0.05


def test_a_budget_too_small_to_certify_silences_the_model_with_finite_scores(tasks):
    for cls in (TallyForest, IncrementalForest):
        m = cls(4, calib=("limit", 1e-4))
        m.fit_task(*tasks[0])
        assert np.isfinite(m.score(tasks[0][0])).all() and (m.score(tasks[0][0]) <= 0).all()


@pytest.mark.parametrize("T", [2, 4, 7, 12, 33])
def test_forests_respect_the_storage_limits(T):
    for method in ("shared", "tally", "irf"):
        for cfg in ({**c, "calib": None} for c in configs(method)[::10]):
            m = build(method, D, 0, cfg, n_tasks=T)
            for t in make_tasks(T=min(T, 9), n=3000, seed=3):
                X, y = t
                m.fit_task(X, np.where(np.random.default_rng(0).random(len(y)) < 0.2, 1 - y, y))  # noisy labels need many leaves
            assert m.param_count() <= MAX_PARAMS
            assert len(m.buf) <= 200


def test_trust_follows_the_drift_of_the_benign_traffic():
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(40)), rng.dirichlet(np.ones(40))
    now = [rng.multinomial(20000, p).astype(float)]
    assert trust(now, [rng.multinomial(200, p).astype(float)]) >= 1000
    assert trust(now, [rng.multinomial(200, q).astype(float)]) <= 100


def test_without_stored_flows_the_model_stores_none(tasks):
    m = TallyForest(4, memory=0)
    for t in tasks:
        m.fit_task(*t)
    assert len(m.buf) == 0
    # every forest stands for all benign flows seen so far, whether it could count them or not
    n = sum((y == 0).sum() for _, y in tasks)
    assert np.allclose([t.sum() for t in benign_mass(m)], n, rtol=0.02)


def test_benign_mass_of_every_forest_equals_the_traffic_seen(tasks):
    m = TallyForest(4)
    for i, t in enumerate(tasks):
        m.fit_task(*t)
        n = sum((y == 0).sum() for _, y in tasks[: i + 1])
        assert np.allclose([b.sum() for b in benign_mass(m)], n)
        assert m.seen == n and len(m.buf) == 200


@pytest.mark.parametrize("method", ["shared", "tally", "irf"])
def test_threshold_rule_does_not_change_the_fit(tasks, method):
    a, b = (build(method, D, 5, {"shape": (3, 0.5), "pos_cap": 5.0, "calib": c}) for c in (None, ("set", 0.03)))
    for t in tasks:
        a.fit_task(*t), b.fit_task(*t)
    assert np.array_equal(a.raw(tasks[0][0]), b.raw(tasks[0][0])) and a.param_count() == b.param_count()


def test_forest_ablations_change_one_part_each(tasks):
    cfg = {**configs("shared")[0], "calib": None}
    plain = build("shared", D, 0, cfg)
    for t in tasks:
        plain.fit_task(*t)
    for name, v in benchmark.forest_ablations(cfg).items():
        m = build("shared", D, 0, v)
        for t in tasks:
            m.fit_task(*t)
        assert m.param_count() <= MAX_PARAMS and not np.allclose(m.raw(tasks[0][0]), plain.raw(tasks[0][0])), name
        assert (name == "no_receipts") == (m.audit()[0][2] == 0) and (name == "no_memory") == (len(m.buf) == 0)
        assert sum(v.get(k) != cfg.get(k) for k in {*v, *cfg}) == 1, name


def test_batches_keep_every_job_once_and_one_stream_per_tree_batch():
    jobs = [(d, m, c, s, "tune") for d in ("nsl", "iot") for m in ("tally", "hgb", "er") for c in configs(m)[:12] for s in range(3)]
    for workers in (1, 4, 7, 20):
        batches = benchmark.make_batches(jobs, workers)
        flat = [benchmark.json.dumps(j) for b in batches for j in b]
        assert sorted(flat) == sorted(benchmark.json.dumps(j) for j in jobs)
        for b in batches:
            if b[0][1] != "er":
                assert len({(j[0], j[3], j[4]) for j in b}) == 1
        fits = [{(j[0], j[1], j[3], benchmark.without_calib(j[2])) for j in b if j[1] != "er"} for b in batches]
        assert sum(map(len, fits)) == len(set().union(*fits))  # no fit is split over two batches


# ---- receipts: what the detector knows about its own recall ----


def withheld_attacks(monkeypatch):
    """Collects the attack flows that the tally forest withholds, one list entry per family."""
    import tally

    kept, original = [], tally.withheld_groups

    def spy(rng, B, frac=0.2, cap=5000, least=1):
        out, reps = original(rng, B, frac, cap, least)
        if least == 0:
            kept.append((B[out], reps))
        return out, reps

    monkeypatch.setattr(tally, "withheld_groups", spy)
    return kept


def test_audit_equals_scoring_the_withheld_attacks_again_at_any_later_time(tasks, monkeypatch):
    kept, m = withheld_attacks(monkeypatch), TallyForest(4, seed=2)
    for X, y in tasks:
        m.fit_task(X, y)
        for j, (share, bound, n) in enumerate(m.audit()):
            R = kept[j][1]
            assert n == len(R) == min(100, int(0.1 * (tasks[j][1] == 1).sum()))
            assert share == pytest.approx((m.family_scores(R)[:, j] > 0).mean())
            assert bound < share <= (m.score(R) > 0).mean() + 1e-12


def test_withheld_attacks_are_neither_used_for_growing_nor_counted(tasks, monkeypatch):
    kept, m = withheld_attacks(monkeypatch), TallyForest(4, seed=2, pos_cap=1.0)
    X, y = tasks[0]
    m.fit_task(X, y)
    assert all(a.sum() == (y == 1).sum() - len(kept[0][0]) for a in m.family[0][1])
    assert TallyForest(4, seed=2, receipts=0).receipt == []


def test_audit_bound_covers_the_true_recall_as_often_as_promised():
    hits, runs = 0, 120
    for seed in range(runs):
        rng = np.random.default_rng([seed, 5])

        def draw(n, attack):
            return (rng.normal(size=(n, 4)) + (1.2 if attack else 0.0)).astype(np.float32)

        m = TallyForest(2, seed=seed, shape=(3, 0.5))
        for _ in range(2):
            m.fit_task(np.vstack([draw(400, True), draw(400, False)]), np.repeat([1, 0], 400))
        share, bound, n = m.audit()[0]
        hits += bound <= (m.family_scores(draw(4000, True))[:, 0] > 0).mean()
    assert hits / runs >= 0.90  # nominal 95 %; fewer than 90 % of 120 runs has a probability of about 1 %


@pytest.mark.parametrize("n", [5, 50])
def test_resistance_holds_against_worst_case_flows(tasks, monkeypatch, n):
    kept, rng = withheld_attacks(monkeypatch), np.random.default_rng(0)
    m = TallyForest(4, seed=2)
    m.fit_task(*tasks[0])
    old, R = tasks[0][0][tasks[0][1] == 1], kept[0][1]
    promised = m.audit(extra=n)[0][0]
    assert promised <= m.audit()[0][0]
    new = tasks[1][0][tasks[1][1] == 1]
    for bad in (np.repeat(R[:1], n, 0), R[rng.integers(len(R), size=n)], old[rng.integers(len(old), size=n)]):
        k = copy.deepcopy(m)
        k.fit_task(np.vstack([new, bad]), np.repeat([1, 0], [len(new), n]))  # every benign-labelled flow is an old attack
        assert k.audit()[0][0] >= promised
        assert (k.score(R) > 0).mean() >= promised


def test_tasks_with_one_benign_pattern_or_without_a_new_attack(tasks):
    X, y = tasks[0]
    a, b = X[y == 1], X[y == 0]
    m = TallyForest(4, seed=2)
    m.fit_task(b[:50], np.zeros(50, int))  # benign traffic before any attack is known
    m.fit_task(X, y)
    before = [t.sum() for t in m.family[0][2]]
    m.fit_task(np.vstack([tasks[1][0][tasks[1][1] == 1], np.repeat(b[:1], 30, 0)]), np.repeat([1, 0], [(tasks[1][1] == 1).sum(), 30]))
    m.fit_task(b[:70], np.zeros(70, int))  # no new attack: the traffic is only counted
    assert len(m.family) == 2 and m.seen == 50 + len(b) + 30 + 70
    assert [t.sum() for t in m.family[0][2]] == pytest.approx([v + 100 for v in before])
    assert np.isfinite(m.score(X)).all()
    with pytest.raises(ValueError):
        m.fit_task(a, np.ones(len(a), int))


def test_old_attacks_reappear_only_from_the_set_aside_flows_and_as_benign(tasks):
    given = [{"train": t, "test": t} for t in tasks]
    new, pools = benchmark.set_aside(given, seed=0)
    for a, b, P in zip(given, new, pools):
        (X, y), (Z, w) = a["train"], b["train"]
        assert len(P) == int(0.3 * (y == 1).sum()) and len(Z) == len(X) - len(P) and (w == 0).sum() == (y == 0).sum()
        assert not {r.tobytes() for r in P} & {r.tobytes() for r in Z}
    X, y = new[2]["train"]
    Z, w = benchmark.reappear(np.random.default_rng(0), X, y, pools[:2], 0.05)
    n = int(0.05 * (y == 0).sum() / 2)
    assert (w == 1).sum() == (y == 1).sum() and (w == 0).sum() == (y == 0).sum() + 2 * n
    extra = {r.tobytes() for r in Z[w == 0]} - {r.tobytes() for r in X[y == 0]}
    assert len(extra) == 2 * n and extra <= {r.tobytes() for P in pools[:2] for r in P}


def test_every_detector_judges_itself_only_with_what_it_has_stored(tasks):
    for method in ("er", "irf", "lwf", "tally", "shared"):
        m = build(method, D, 0, configs(method)[0])
        m.epochs = 2
        for t in tasks[:2]:
            m.fit_task(*t)
        b = benchmark.beliefs(m, [0.7, 0.8])
        if method in benchmark.OURS:
            assert b == [(p, lo) for p, lo, _ in m.audit()]
        elif method == "lwf":
            assert b == [(0.7, None), (0.8, None)]
        else:
            assert b == [((m.score(X[y == 1]) > 0).mean(), None) for X, y, _ in m.buf.slots]


def test_self_checking_control_never_trains_on_its_check_flows(tasks):
    m, seen = build("derpp", D, 0, {**configs("derpp")[0], "self_check": True}), []
    fit = m.m.fit_task
    m.m.fit_task = lambda X, y: (seen.append(X), fit(X, y))
    m.m.epochs = 1
    for X, y in tasks:
        m.fit_task(X, y)
    assert [len(k) for k in m.kept] == [min(25, int(0.1 * (y == 1).sum())) for _, y in tasks]
    for K, X in zip(m.kept, seen):
        assert not {r.tobytes() for r in K} & {r.tobytes() for r in X}
    assert len(m.m.buf) <= 100
    for K, (share, bound, n) in zip(m.kept, m.audit()):  # the same report as ours, from the flows themselves
        k = int((m.score(K) > 0).sum())
        assert n == len(K) and share == k / n and bound == learners.recall_bound(k, n)
    assert benchmark.beliefs(m, []) == [(p, lo) for p, lo, _ in m.audit()]


def test_recall_bound_is_the_exact_binomial_limit():
    from scipy.stats import binom

    assert learners.recall_bound(0, 20) == 0.0
    assert learners.recall_bound(20, 20) == pytest.approx(0.05 ** (1 / 20))
    p = learners.recall_bound(17, 20)
    assert binom.sf(16, 20, p) == pytest.approx(0.05)  # at the bound, 17 or more hits have a probability of 5 %


def test_hidden_attacks_are_planned_alike_for_all_methods():
    best = {m: configs(m)[-1] for m in METHODS}
    plan = benchmark.hidden_plan(best)
    for m in (*benchmark.REPLAY, "irf", "afb", "shared"):
        for h in ("0", "0.05", "0.2"):
            plain, filtered = plan[f"{m}:hidden{h}"], plan[f"{m}:hidden{h}:filter"]
            assert plain == {**best[m], "calib": None, "hidden": float(h)} and filtered == {**plain, "filter": True}
            assert (f"{m}:hidden{h}:self_check" in plan) == (m in benchmark.REPLAY)
    assert len(plan) == 45


def test_long_streams_use_no_threshold_rule_and_also_report_the_chosen_one():
    best = {m: configs(m)[0] for m in METHODS} | {"shared": {**configs("shared")[0], "calib": ("set", 0.01)}}
    plan = benchmark.long_plan(best)
    assert all(c["calib"] is None for m, c in plan.items() if ":" not in m)
    assert plan["shared"] == {**best["shared"], "calib": None} and plan["shared:rule"] == best["shared"]
    assert {m for m in plan if ":" in m} == {f"{m}:rule" for m in plan if ":" not in m and best[m].get("calib")}


def test_pattern_recall_counts_every_group_once():
    X = np.repeat(np.eye(3, dtype=np.float32), [10, 1, 1], axis=0)
    assert benchmark.pattern_recall(np.repeat([True, False, False], [10, 1, 1]), X) == pytest.approx(1 / 3)


def test_report_measures_each_belief_in_its_own_unit_and_compares_methods_per_flow():
    import report

    # task, family, belief, bound, recall per flow, recall per pattern; only the second entry is an older family
    known = [[0, 0, 1.0, 0.9, 0.95, 0.8], [1, 0, 0.7, 0.5, 0.9, 0.6], [1, 1, 1.0, 0.9, 1.0, 1.0]]
    plain = report.knowledge([dict(method="er", cfg={}, known=[[*k[:3], None, *k[4:]] for k in known])])
    ours = report.knowledge([dict(method="shared", cfg={}, known=known)])
    check = report.knowledge([dict(method="er", cfg={"self_check": 1}, known=known)])
    assert np.allclose([plain["true"], plain["over"], plain["off"]], [[90], [0], [20]]) and "bound" not in plain
    for v in (ours, check):
        assert np.allclose([v["true"], v["over"], v["off"], v["bound"], v["broken"]], [[60], [10], [10], [50], [0]])
    for v in (plain, ours, check):  # the units used to compare methods are the same for all
        assert np.allclose([v["flow"], v["over_pattern"]], [[90], [10]])
