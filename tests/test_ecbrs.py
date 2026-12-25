"""The memory policy of ECBRS behaves as described in the paper (Algorithm 1 and Section 3.1), and uses our common budget."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import benchmark
import compare_ecbrs as E


def offer(mem, rng, *counts):
    """One task: so many flows of each class (0 is benign), in random order."""
    c = rng.permutation(np.repeat(list(dict(counts)), list(dict(counts).values())))
    X = np.column_stack([c, rng.normal(size=len(c))]).astype(np.float32)  # the first feature names the class
    mem.add(rng, X, c)
    assert len(mem) == min(mem.cap, sum(mem.seen.values())) == sum(mem.held.values())
    assert all((mem.c == k).sum() == n for k, n in mem.held.items()) and (mem.X[:, 0] == mem.c).all()


@pytest.mark.parametrize("share", [0.1, 0.3, 0.5])
def test_the_most_frequent_class_gives_way_first_and_keeps_its_minimum(share):
    rng, mem = np.random.default_rng(0), E.BalancedReservoir(200, share)
    offer(mem, rng, (0, 5000), (1, 1000))
    assert mem.held == {0: int(200 * share), 1: 200 - int(200 * share)}
    offer(mem, rng, (0, 5000), (2, 1000))
    left = 200 - int(200 * share)
    assert mem.held[0] == int(200 * share) and abs(mem.held[1] - left / 2) <= 1 and abs(mem.held[2] - left / 2) <= 1


def test_a_rare_family_enters_without_costing_other_families_while_benign_traffic_can_give_way():
    rng, mem = np.random.default_rng(1), E.BalancedReservoir(200, 0.1)
    offer(mem, rng, (0, 150), (1, 50))  # exactly full, benign traffic far above its minimum
    before = dict(mem.held)
    offer(mem, rng, (2, 10))
    assert mem.held == {0: before[0] - 10, 1: before[1], 2: 10}


def test_a_full_class_is_renewed_by_reservoir_sampling():
    rng, mem = np.random.default_rng(2), E.BalancedReservoir(200, 0.5)
    mem.add(rng, np.zeros((200, 2), np.float32), np.repeat([0, 1], 100))
    mem.full = {0, 1}
    X = np.ones((900, 2), np.float32)
    mem.add(rng, X, np.zeros(900, int))
    assert mem.held == {0: 100, 1: 100}
    assert abs((mem.X[mem.c == 0, 0] == 1).mean() - 0.9) < 0.1  # 900 of the 1,000 flows of this class came later


def test_classes_are_replayed_equally_often():
    mem = E.BalancedReservoir(200, 0.1)
    offer(mem, np.random.default_rng(3), (0, 120), (1, 70), (2, 10))
    w = mem.weights()
    assert np.isclose(w.sum(), 1) and np.allclose([w[mem.c == k].sum() for k in range(3)], 1 / 3)


def test_it_has_the_common_budget_and_grid_and_leaves_other_methods_alone():
    rng = np.random.default_rng(4)
    assert len(E.GRID) == 40 == len({benchmark.key("ecbrs", c) for c in E.GRID})
    for d in (36, 79):
        m = benchmark.build("ecbrs", d, 0, E.GRID[0])
        m.epochs = 2
        for t in range(3):
            y = (rng.random(1500) < 0.3).astype(int)
            X = rng.normal(size=(1500, d)).astype(np.float32)
            X[y == 1, t] += 4
            m.fit_task(X, y)
        assert m.param_count() <= benchmark.MAX_PARAMS and len(m.buf) == 200 and len(m.buf.slots) == 3
        assert all(0 <= b <= 1 for b, _ in benchmark.beliefs(m, [1, 1, 1]))
        er = benchmark.configs("er")[0]
        assert type(benchmark.build("er", d, 0, er)) is type(E._build("er", d, 0, er)) and m.param_count() == E._build("er", d, 0, er).param_count()
