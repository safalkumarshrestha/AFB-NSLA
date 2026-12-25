"""
Original-protocol GPM+Replay ("SOUL-Base") benchmark and 5-seed paired t-tests
1. Evaluates SOUL-Base (GPM orthogonal projection + B=200 replay) on NSL-KDD, UNSW-NB15, and CIC-IDS2017.
2. Runs 5-seed paired comparison (AFB-NSLA vs. DER++) on NSL-KDD and UNSW-NB15 with paired t-test p-values.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from fb_nsla_real import FBNSLA, load_nsl_kdd, load_unsw_nb15, sigmoid, binary_pr_auc, compute_cf
from test_fb_nsla_cicids2017 import load_cicids2017_4day
from run_paper_experiments import CLBaselineMLP, compute_soc_metrics


class SOULBaseMLP(CLBaselineMLP):
    """SOUL core continual learner: GPM orthogonal projection + B=200 episodic replay."""

    def __init__(self, in_dim, hid_dim=64, b_mem=200, seed=42):
        super().__init__(in_dim, hid_dim=hid_dim, mode="gpm", b_mem=b_mem, seed=seed)

    def fit_task(self, task_id, X, y, epochs=25, lr=0.008, batch_size=256):
        rng = np.random.default_rng(100 + task_id)
        if len(self.mem_x) > 0:
            Xm = np.vstack(self.mem_x)
            ym = np.concatenate(self.mem_y)
        else:
            Xm = ym = None

        n = len(X)
        pos_w = min(5.0, max(1.0, float(np.sum(y == 0) / max(1, np.sum(y == 1)))))
        m = {k: 0.0 for k in ["W1", "b1", "Wh", "bh"]}
        v = {k: 0.0 for k in ["W1", "b1", "Wh", "bh"]}
        step = 0
        for _ in range(epochs):
            idx = rng.permutation(n)
            for start in range(0, n, batch_size):
                step += 1
                b = idx[start : start + batch_size]
                Xb, yb = X[b], y[b]
                logits, pre, h = self._logits(Xb)
                probs = sigmoid(logits)
                w = np.where(yb == 1, pos_w, 1.0)
                dl = (w * (probs - yb) / len(Xb))[:, None]
                grads = {"Wh": h.T @ dl, "bh": np.sum(dl, axis=0)}
                dp = (dl @ self.Wh.T) * (pre > 0)
                grads["W1"] = Xb.T @ dp
                grads["b1"] = np.sum(dp, axis=0)

                if Xm is not None:
                    mb = rng.choice(len(Xm), min(64, len(Xm)), replace=False)
                    Xmb, ymb = Xm[mb], ym[mb]
                    lm, prem, hm = self._logits(Xmb)
                    pm = sigmoid(lm)
                    dlm = ((pm - ymb) / len(Xmb))[:, None]
                    grads["Wh"] += hm.T @ dlm
                    grads["bh"] += np.sum(dlm, axis=0)
                    dpm = (dlm @ self.Wh.T) * (prem > 0)
                    grads["W1"] += Xmb.T @ dpm
                    grads["b1"] += np.sum(dpm, axis=0)

                if self.U1.shape[1] > 0:
                    grads["W1"] = self.P1 @ grads["W1"]
                if self.Uh.shape[1] > 0:
                    grads["Wh"] = self.Ph @ grads["Wh"]

                for k, param in [("W1", self.W1), ("b1", self.b1), ("Wh", self.Wh), ("bh", self.bh)]:
                    g = np.clip(grads[k], -5.0, 5.0)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g ** 2)
                    param -= lr * (m[k] / (1.0 - 0.9 ** step)) / (np.sqrt(v[k] / (1.0 - 0.999 ** step)) + 1e-8)

        # Update 2-layer GPM subspace + class-stratified bounded B=200 replay buffer
        sub = rng.choice(len(X), min(256, len(X)), replace=False)
        self.U1, self.P1 = self._grow_subspace(self.U1, X[sub].T, min_free=min(10, self.in_dim // 4))
        _, _, h_sub = self._logits(X[sub])
        self.Uh, self.Ph = self._grow_subspace(self.Uh, h_sub.T, min_free=min(10, self.hid_dim // 4))
        self._update_replay_buffer(rng, X, y, store_logits=False)


def paired_t_pvalue(diffs):
    """Exact two-sided paired t-test p-value (uses scipy if available, else math.gamma)."""
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1))
    t_stat = mean_d / max(std_d / np.sqrt(n), 1e-12)
    try:
        from scipy import stats
        p_val = float(stats.ttest_1samp(diffs, 0.0).pvalue)
    except Exception:
        # Numerical integration of Student-t PDF for df = n - 1
        import math
        df = n - 1
        c = math.gamma((df + 1) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))
        xs = np.linspace(0.0, abs(t_stat), 4000)
        ys = c * (1.0 + (xs ** 2) / df) ** (-(df + 1) / 2.0)
        cdf_half = float(np.trapz(ys, xs))
        p_val = max(0.0, min(1.0, 2.0 * (0.5 - cdf_half)))
    return mean_d, std_d, t_stat, p_val


def run_soul_benchmarks():
    print("=== 1. SOUL-Base (GPM + B=200 Replay) Benchmark ===", flush=True)
    for dname, loader_fn in [("NSL-KDD", load_nsl_kdd), ("UNSW-NB15", load_unsw_nb15), ("CIC-IDS2017", load_cicids2017_4day)]:
        tasks, ind = loader_fn(42)
        T = len(tasks)
        hid = 80 if ind == 78 else 64
        m = SOULBaseMLP(ind, hid_dim=hid, b_mem=200, seed=42)
        R = np.zeros((T, T))
        for t in range(T):
            X_tr, y_tr, _, _ = tasks[t]
            m.fit_task(t, X_tr, y_tr, epochs=25, lr=0.008)
            for j in range(t + 1):
                _, _, X_te, y_te = tasks[j]
                p = m.predict_proba(X_te)
                R[t, j] = 100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te)
        m_cf, x_cf = compute_cf(R)
        f1s, tprs, fprs, prs = [], [], [], []
        for j in range(T):
            _, _, X_te, y_te = tasks[j]
            p = m.predict_proba(X_te)
            _, mf1, tpr, fpr = compute_soc_metrics(y_te, p)
            f1s.append(mf1); tprs.append(tpr); fprs.append(fpr); prs.append(binary_pr_auc(y_te, p))
        print(
            f"SOUL-Base | {dname:11s} | P={m.param_count():4d} | Acc={np.mean(R[-1]):6.2f}% | "
            f"PR={np.mean(prs):.4f} | F1={np.mean(f1s):6.2f}% | TPR={np.mean(tprs):6.2f}% | "
            f"FPR={np.mean(fprs):5.2f}% | CF={m_cf:5.2f}/{x_cf:5.2f} pp",
            flush=True,
        )


def run_paired_significance():
    print("\n=== 2. 5-Seed Paired Significance (AFB-NSLA vs. DER++ B=200) ===", flush=True)
    seeds = [42, 7, 123, 256, 999]
    for dname, loader_fn in [("NSL-KDD", load_nsl_kdd), ("UNSW-NB15", load_unsw_nb15)]:
        acc_nsla, acc_der, cf_nsla, cf_der = [], [], [], []
        for sd in seeds:
            tasks, ind = loader_fn(sd)
            T = len(tasks)
            m_n = FBNSLA(ind, hid_dim=64, r_max=24, b_mem=200, tau_lock=0.88, p_lock=0.85, seed=sd)
            m_d = CLBaselineMLP(ind, hid_dim=64, mode="derpp", b_mem=200, seed=sd)
            for label, mod, is_n, acc_l, cf_l in [
                ("NSLA", m_n, True, acc_nsla, cf_nsla),
                ("DER++", m_d, False, acc_der, cf_der),
            ]:
                R = np.zeros((T, T))
                for t in range(T):
                    X_tr, y_tr, _, _ = tasks[t]
                    if is_n: mod.fit_task(t, X_tr, y_tr, rank_alloc=8, epochs=25, lr=0.008)
                    else: mod.fit_task(t, X_tr, y_tr, epochs=25, lr=0.008)
                    for j in range(t + 1):
                        _, _, X_te, y_te = tasks[j]
                        p = mod.predict_proba(X_te)
                        R[t, j] = 100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te)
                mcf, _ = compute_cf(R)
                acc_l.append(float(np.mean(R[-1])))
                cf_l.append(mcf)

        d_acc = np.array(acc_nsla) - np.array(acc_der)
        d_cf = np.array(cf_der) - np.array(cf_nsla)  # positive = CF reduction
        ma, sa, ta, pa = paired_t_pvalue(d_acc)
        mc, sc, tc, pc = paired_t_pvalue(d_cf)
        print(
            f"{dname:10s} | Acc: NSLA={np.mean(acc_nsla):.2f} vs DER++={np.mean(acc_der):.2f}% "
            f"(diff={ma:+.2f}+/-{sa:.2f} pp, t={ta:.2f}, p={pa:.5f}) | "
            f"CF Reduction: DER++={np.mean(cf_der):.2f} vs NSLA={np.mean(cf_nsla):.2f} pp "
            f"(diff={mc:.2f}+/-{sc:.2f} pp, t={tc:.2f}, p={pc:.5f})",
            flush=True,
        )


if __name__ == "__main__":
    run_soul_benchmarks()
    run_paired_significance()