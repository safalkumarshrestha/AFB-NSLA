"""
AFB-NSLA-Auto: Autonomous Fixed-Budget Streaming Continual NIDS
Key Components:
  1. Benign-Safe Chronological Lock: Slice j>=1 only locks flows via cosine similarity
     when slice j also agrees (p_j >= 0.50), preventing noisy pseudo-exemplars from
     shadowing novel attacks in later stream stages (e.g., CIC-IDS2017 Friday DDoS).
  2. High-Precision Attack Pseudo-Labeling: Uses robust IQR-scaled benign distance +
     model confidence so benign day-to-day drift does not pollute attack exemplars.
  3. Targeted Active Querying (when query_budget > 0): Queries the highest-novelty /
     uncertain flows first so minimal SOC feedback (5%) yields near-supervised accuracy.
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from fb_nsla_real import FBNSLA, load_nsl_kdd, load_unsw_nb15, sigmoid, binary_pr_auc
from test_fb_nsla_cicids2017 import load_cicids2017_4day


class FBNSLAAuto(FBNSLA):
    """Autonomous streaming wrapper over AFB-NSLA."""

    def __init__(
        self,
        in_dim,
        hid_dim=64,
        r_max=24,
        b_mem=200,
        tau_lock=0.88,
        p_lock=0.85,
        drift_thresh=0.14,
        query_budget=0.0,
        seed=42,
    ):
        super().__init__(
            in_dim=in_dim,
            hid_dim=hid_dim,
            r_max=r_max,
            b_mem=b_mem,
            tau_lock=tau_lock,
            p_lock=p_lock,
            seed=seed,
        )
        self.drift_thresh = drift_thresh
        self.query_budget = query_budget
        self.ben_radius_p50 = None
        self.ben_radius_p95 = None
        self.ben_radius_p99 = None
        self.ben_anchors = None
        self.detected_drifts = []
        self.labels_queried = 0
        self.total_stream_flows = 0

    def _task_prob(self, X, j):
        if j == 0:
            h0 = np.maximum(0.0, X @ self.W1 + self.b1)
            return sigmoid((h0 @ self.Wh + self.bh).ravel())
        return sigmoid(self.forward(X, active_task_id=j)[0])

    def _route_chronological_lock(self, X):
        """
        Benign-safe chronological routing:
        Lock flow x to earliest task j if p_j >= p_lock OR (cos >= tau_lock AND p_j >= 0.50).
        Unclaimed flows route to the centered attack-subspace with maximum projection energy.
        """
        T_cur = len(self.task_mem_norm)
        if T_cur <= 1:
            return np.zeros(len(X), dtype=np.int64)

        X_n = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        routed = np.full(len(X), -1, dtype=np.int64)
        for j in range(T_cur):
            rem = np.where(routed == -1)[0]
            if len(rem) == 0:
                break
            sim = X_n[rem] @ self.task_mem_norm[j].T
            max_sim = np.max(sim, axis=1)
            pj = self._task_prob(X[rem], j)
            claim = (pj >= self.p_lock) | ((max_sim >= self.tau_lock) & (pj >= 0.50))
            routed[rem[claim]] = j

        unclaimed = routed == -1
        if np.any(unclaimed):
            Xu_raw = X[unclaimed]
            Xu = Xu_raw - self.mu_ben
            xn2 = np.maximum(np.sum(Xu ** 2, axis=1), 1e-8)
            scores = np.column_stack([np.sum((Xu @ V) ** 2, axis=1) / xn2 for V in self.task_subspaces])
            top1 = np.argmax(scores, axis=1)
            if scores.shape[1] >= 2:
                top2 = np.argsort(scores, axis=1)[:, -2]
                p_top1 = np.zeros(len(Xu_raw))
                p_top2 = np.zeros(len(Xu_raw))
                for j in np.unique(top1):
                    m = top1 == j
                    p_top1[m] = self._task_prob(Xu_raw[m], int(j))
                for j in np.unique(top2):
                    m = top2 == j
                    p_top2[m] = self._task_prob(Xu_raw[m], int(j))
                # Prefer slice with higher attack confidence if top1 is uncertain, else top1
                choose_top2 = (p_top2 >= 0.70) & (p_top1 >= 0.35) & (p_top1 < 0.50)
                chosen = np.where(choose_top2, top2, top1)
            else:
                chosen = top1
            routed[unclaimed] = chosen
        return routed

    def bootstrap_task0(self, X0, y0, epochs=25, lr=0.008):
        """Only Task 0 requires initial pre-deployment labels."""
        self.fit_task(0, X0, y0, rank_alloc=6, epochs=epochs, lr=lr)
        ben_x = X0[y0 == 0]
        self.ben_std = np.maximum(np.std(ben_x, axis=0), 0.25)
        dists = np.sqrt(np.mean(((ben_x - self.mu_ben) / self.ben_std) ** 2, axis=1))
        self.ben_radius_p50 = float(np.percentile(dists, 50))
        self.ben_radius_p95 = float(np.percentile(dists, 95))
        self.ben_radius_p99 = float(np.percentile(dists, 99))
        # Unit-norm centered benign directions for coherent-cluster (DDoS) drift detection
        zb = (ben_x - self.mu_ben) / self.ben_std
        zbn = zb / np.maximum(np.linalg.norm(zb, axis=1, keepdims=True), 1e-8)
        self.ben_dir_proto = np.mean(zbn, axis=0)
        self.ben_dir_norm = float(np.linalg.norm(self.ben_dir_proto))
        rng = np.random.default_rng(42)
        sel = rng.choice(len(ben_x), min(64, len(ben_x)), replace=False)
        self.ben_anchors = ben_x[sel]

    def _window_drift_score(self, X_win):
        """
        Compute fraction of flows in X_win that are:
          (a) unclaimed by benign-safe chronological locks (or predicted benign with high out-of-envelope distance), AND
          (b) have significant residual energy orthogonal to U_old.
        """
        n = len(X_win)
        T_cur = len(self.task_mem_norm)
        xn = X_win / np.maximum(np.linalg.norm(X_win, axis=1, keepdims=True), 1e-8)
        claimed = np.zeros(n, dtype=bool)
        max_p = np.zeros(n)
        for j in range(T_cur):
            probs = self._task_prob(X_win, j)
            max_p = np.maximum(max_p, probs)
            cos_lock = np.max(xn @ self.task_mem_norm[j].T, axis=1) >= self.tau_lock
            claimed |= (probs >= self.p_lock) | (cos_lock & (probs >= 0.50))

        unclaimed = ~claimed
        dists = np.sqrt(np.mean(((X_win - self.mu_ben) / self.ben_std) ** 2, axis=1))
        zw = (X_win - self.mu_ben) / self.ben_std
        zwn = zw / np.maximum(np.linalg.norm(zw, axis=1, keepdims=True), 1e-8)
        win_dir = np.mean(zwn, axis=0)
        win_coh = float(np.linalg.norm(win_dir))
        coh_anom = (win_coh > 0.35) & ((zwn @ (win_dir / max(win_coh, 1e-8))) >= 0.65) & (max_p < 0.50)
        unrecognized_anom = ((dists > self.ben_radius_p95) & (max_p < 0.50)) | coh_anom
        if self.U_old.shape[1] > 0:
            X_proj = (X_win @ self.U_old) @ self.U_old.T
            res_ratio = np.linalg.norm(X_win - X_proj, axis=1) / np.maximum(np.linalg.norm(X_win, axis=1), 1e-8)
            novel_mask = (unclaimed & (res_ratio > 0.22)) | unrecognized_anom
        else:
            novel_mask = unclaimed | unrecognized_anom
        return float(np.mean(novel_mask)), novel_mask

    def _autonomous_pseudo_labels(self, X_win, y_oracle=None):
        """
        High-precision pseudo-labeling + targeted active query on uncertain/out-of-envelope flows.
        """
        dists = np.sqrt(np.mean(((X_win - self.mu_ben) / self.ben_std) ** 2, axis=1))
        T_cur = len(self.task_mem_norm)
        max_p = np.zeros(len(X_win))
        for j in range(T_cur):
            max_p = np.maximum(max_p, self._task_prob(X_win, j))

        # Coherent directional cluster score (catches stealthy/low-norm DDoS floods)
        zw = (X_win - self.mu_ben) / self.ben_std
        zwn = zw / np.maximum(np.linalg.norm(zw, axis=1, keepdims=True), 1e-8)
        win_dir = np.mean(zwn, axis=0)
        win_coh = float(np.linalg.norm(win_dir))
        dir_sim = zwn @ (win_dir / max(win_coh, 1e-8))
        # If window has strong directional shift away from benign (win_coh > 0.35), flag aligned flows
        coh_atk = (win_coh > 0.35) & (dir_sim >= 0.65) & (max_p < 0.35)

        conf_ben = (dists <= self.ben_radius_p95 * 0.85) & (max_p < 0.25) & (~coh_atk)
        conf_atk = (max_p >= 0.75) | (dists >= self.ben_radius_p99 * 1.15) | coh_atk

        keep = conf_ben | conf_atk
        y_pseudo = np.where(conf_atk, 1, 0).astype(np.int64)

        q_idx = np.array([], dtype=np.int64)
        if self.query_budget > 0.0 and y_oracle is not None:
            uncertain_idx = np.where(~keep)[0]
            pool = uncertain_idx if len(uncertain_idx) > 0 else np.arange(len(X_win))
            k_query = min(len(pool), max(1, int(self.query_budget * len(X_win))))
            if k_query > 0:
                unc_score = -np.abs(max_p[pool] - 0.5) + 0.25 * (dists[pool] / max(self.ben_radius_p95, 1e-8))
                order = np.argsort(unc_score)[::-1][:k_query]
                q_idx = pool[order]
                y_pseudo[q_idx] = y_oracle[q_idx]
                keep[q_idx] = True
                self.labels_queried += k_query

        X_out, y_out = X_win[keep], y_pseudo[keep]
        if len(q_idx) > 0:
            # Oversample oracle-verified boundary points 3x so they anchor the slice boundary
            X_out = np.vstack([X_out, X_win[q_idx], X_win[q_idx]])
            y_out = np.concatenate([y_out, y_oracle[q_idx], y_oracle[q_idx]])
        return X_out, y_out

    def process_stream_window(self, win_id, X_win, y_oracle=None, epochs=25, lr=0.008):
        """Autonomously monitor a streaming batch; allocate a new slice only when drift is detected."""
        self.total_stream_flows += len(X_win)
        drift_score, _ = self._window_drift_score(X_win)
        if drift_score < self.drift_thresh:
            return False, drift_score

        X_tr, y_tr = self._autonomous_pseudo_labels(X_win, y_oracle=y_oracle)
        n_pos = int(np.sum(y_tr == 1))
        n_neg = int(np.sum(y_tr == 0))
        if n_neg < max(64, int(0.35 * n_pos)) and self.ben_anchors is not None:
            needed = max(64, int(0.35 * n_pos)) - n_neg
            rep = max(1, min(20, int(np.ceil(needed / len(self.ben_anchors)))))
            X_ben = np.vstack([self.ben_anchors] * rep)[:needed]
            X_tr = np.vstack([X_tr, X_ben])
            y_tr = np.concatenate([y_tr, np.zeros(len(X_ben), dtype=np.int64)])
        if len(X_tr) < 50 or np.sum(y_tr == 1) < 5 or np.sum(y_tr == 0) < 5:
            return False, drift_score
        # Stratified cap at 8,000 samples per drift event for fast, bounded-compute adaptation
        if len(X_tr) > 8000:
            rng_s = np.random.default_rng(100 + win_id)
            idx0 = np.where(y_tr == 0)[0]
            idx1 = np.where(y_tr == 1)[0]
            k0 = min(len(idx0), 4000)
            k1 = min(len(idx1), 8000 - k0)
            sel = np.concatenate([rng_s.choice(idx0, k0, replace=False), rng_s.choice(idx1, k1, replace=False)])
            X_tr, y_tr = X_tr[sel], y_tr[sel]

        new_t = len(self.task_mem_norm)
        free_r = max(0, self.r_max - self.used_rank)
        rank_alloc = 6 if free_r >= 12 else 4
        if self.param_count() + (self.hid_dim + 1) > 8000 and len(self.task_slices) > 1:
            # Recycle lowest-Frobenius-norm slice in-place so total params strictly stay <= 8,000
            norms = [np.linalg.norm(self.B_pool[:, s:e]) for (s, e) in self.task_slices[1:]]
            rec_idx = int(np.argmin(norms)) + 1
            s_r, e_r = self.task_slices[rec_idx]
            old_used = self.used_rank
            self.used_rank = self.r_max
            tmp_len = len(self.task_slices)
            self.fit_task(tmp_len, X_tr, y_tr, rank_alloc=e_r - s_r, epochs=epochs, lr=lr)
            self.used_rank = old_used
            self.head_W[rec_idx - 1] = self.head_W.pop()
            self.head_b[rec_idx - 1] = self.head_b.pop()
            self.task_slices.pop()
            self.task_mem_norm[rec_idx] = self.task_mem_norm.pop()
            self.task_subspaces[rec_idx] = self.task_subspaces.pop()
            self.detected_drifts.append((win_id, rec_idx, round(drift_score, 4), len(X_tr), int(np.sum(y_tr == 1))))
            return True, drift_score
        self.fit_task(new_t, X_tr, y_tr, rank_alloc=rank_alloc, epochs=epochs, lr=lr)
        self.detected_drifts.append((win_id, new_t, round(drift_score, 4), len(X_tr), int(np.sum(y_tr == 1))))
        return True, drift_score


def run_autonomous_benchmark(dname, loader_fn):
    tasks, ind = loader_fn(42)
    T = len(tasks)
    print(f"\n=== Autonomous Streaming Benchmark: {dname} (T={T} unseen stream stages) ===", flush=True)

    for label, q_budget in [("100% Autonomous (0% Labels)", 0.0), ("Minimal SOC (5% Active Query)", 0.05)]:
        # Enforce <= 8,000 parameter cap even with 7+ slices on 78-D CIC-IDS2017 (7,393 + 65*(Slices-1) <= 8,000)
        r_max_cap = 16 if ind >= 78 else 24
        model = FBNSLAAuto(
            ind, hid_dim=64, r_max=r_max_cap, b_mem=200,
            tau_lock=0.88, p_lock=0.85, drift_thresh=0.14,
            query_budget=q_budget, seed=42,
        )
        X0, y0, _, _ = tasks[0]
        model.bootstrap_task0(X0, y0, epochs=25, lr=0.008)

        t_tr0 = time.perf_counter()
        win_id = 0
        for t in range(1, T):
            Xt, yt, _, _ = tasks[t]
            mid = len(Xt) // 2
            for part_x, part_y in [(Xt[:mid], yt[:mid]), (Xt[mid:], yt[mid:])]:
                win_id += 1
                model.process_stream_window(win_id, part_x, y_oracle=part_y)
        train_s = time.perf_counter() - t_tr0

        accs, prs = [], []
        t_inf0 = time.perf_counter()
        n_te_tot = 0
        for j in range(T):
            _, _, X_te, y_te = tasks[j]
            n_te_tot += len(X_te)
            p = model.predict_proba(X_te)
            accs.append(100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te))
            prs.append(binary_pr_auc(y_te, p))
        us_per_flow = 1e6 * (time.perf_counter() - t_inf0) / max(1, n_te_tot)

        q_pct = 100.0 * model.labels_queried / max(1, model.total_stream_flows)
        print(
            f"  {label:30s} | P={model.param_count():4d} | Slices={len(model.task_mem_norm)} | Train={train_s:4.1f}s | Inf={us_per_flow:4.2f}us | "
            f"Labels={q_pct:4.2f}% | Acc={np.mean(accs):5.2f}% | PR-AUC={np.mean(prs):.4f} | "
            f"PerTask={[round(float(a), 1) for a in accs]}",
            flush=True,
        )

    print(f"\n=== Mixed-Boundary Sliding-Window Stream (4,000-flow windows): {dname} ===", flush=True)
    X_stream = np.vstack([tasks[t][0] for t in range(1, T)])
    y_stream = np.concatenate([tasks[t][1] for t in range(1, T)])
    for label, q_budget in [("Mixed-Boundary (0% Labels)", 0.0), ("Mixed-Boundary (5% Active)", 0.05)]:
        r_max_cap = 16 if ind >= 78 else 24
        model = FBNSLAAuto(
            ind, hid_dim=64, r_max=r_max_cap, b_mem=200,
            tau_lock=0.88, p_lock=0.85, drift_thresh=0.14,
            query_budget=q_budget, seed=42,
        )
        X0, y0, _, _ = tasks[0]
        model.bootstrap_task0(X0, y0, epochs=25, lr=0.008)
        t_tr0 = time.perf_counter()
        win_sz = 4000
        for wi, start in enumerate(range(0, len(X_stream), win_sz), 1):
            Xw = X_stream[start : start + win_sz]
            yw = y_stream[start : start + win_sz]
            if len(Xw) >= 200:
                model.process_stream_window(wi, Xw, y_oracle=yw)
        train_s = time.perf_counter() - t_tr0
        accs, prs = [], []
        t_inf0 = time.perf_counter()
        n_te_tot = 0
        for j in range(T):
            _, _, X_te, y_te = tasks[j]
            n_te_tot += len(X_te)
            p = model.predict_proba(X_te)
            accs.append(100.0 * np.mean((p >= 0.5).astype(np.int64) == y_te))
            prs.append(binary_pr_auc(y_te, p))
        us_per_flow = 1e6 * (time.perf_counter() - t_inf0) / max(1, n_te_tot)
        q_pct = 100.0 * model.labels_queried / max(1, model.total_stream_flows)
        print(
            f"  {label:30s} | P={model.param_count():4d} | Slices={len(model.task_mem_norm)} | Train={train_s:4.1f}s | Inf={us_per_flow:4.2f}us | "
            f"Labels={q_pct:4.2f}% | Acc={np.mean(accs):5.2f}% | PR-AUC={np.mean(prs):.4f} | "
            f"PerTask={[round(float(a), 1) for a in accs]}",
            flush=True,
        )


if __name__ == "__main__":
    run_autonomous_benchmark("NSL-KDD", load_nsl_kdd)
    run_autonomous_benchmark("UNSW-NB15", load_unsw_nb15)
    run_autonomous_benchmark("CIC-IDS2017", load_cicids2017_4day)