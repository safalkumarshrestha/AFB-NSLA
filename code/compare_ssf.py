"""Runs SSF (Zhang et al., INFOCOM 2025) on the task streams of this benchmark.

SSF has no licence file, so its code is not included here. Clone it yourself and pass the folder:

    git clone https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting ssf   # commit 3f0678d
    python code/compare_ssf.py tune  --ssf ssf --data nsl unsw    # training files only
    python code/compare_ssf.py final --ssf ssf --data nsl unsw    # writes results/ssf_<data>.json

Needs torch and matplotlib. The model, contrastive loss, drift test, mask optimisation and sample
selection are the authors' functions. This file only feeds them our streams: Task 0 is the labelled
initial set, and every later task arrives in intervals. SSF works under a different budget: it keeps
as many flows as Task 0 has, but only ``labels`` of the later flows are labelled for it.
The authors train for 200 epochs, and 20 or 180 per interval, with SGD at a rate of 0.001. We use 40 and
8 epochs at 1 to 30 times that rate, and their UNSW-NB15 variant (with a classifier) on every dataset.
The rate, one of their two published settings and the scaling of the features (ours or theirs) are
chosen on tuning streams. Unlike in their script, SSF never adapts to test flows.
"""

import argparse
import contextlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import DATASETS, RESULTS, SEEDS, evaluate, recall_at, stream

# (mask rate old, mask rate new, weight of new samples): the authors' settings for NSL-KDD and UNSW-NB15
PUBLISHED = [(100.0, 8.0, 3.0), (24.0, 50.0, 60.0)]
GRID = [dict(masks=m, lr=lr, scale=s) for s in ("standard", "minmax") for m in PUBLISHED for lr in (0.001, 0.003, 0.01, 0.03)]
LABELS = (0.01, 0.10)  # the published share of labelled flows, and ten times as many
TUNE_SEEDS = range(1000, 1003)


def run(job):
    ssf_dir, data, cfg, labels, seed, kind, epochs = job
    sys.path.append(os.path.abspath(ssf_dir))
    import torch
    import utils as ssf  # the authors' module

    torch.set_num_threads(1)
    if not hasattr(ssf, "cat"):
        # The authors' selection crashes if exactly one flow is left for a pseudo-label, because its label has no
        # dimension. torch.cat refuses such values, so turning them into vectors changes no call that worked before.
        ssf.cat = torch.cat
        torch.cat = lambda ts, *a, **k: ssf.cat([t.reshape(1) if t.dim() == 0 else t for t in ts], *a, **k)
    tasks, d = stream(data, seed, kind)
    if cfg.get("scale") == "minmax":  # the authors' scaling to [0, 1], fitted like theirs on all training flows
        lo = np.min([t["train"][0].min(0) for t in tasks], axis=0)
        width = np.max([t["train"][0].max(0) for t in tasks], axis=0) - lo
        width[width == 0] = 1
        tasks = [{k: (((t[k][0] - lo) / width).astype(np.float32), t[k][1]) for k in ("train", "val", "shift", "test") if k in t}
                 for t in tasks]
    old_lr, new_lr, weight = cfg["masks"]
    dev, bce = torch.device("cpu"), torch.nn.BCELoss(reduction="none")
    with contextlib.redirect_stdout(io.StringIO()):  # the authors' functions print a lot
        ssf.setup_seed(seed)
        nce, net, teacher = ssf.InfoNCELoss(dev, 0.02), ssf.AE_classifier(d), ssf.AE_classifier(d)
        opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"])

        def fit(X, y, new, n_epochs, distil):
            net.train()
            for _ in range(n_epochs):
                for b in torch.randperm(len(X)).split(128):
                    yb, w = y[b], 1 + new[b] * (weight - 1)
                    _, rec, p = net(X[b])
                    loss = (bce(p.squeeze(1), yb.float()) * w).mean()
                    if 0 < int((yb == 0).sum()) < len(b):  # the contrastive term needs both classes
                        loss = loss + (nce(rec, yb) * w[yb == 0]).mean()
                    if distil:
                        with torch.no_grad():
                            target = teacher(X[b])[2]
                        loss = loss + 0.5 * torch.nn.functional.mse_loss(p, target)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            teacher.load_state_dict(net.state_dict())

        X, y = (torch.from_numpy(a) for a in tasks[0]["train"])
        memory = len(X)
        fit(X, y, torch.zeros(len(X)), epochs[0], False)
        for t in tasks[1:]:
            Xt, yt = (torch.from_numpy(a) for a in t["train"])
            for b in torch.arange(len(Xt)).split(20_000):
                if len(b) < 200:
                    continue
                Xn, yn, n_lab = Xt[b], yt[b], max(10, int(labels * len(b)))
                net.eval()
                with torch.no_grad():
                    p_old, p_new = net(X)[2].squeeze(1), net(Xn)[2].squeeze(1)
                drift = ssf.detect_drift(p_new, p_old, len(b), 0.05)
                M_c = ssf.optimize_old_mask(p_old.numpy(), p_new.numpy(), dev, initialization="0.5-1", lr=old_lr)
                M_t = ssf.optimize_new_mask(p_old.numpy(), p_new.numpy(), M_c, dev, initialization="0-0.5", lr=new_lr)
                if drift:
                    X, y, _, new = ssf.select_and_update_representative_samples_when_drift(
                        X, y, Xn, yn, M_c, M_t, n_lab, dev, memory, net)
                else:
                    X, y, _, new = ssf.select_and_update_representative_samples(X, y, Xn, yn, M_c, M_t, n_lab, dev)
                y = y.long()
                fit(X, y, new, epochs[1], not drift)
        net.eval()

    def score(Z):
        with torch.no_grad():
            p = net(torch.from_numpy(Z))[2].squeeze(1).double().clamp(1e-12, 1 - 1e-12)
        return torch.log(p / (1 - p)).numpy()

    # SSF labels most of the flows it stores itself: how many of the attacks from later tasks does it call benign?
    task_of = {x.tobytes(): j for j, t in enumerate(tasks) for x in t["train"][0][t["train"][1] == 1]}
    later = np.array([task_of.get(x.tobytes(), 0) for x in X.numpy()]) > 0
    wrong = float((y.numpy()[later] == 0).mean()) if later.any() else None
    split = "val" if kind == "tune" else "test"
    per = [evaluate(score(t[split][0]), t[split][1]) for t in tasks]
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    if kind == "tune":
        sh = [(evaluate(score(t["shift"][0]), t["shift"][1]), t["shift"][1].sum()) for t in tasks if len(t["shift"][1])]
        shift = 0.5 * (np.mean([m["tpr"] for m, n in sh if n >= 5]) + 1 - np.mean([m["fpr"] for m, _ in sh]))
        out["select"] = float(0.5 * (out["f1"] + shift))
    else:
        out["r1"] = float(np.mean([recall_at(score(t[split][0]), t[split][1]) for t in tasks]))
    return dict(data=data, cfg=cfg, labels=labels, seed=seed, memory=memory, epochs=list(epochs), wrong=wrong,
                params=sum(p.numel() for p in net.parameters()), per_acc=[float(p["acc"]) for p in per], **out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "final"])
    ap.add_argument("--ssf", required=True, help="folder of the cloned SSF repository")
    ap.add_argument("--data", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, nargs=2, default=(40, 8), help="initial training, and per interval")
    a = ap.parse_args()
    for data in a.data:
        path = RESULTS / f"ssf_tuned_{data}.json"
        if a.stage == "tune":
            jobs = [(a.ssf, data, c, l, s, "tune", a.epochs) for s in TUNE_SEEDS for l in LABELS for c in GRID]
        else:
            best = json.loads(path.read_text())
            jobs = [(a.ssf, data, best[str(l)], l, s, "test", a.epochs) for s in SEEDS for l in LABELS]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(run, jobs))
        if a.stage == "tune":
            def mean(c, l):
                return np.mean([r["select"] for r in rows if r["cfg"] == c and r["labels"] == l])

            path.write_text(json.dumps({str(l): max(GRID, key=lambda c: mean(c, l)) for l in LABELS}, indent=1))
        else:
            (RESULTS / f"ssf_{data}.json").write_text(json.dumps(rows))
        for l in LABELS:
            for c in GRID:
                sel = [r for r in rows if json.dumps(r["cfg"]) == json.dumps(c) and r["labels"] == l]
                if sel:
                    print(f"{data:5s} SSF labels={l:.0%} {c} n={len(sel)} P={sel[0]['params']} memory={sel[0]['memory']} " + " ".join(
                        f"{k}={100*np.mean([r[k] for r in sel]):6.2f}" for k in ("acc", "f1", "tpr", "fpr", "select", "r1") if k in sel[0]), flush=True)


if __name__ == "__main__":
    main()
