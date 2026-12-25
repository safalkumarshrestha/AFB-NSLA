"""Single-thread training time per task and scoring time per flow. Timings depend on the machine.

    python code/latency.py      # writes results/timing.json; run it on an otherwise idle machine
"""

import json
import time

import benchmark as B  # sets BLAS to one thread before importing numpy
import numpy as np

METHODS = ("ewc", "derpp", "afb", "irf", "tally", "shared")


def main():
    out = {}
    for data in B.DATASETS:
        tasks, d = B.stream(data, 0, "test")
        cfg = json.loads((B.RESULTS / f"tuned_{data}.json").read_text())
        X = np.vstack([t["test"][0] for t in tasks])
        X = X[np.random.default_rng(0).permutation(len(X))[:20_000]]
        for method in METHODS:
            model = B.build(method, d, 0, cfg[method], len(tasks))
            fit = []
            for t in tasks:
                t0 = time.perf_counter()
                model.fit_task(*t["train"])
                fit.append(time.perf_counter() - t0)
            runs = []
            for _ in range(9):
                t0 = time.perf_counter()
                for i in range(0, len(X), 1000):
                    model.score(X[i : i + 1000])
                runs.append(1e6 * (time.perf_counter() - t0) / len(X))
            flows = np.mean([len(t["train"][1]) for t in tasks])
            out[f"{data}.{method}"] = dict(train_s=float(np.mean(fit)), score_us=float(np.median(runs)), flows=float(flows))
            print(f"{data:5s} {method:6s} training {np.mean(fit):6.2f} s per task of {flows:,.0f} flows, scoring {np.median(runs):.2f} us per flow", flush=True)
    (B.RESULTS / "timing.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
