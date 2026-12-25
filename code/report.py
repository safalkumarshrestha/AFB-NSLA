"""Turn results/*.json into the paper's LaTeX tables and a Markdown summary.

    python code/report.py        # writes paper/tables/*.tex and results/SUMMARY.md

Significance: two-sided paired t-tests over seeds, Holm-corrected over the ten baselines within
each dataset and metric. ECBRS and the first version of AFB-NSLA are tested separately, without correction.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nids_data import LONG, TASK_NAMES

ROOT = Path(__file__).resolve().parent.parent
RES, TAB = ROOT / "results", ROOT / "paper" / "tables"
DATA = {"nsl": "NSL-KDD", "unsw": "UNSW-NB15", "cic": "CIC-IDS2017", "ton": "TON_IoT", "cic18": "CSE-CIC-IDS2018",
        "iot": "CICIoT2023", "iomt": "CICIoMT2024", "genis": "GeNIS"}
TEX = {d: n.replace("_", r"\_") for d, n in DATA.items()}
FEATURES = {"nsl": 52, "unsw": 39, "cic": 78, "ton": 36, "cic18": 78, "iot": 57, "iomt": 79, "genis": 65}
OURS = "shared"
FIXED = "tally"  # our first version: every family gets an equal share, so the number of tasks must be known
FRESH = ("iomt", "genis")  # no model was tested on them before the final design was fixed
BASELINES = ["frozen", "ft", "lwf", "ewc", "gpm", "gpmr", "er", "derpp", "afb", "irf"]
NAMES = {
    "frozen": "Frozen Task-0", "ft": "Naive fine-tuning", "lwf": "LwF", "ewc": "Replay+EWC", "gpm": "GPM",
    "gpmr": "GPM+Replay", "er": "ER", "derpp": "DER++", "afb": "AFB-NSLA (neural)", "irf": "Incremental forest", FIXED: "Tally forest, fixed shares", OURS: "Tally forest (ours)",
    "joint": "Joint training (reference)", "afb_v1": "AFB-NSLA, first version",
}
REFERENCE = ("joint", "afb_v1")  # shown, but never marked as best
TREES = {"hgb": "Boosted trees, refitted + 200 flows", "hgb_spec": "Boosted trees, one per task + max", "hgb_joint": "Boosted trees, all data (reference)"}
METRICS = [("acc", "Acc.", 1), ("f1", "Macro-F1", 1), ("tpr", "Recall", 1), ("fpr", "FPR", -1),
           ("pr", "PR-AUC", 1), ("cf", "CF", -1), ("rf", "Recall forg.", -1)]
ABL = {OURS: "Full method", FIXED: "fixed shares instead of shared memory", f"{OURS}:no_later": "$-$ counting of later traffic",
       f"{OURS}:no_memory": "$-$ stored flows", f"{OURS}:stored_only": "$-$ current traffic as a stand-in", f"{OURS}:max_pool": "maximum instead of sum",
       f"{OURS}:one_tree": "one tree per family", f"{OURS}:no_receipts": "$-$ receipts (no self-audit)"}
ABL_AFB = {"afb": "Full method", "afb:no_nullspace": "$-$ null-space projection", "afb:no_limit": "$-$ FPR limit per slice",
           "afb:with_limit": "$+$ FPR limit per slice (3%)", "afb:other_fusion": "other fusion (mean/min)",
           "afb:slices_only": "slices only, no core", "afb:with_core": "$+$ consensus core", "afb:core_only": "half-size core only",
           "afb:two_cores": "two cores, no slices"}


def load(stage, data):
    path = RES / f"{stage}_{data}.json"
    if not path.exists():
        return None
    out = {}
    for r in json.loads(path.read_text()):
        out.setdefault(r["variant"], []).append(r)
    return {m: sorted(v, key=lambda r: r["seed"]) for m, v in out.items()}


def num(x, spec=".1f"):
    """Format without a signed zero."""
    t = format(x, spec)
    return t.replace("-", "") if float(t) == 0 and "+" not in spec else ("0.0" if float(t) == 0 else t)


def col(rows, k):
    return 100 * np.array([r[k] for r in rows])


def paired(rows, metric, others):
    """{method: (mean difference ours - other, Holm-adjusted p)}"""
    return holm({m: col(rows[OURS], metric) - col(rows[m], metric) for m in others})


def holm(diffs):
    """Two-sided t-tests of the paired differences: {method: (mean difference, Holm-adjusted p)}"""
    raw = {m: (d.mean(), 1.0 if np.allclose(d, 0) else stats.ttest_1samp(d, 0).pvalue) for m, d in diffs.items()}
    adj, prev = {}, 0.0
    for i, m in enumerate(sorted(raw, key=lambda m: raw[m][1])):
        prev = max(prev, min(1.0, raw[m][1] * (len(raw) - i)))
        adj[m] = (raw[m][0], prev)
    return adj


def compact(R, pair):
    """Methods x datasets, one block per metric. Superscripts mark Holm-significant differences from ours."""
    ms, tex = [m for m in NAMES if m != "afb_v1"], []
    for k, name, s in (q for q in METRICS if q[0] in pair):
        V = {m: [col(R[d][m], k).mean() for d in R] for m in ms}
        V = {m: v + [np.mean(v)] for m, v in V.items()}
        T = {d: paired(R[d], k, BASELINES) for d in R}
        best = [max((m for m in ms if m not in REFERENCE), key=lambda m: s * V[m][i]) for i in range(len(R) + 1)]
        tex.append((r"\midrule " if tex else "") + rf"\multicolumn{{{len(R) + 2}}}{{l}}{{\textbf{{{ {'acc': 'Accuracy', 'tpr': 'Recall', 'fpr': 'False-positive rate'}.get(k, name) }}}}}\\")
        for m in ms:
            t = []
            for i, x in enumerate(V[m]):
                c = r"\textbf{%s}" % num(x) if best[i] == m else num(x)
                if m in BASELINES and i < len(R):
                    diff, p = T[list(R)[i]][m]
                    c += "" if p >= 0.05 else ("$^{-}$" if s * diff > 0 else "$^{+}$")
                t.append(c)
            tex.append((r"\midrule " if m in ("frozen", "afb", FIXED, "joint") else "") + NAMES[m] + " & " + " & ".join(t) + r" \\")
    return "\n".join(tex)


def main_table(R):
    tex, md = [], ["| Dataset | Method | Params | " + " | ".join(n for _, n, _ in METRICS) + " |", "|:--|:--|--:|" + "--:|" * len(METRICS)]
    for d, rows in R.items():
        ms = [m for m in NAMES if m in rows]
        best = {k: max((m for m in ms if m not in REFERENCE), key=lambda m: s * col(rows[m], k).mean()) for k, _, s in METRICS if k not in ("cf", "rf")}
        tex.append(rf"\midrule \multicolumn{{9}}{{l}}{{\textbf{{{TEX[d]}}} ({len(rows[OURS])} seeds)}}\\")
        for m in ms:
            t, k_ = [], []
            for k, _, _ in METRICS:
                v = col(rows[m], k)
                b = best.get(k) == m
                sd = v.std(ddof=1)
                t.append((r"\textbf{%s}" if b else "$%s$") % num(v.mean()) + r"\,{\scriptsize$\pm$%.1f}" % sd)
                k_.append(("**%s**" if b else "%s") % num(v.mean()) + " ± %.1f" % sd)
            if m == "joint":
                t[-2:] = k_[-2:] = ["--", "--"]
            p = round(np.mean([r["params"] for r in rows[m]]))
            tex.append(f"{NAMES[m]} & {p:,} & " + " & ".join(t) + r" \\")
            md.append(f"| {DATA[d]} | {NAMES[m]} | {p:,} | " + " | ".join(k_) + " |")
    return "\n".join(tex), "\n".join(md)


def significance(R):
    tex, md = [], ["| Dataset | Versus | Δ Acc. (pp) | p | Δ Macro-F1 (pp) | p | Δ Recall (pp) | p |", "|:--|:--|--:|--:|--:|--:|--:|--:|"]
    fmt = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    for d, rows in R.items():
        single = [m for m in (FIXED, "afb_v1") if m in rows]  # our earlier models, each tested on its own
        others = [*BASELINES, *single]
        T = {k: paired(rows, k, BASELINES) | {m: paired(rows, k, [m])[m] for m in single} for k in ("acc", "f1", "tpr")}
        tex.append(rf"\midrule \multicolumn{{7}}{{l}}{{\textbf{{{TEX[d]}}}}}\\")
        for m in others:
            cells = [x for k in T for x in (num(T[k][m][0], "+.1f"), fmt(T[k][m][1]))]
            tex.append(NAMES[m] + " & " + " & ".join(f"${c}$" for c in cells) + r" \\")
            md.append(f"| {DATA[d]} | {NAMES[m]} | " + " | ".join(cells) + " |")
    return "\n".join(tex), "\n".join(md)


def per_task(R, iot=False):
    tex = []
    for d, rows in R.items():
        if (len(TASK_NAMES[d]) > 4) != iot:  # streams with more tasks have their own table
            continue
        tex.append(rf"\midrule \textbf{{{TEX[d]}}} & " + " & ".join(TASK_NAMES[d] + [""] * ((7 if iot else 4) - len(TASK_NAMES[d]))) + r" & FPR \\ \midrule")
        for m in ("ewc", "derpp", "afb", "irf", FIXED, OURS, "joint"):
            v = 100 * np.mean([r["per_tpr"] for r in rows[m]], 0)
            tex.append(NAMES[m] + " & " + " & ".join([f"{x:.1f}" for x in v] + [""] * ((7 if iot else 4) - len(v))) + f" & {col(rows[m], 'fpr').mean():.1f}" + r" \\")
    return "\n".join(tex)


def ablation(A, names, metric="acc"):
    """Mean of the full method and change per variant, with uncorrected paired t-tests over seeds."""
    base = next(iter(names))
    ds = [d for d in A if A[d] and base in A[d]]
    tex, md = [], ["| Variant | " + " | ".join(f"{DATA[d]} | Δ | p" for d in ds) + " | Average |", "|:--|" + "--:|" * (3 * len(ds) + 1)]
    for v, name in names.items():
        if not any(v in A[d] for d in ds):
            continue
        t, k, means = [], [], []
        for d in ds:
            if v not in A[d]:  # the variant does not apply to the configuration chosen for d
                t.append("")
                k += ["", "", ""]
                continue
            x = col(A[d][v], metric)
            diff = x - col(A[d][base], metric)
            p = None if np.allclose(diff, 0) else stats.ttest_1samp(diff, 0).pvalue
            ps = "--" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")
            star = "^{*}" if p is not None and p < 0.05 else ""
            t.append(num(x.mean()) if v == base else f"${num(diff.mean(), '+.1f')}{star}$")
            k += [num(x.mean()), "--" if v == base else num(diff.mean(), "+.2f"), ps]
            means.append(x.mean())
        full = len(means) == len(ds)
        avg = np.mean(means) - (0 if v == base else np.mean([col(A[d][base], metric).mean() for d in ds])) if full else None
        t.append("" if avg is None else num(avg) if v == base else f"${num(avg, '+.1f')}$")
        k.append(num(np.mean(means)) if full else "")
        tex.append(name.replace("%", r"\%") + " & " + " & ".join(t) + r" \\")
        md.append("| " + name.replace("$-$", "−").replace("$+$", "+") + " | " + " | ".join(k) + " |")
    return "\n".join(tex), "\n".join(md)


def mark(diff, p, s=1):
    """Superscript for a method whose difference from ours (ours - other) is significant."""
    return "" if p >= 0.05 else ("^{-}" if s * diff > 0 else "^{+}")


def references(R, S):
    """Boosted trees and SSF against ours: accuracy and macro-F1, with sizes. Holm within each family."""
    names = {OURS: NAMES[OURS], **TREES, "ssf0.01": "SSF, 1% of later flows labelled", "ssf0.1": "SSF, 10% of later flows labelled"}
    rows = {d: {**{m: v for m, v in R[d].items() if m in names}, **S.get(d, {})} for d in R}
    tex, md = [], ["| Method | " + " | ".join(f"{DATA[d]} Acc. | F1 | Values" for d in rows) + " |", "|:--|" + "--:|" * (3 * len(rows))]
    for m, name in names.items():
        t, k = [], []
        for d in rows:
            if m not in rows[d]:
                t += ["--", "--"]
                k += ["--", "--", "--"]
                continue
            fam = [q for q in rows[d] if q in TREES] if m in TREES else [q for q in rows[d] if q.startswith("ssf")]
            for metric in ("acc", "f1"):
                x = num(col(rows[d][m], metric).mean())
                sup = "" if m == OURS else mark(*paired(rows[d], metric, fam)[m])
                t.append(f"${x}{sup}$")
                k.append(x + {"": "", "^{-}": " (−)", "^{+}": " (+)"}[sup])
            k.append(f"{np.mean([r['params'] for r in rows[d][m]]):,.0f}")
        rule = r"\midrule " if m in ("hgb", "ssf0.01") else ""
        tex.append(rule + name.replace("%", r"\%") + " & " + " & ".join(t) + r" \\")
        md.append(f"| {name} | " + " | ".join(k) + " |")
    return "\n".join(tex), "\n".join(md)


BUDGET = {OURS: "Tally forest, no budget", "derpp": "DER++, no budget", "ewc": "Replay+EWC, no budget",
          **{f"{m}:budget{e}": f"{n}, {l}" for e, l in (("0.01", "1%"), ("0.05", "5%"), ("0.1", "10%"))
             for m, n in ((OURS, "Tally forest"), ("derpp", "DER++"), ("ewc", "Replay+EWC"))}}


def budget(Q):
    """Accuracy, recall and false alarms (mean and worst seed) of the alarm-budget mode."""
    tex, md = [], ["| Dataset | Method | Acc. | Macro-F1 | Recall | Recall forg. (max) | Flows: FPR (max) | Groups: FPR (max) |", "|:--|:--|--:|--:|--:|--:|--:|--:|"]
    for d, rows in Q.items():
        tex.append(rf"\midrule \multicolumn{{7}}{{l}}{{\textbf{{{TEX[d]}}}}}\\")
        for m, name in BUDGET.items():
            v = {k: col(rows[m], k) for k in ("acc", "f1", "tpr", "rf", "flow_fpr", "group_fpr")}
            c = [num(v[k].mean()) for k in ("acc", "f1", "tpr")] + [f"{num(v[k].mean())} ({num(v[k].max())})" for k in ("rf", "flow_fpr", "group_fpr")]
            md.append(f"| {DATA[d]} | {name} | " + " | ".join(c) + " |")
            if not m.endswith(("0.01", "0.1")):  # the paper shows 5%; the summary has all
                tex.append(name.replace("%", r"\%") + " & " + " & ".join(c).replace("-", "$-$") + r" \\")
    return "\n".join(tex), "\n".join(md)


def low_fpr(R):
    """Recall at a false-positive rate of 1%, with the threshold set on the test scores."""
    tex, md = [], ["| Method | " + " | ".join(DATA[d] for d in R) + " | Average |", "|:--|" + "--:|" * (len(R) + 1)]
    ms = [m for m in (*NAMES, *TREES) if m != "afb_v1" and all(m in R[d] for d in R)]
    nets = [m for m in ms if m not in TREES and m not in REFERENCE]
    v = {m: [col(R[d][m], "r1").mean() for d in R] for m in ms}
    v = {m: x + [np.mean(x)] for m, x in v.items()}
    for m in ms:
        b = [m in nets and v[m][i] == max(v[q][i] for q in nets) for i in range(len(R) + 1)]
        name = {**NAMES, **TREES}[m]
        tex.append((r"\midrule " if m in ("afb", OURS, "joint", "hgb") else "") + name + " & " + " & ".join((r"\textbf{%s}" if q else "%s") % num(x) for x, q in zip(v[m], b)) + r" \\")
        md.append(f"| {name} | " + " | ".join(("**%s**" if q else "%s") % num(x) for x, q in zip(v[m], b)) + " |")
    return "\n".join(tex), "\n".join(md)


def knowledge(rows):
    """What a detector believes about its recall on older families, against the truth on test data.

    One value per run: averages over all earlier families after every task. ``over`` is the overstatement, the part
    by which the belief exceeds the truth, ``off`` the absolute error. Beliefs from single flows are compared with
    the recall per flow, beliefs from patterns (ours, and the self-checking control) with the recall per pattern.
    ``flow`` is the recall per flow for all of them: use it, not ``true``, to compare methods with each other.
    ``over_pattern`` is the overstatement per pattern for all of them, to compare a method with its self-checking version.
    """
    out = {}
    for r in rows:
        K = [k for k in r["known"] if k[1] < k[0] and k[2] is not None]
        b, y = (np.array([k[i] for k in K]) for i in (2, 5 if r["method"] in (OURS, FIXED) or r["cfg"].get("self_check") else 4))
        v = dict(believed=b.mean(), true=y.mean(), over=np.maximum(0, b - y).mean(), off=np.abs(b - y).mean(), wrong=(b - y > 0.05).mean(),
                 flow=np.mean([k[4] for k in K]), over_pattern=np.maximum(0, b - [k[5] for k in K]).mean())
        if K[0][3] is not None:
            lo = np.array([k[3] for k in K])
            if r.get("stored"):  # the report without following the boxes of the receipts through the other forests
                v["plain"] = np.abs(np.array([q for k, q in zip(r["known"], r["stored"]) if k[1] < k[0] and k[2] is not None]) - y).mean()
            v |= dict(bound=lo.mean(), broken=(lo > y).mean(), bound_over=np.maximum(0, lo - y).mean())
        for k, x in v.items():
            out.setdefault(k, []).append(100 * x)
    return {k: np.array(v) for k, v in out.items()}


CHECKED = {**{m: NAMES[m] for m in ("ft", "lwf", "gpm", "gpmr", "er", "derpp", "ewc", "irf", "frozen", "afb", FIXED, OURS)},
           "er:self_check": "ER, half of its memory for checks", "derpp:self_check": "DER++, half of its memory for checks",
           "ewc:self_check": "Replay+EWC, half of its memory for checks"}


def self_knowledge(R, C):
    """Overstatement per method and dataset; on average also believed and true recall and the lower bound."""
    ms = [m for m in CHECKED if all(m in R[d] or m in C.get(d, {}) for d in R)]
    V = {(d, m): knowledge(R[d][m] if m in R[d] else C[d][m]) for d in R for m in ms}
    tex, md = [], ["| Method | " + " | ".join(f"{DATA[d]}: believed / true / overstated" for d in R) + " | Average | Absolute error | 95 % bound | Recall per flow |", "|:--|" + "--:|" * (len(R) + 4)]
    for m in ms:
        t, k = [], []
        for d in R:
            x = num(V[d, m]["over"].mean())
            if m in BASELINES:  # superscripts: the overstatement differs significantly from ours
                diff, p = holm({q: V[d, OURS]["over"] - V[d, q]["over"] for q in BASELINES})[m]
                x = f"${x}{mark(diff, p, -1)}$"
            t.append(x)
            k.append(" / ".join(num(V[d, m][q].mean()) for q in ("believed", "true", "over")))
        a = {q: num(np.mean([V[d, m][q].mean() for d in R])) if q in V[d, m] else "--" for q in ("believed", "true", "over", "off", "bound", "flow")}
        rule = r"\midrule " if m in ("frozen", FIXED, "er:self_check") else ""
        tex.append(rule + CHECKED[m] + " & " + " & ".join([*t, a["over"], a["off"], a["believed"], a["bound"], a["true"], a["flow"]]) + r" \\")
        md.append(f"| {CHECKED[m]} | " + " | ".join([*k, " / ".join(a[q] for q in ("believed", "true", "over")), a["off"], a["bound"], a["flow"]]) + " |")
    for m in ms:
        if all("bound" in V[d, m] for d in R):
            md += ["", f"{CHECKED[m]}: mean 95 % lower bound, and share of cases in which it exceeded the true recall per pattern: "
                   + "; ".join(f"{DATA[d]} {num(V[d, m]['bound'].mean())} ({num(V[d, m]['broken'].mean())} %)" for d in R) + "."]
    return "\n".join(tex), "\n".join(md)


HIDDEN = {"er": "ER", "derpp": "DER++", "ewc": "Replay+EWC", "irf": "Incremental forest", "afb": "AFB-NSLA (neural)", OURS: "Tally forest (ours)"}
SHARES = ("0", "0.05", "0.2")
MODES = {"": "", ":filter": ", filtered", ":self_check": ", self-checking"}


def hidden_rows(H, m, share, mode, key):
    """One array of runs per dataset, for one method and one share of old attacks labelled as benign."""
    rows = [H[d][f"{m}:hidden{share}{mode}"] for d in H]
    return [col(v, key) if key in ("acc", "f1", "tpr", "fpr") else knowledge(v)[key] for v in rows]


def hidden_average(*args):
    return np.mean([v.mean() for v in hidden_rows(*args)])


def hidden(H):
    """Old attacks reappear, labelled as benign: macro-F1, recall per flow on older families and overstatement."""
    has = lambda m, mode: all(f"{m}:hidden{s}{mode}" in H[d] for d in H for s in SHARES)
    ks = ("f1", "flow", "over")
    tex, md = [], ["| Method | " + " | ".join(f"{100 * float(s):g} % hidden: F1 / recall on older families / overstated" for s in SHARES) + " |", "|:--|" + "--:|" * len(SHARES)]
    for mode, text in MODES.items():
        ms = [m for m in HIDDEN if has(m, mode)]
        for m in ms:
            c = [[num(hidden_average(H, m, s, mode, k)) for s in SHARES] for k in ks]
            rule = r"\midrule " if mode and m == ms[0] else ""
            tex.append(rule + HIDDEN[m] + text + " & " + " & ".join(x for q in c for x in q) + r" \\")
            md.append(f"| {HIDDEN[m]}{text} | " + " | ".join(" / ".join(c[k][i] for k in range(3)) for i in range(len(SHARES))) + " |")
    for k, title in (("f1", "Macro-F1"), ("flow", "Recall per flow on older families"), ("over", "Overstatement")):
        md += ["", f"{title} per dataset at 0 / 5 / 20 % hidden attacks:", "", "| Method | " + " | ".join(DATA[d] for d in H) + " |", "|:--|" + "--:|" * len(H)]
        for mode, text in MODES.items():
            for m in HIDDEN:
                if has(m, mode):
                    v = [hidden_rows(H, m, s, mode, k) for s in SHARES]
                    md.append(f"| {HIDDEN[m]}{text} | " + " | ".join(" / ".join(num(x[i].mean()) for x in v) for i in range(len(H))) + " |")
    return "\n".join(tex), "\n".join(md)


def belief_figure(H):
    """One small panel per method: believed and true recall on older families against the share of hidden attacks."""
    ms = ["er", "derpp", "ewc", "irf", OURS]
    tex = [r"\definecolor{believed}{HTML}{F47230}", r"\definecolor{truth}{HTML}{257DE0}", r"\begin{tikzpicture}",
           rf"\begin{{groupplot}}[group style={{group size={len(ms)} by 1,horizontal sep=3.5mm,yticklabels at=edge left}}, width=0.245\linewidth, height=43mm,",
           r"  xmin=-0.15, xmax=2.15, ymin=40, ymax=100, xtick={0,1,2}, xticklabels={0,5,20}, axis lines=left, axis line style={black!45,-},",
           r"  ymajorgrids, major grid style={black!10}, tick style={draw=none}, tick label style={font=\scriptsize},",
           r"  every axis label/.append style={font=\scriptsize}, title style={font=\scriptsize,yshift=-1.5mm},",
           r"  legend style={draw=none,fill=none,font=\scriptsize,legend columns=3,/tikz/every even column/.append style={column sep=3mm}}]"]
    for i, m in enumerate(ms):
        opts = [f"title={{{HIDDEN[m]}}}"] + ([r"ylabel={Recall on older families (\%)}", "legend to name=beliefs"] if i == 0 else [])
        opts += [r"xlabel={Old attacks labelled benign (\% of benign flows)}"] if i == 2 else []
        tex.append(rf"\nextgroupplot[{','.join(opts)}]")
        lines = [("believed", "what the detector reports", "believed,dashed,mark=square*"), ("true", "truth", "truth,mark=*")]
        for key, name, style in [*lines, *([("bound", "", "black!55,densely dotted,mark=triangle*")] if m == OURS else [])]:
            pts = " ".join(f"({x},{hidden_average(H, m, s, '', key):.2f})" for x, s in enumerate(SHARES))
            tex.append(rf"\addplot[{style},line width=1pt,mark size=1.6pt,mark options={{solid}}] coordinates {{{pts}}};")
            if i == 0:
                tex.append(rf"\addlegendentry{{{name}}}")
        if i == 0:  # the bound exists for ours only, but the legend is made in the first panel
            tex += [r"\addlegendimage{black!55,densely dotted,mark=triangle*,line width=1pt,mark size=1.6pt,mark options={solid}}", r"\addlegendentry{95\% lower bound (ours only)}"]
    return "\n".join(tex + [r"\end{groupplot}", r"\end{tikzpicture}", "", r"\pgfplotslegendfromname{beliefs}"])


def resistance(R):
    """Certified before any later data are seen: share of a family that survives n contradicting flows."""
    ns = (0, 10, 100, 1000)
    tex, md = [], ["| Dataset | " + " | ".join(f"n = {n}: share (95 % bound)" for n in ns) + " |", "|:--|" + "--:|" * len(ns)]
    for d in R:
        v = 100 * np.mean([np.mean(r["resists"], 0) for r in R[d][OURS]], 0)  # over families and seeds
        c = [f"{num(p)} ({num(lo)})" for p, lo in v]
        tex.append(f"{TEX[d]} & " + " & ".join(c) + r" \\")
        md.append(f"| {DATA[d]} | " + " | ".join(c) + " |")
    return "\n".join(tex), "\n".join(md)


def long_stream(L):
    """Many tasks, one attack type each. The marks compare with ours (paired t-tests, Holm over the other methods).
    The Markdown table also lists the methods that chose a threshold rule on the shorter streams, run with this rule."""
    tex, md = [], ["| Stream | Method | Acc. | Macro-F1 | Recall | FPR | Believed / true recall on older types | Overstated | Absolute error |", "|:--|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for d, rows in L.items():
        tex.append((r"\midrule " if tex else "") + rf"\multicolumn{{8}}{{l}}{{\textbf{{{DATA[LONG[d]]}}}, {len(TASK_NAMES[d])} tasks}}\\")
        ms = [m for m in ("er", "derpp", "ewc", "irf", "afb", FIXED, OURS) if m in rows]
        T = {k: paired(rows, k, ms[:-1]) for k in ("acc", "f1")}
        for m in [*ms, *(["joint"] if "joint" in rows else [])]:
            c = [num(col(rows[m], k).mean()) for k in ("acc", "f1", "tpr", "fpr")]
            c[:2] = [f"${x}{mark(*T[k][m])}$" if m in T[k] else x for x, k in zip(c, ("acc", "f1"))]
            if m == "joint":
                c += ["--"] * 3
            else:
                v = knowledge(rows[m])
                c += [f"{num(v['believed'].mean())} / {num(v['true'].mean())}", num(v["over"].mean()), num(v["off"].mean())]
            tex.append((r"\midrule " if m in (FIXED, "joint") else "") + NAMES[m] + " & " + " & ".join(c) + r" \\")
            md.append(f"| {DATA[LONG[d]]} | {NAMES[m]} | " + " | ".join(x.replace("$", "").replace("^{-}", " (−)").replace("^{+}", " (+)") for x in c) + " |")
        for m in (m for m in rows if m.endswith(":rule")):
            c = [num(col(rows[m], k).mean()) for k in ("acc", "f1", "tpr", "fpr")]
            v = None if m.startswith("joint") else knowledge(rows[m])
            c += ["--"] * 3 if v is None else [f"{num(v['believed'].mean())} / {num(v['true'].mean())}", num(v["over"].mean()), num(v["off"].mean())]
            md.append(f"| {DATA[LONG[d]]} | {NAMES[m.split(':')[0]]}, with its threshold rule | " + " | ".join(c) + " |")
    return "\n".join(tex), "\n".join(md)


def added(E):
    """ECBRS, added after the plan was fixed (code/compare_ecbrs.py): one comparison per stream, so without correction."""
    fmt = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    tex, md = [], ["| Stream | Accuracy: ECBRS / ours | Ours minus ECBRS | p | Macro-F1: ECBRS / ours | Ours minus ECBRS | p | Overstated: ECBRS / ours | Recall: ECBRS / ours | FPR: ECBRS / ours |", "|:--|" + "--:|" * 9]
    for d, rows in E.items():
        t, k = [], []
        for metric in ("acc", "f1"):
            diff, p = paired(rows, metric, ["ecbrs"])["ecbrs"]
            both = [num(col(rows[m], metric).mean()) for m in ("ecbrs", OURS)]
            t += [*both, f"${num(diff, '+.1f')}$", f"${fmt(p)}$"]
            k += [" / ".join(both), num(diff, "+.1f"), fmt(p)]
        over = [num(knowledge(rows[m])["over"].mean()) for m in ("ecbrs", OURS)]
        name = DATA[d] if d in DATA else f"{DATA[LONG[d]]}, {len(TASK_NAMES[d])} tasks"
        tex.append((r"\midrule " if d == next(iter(LONG)) else "") + name.replace("_", r"\_") + " & " + " & ".join(t + over) + r" \\")
        md.append(f"| {name} | " + " | ".join(k + [" / ".join(over)] + [" / ".join(num(col(rows[m], q).mean()) for m in ("ecbrs", OURS)) for q in ("tpr", "fpr")]) + " |")
        if "ecbrs:rule" in rows:
            md.append(f"| {name}, ECBRS with its threshold rule | " + num(col(rows["ecbrs:rule"], "acc").mean()) + " | | | " + num(col(rows["ecbrs:rule"], "f1").mean()) + " |" + " |" * 5)
    return "\n".join(tex), "\n".join(md)


def added_macros(E):
    vals, short = {}, [d for d in E if d in DATA]
    for d, rows in E.items():
        for m in (q for q in rows if q.startswith("ecbrs")):
            vals |= {f"{d}.{m.replace(':', '.')}.{k}": num(col(rows[m], k).mean()) for k in ("acc", "f1", "tpr", "fpr")}
        vals |= {f"kn.{d}.ecbrs.{k}": num(x.mean()) for k, x in knowledge(rows["ecbrs"]).items()}
    for k in ("acc", "f1"):
        T = [paired(E[d], k, ["ecbrs"])["ecbrs"] for d in short]
        vals[f"all.ecbrs.{k}"] = num(np.mean([col(E[d]["ecbrs"], k).mean() for d in short]))
        vals[f"all.ecbrs.{k}.behind"] = "zero one two three four five six seven eight".split()[sum(p < 0.05 and x > 0 for x, p in T)]
        vals[f"all.ecbrs.{k}.ahead"] = str(sum(p < 0.05 and x < 0 for x, p in T))
    for name, ds in (("all", short), ("rest", [d for d in short if d != "nsl"])):
        vals |= {f"kn.{name}.ecbrs.{k}": num(np.mean([knowledge(E[d]["ecbrs"])[k].mean() for d in ds])) for k in ("believed", "true", "over", "off", "flow")}
    return vals


def scoreboard(R):
    """Wins / ties / losses of the tally forest against the ten baselines (Holm-corrected, 0.05)."""
    md = ["| Dataset | Metric | Better | Not significant | Worse | Best baseline | Ours |", "|:--|:--|--:|--:|--:|:--|--:|"]
    for d, rows in R.items():
        for k, n, s in METRICS[:3]:
            T = paired(rows, k, BASELINES)
            w, l = (sum(p < 0.05 and x * sg > 0 for x, p in T.values()) for sg in (1, -1))
            b = max(BASELINES, key=lambda m: col(rows[m], k).mean())
            md.append(f"| {DATA[d]} | {n} | {w} | {len(T)-w-l} | {l} | {NAMES[b]} {num(col(rows[b], k).mean())} | {num(col(rows[OURS], k).mean())} |")
    return "\n".join(md)


def knowledge_macros(R, C, H, L):
    """Numbers on self-knowledge, hidden attacks, resistance and the long stream."""
    vals, ratio, keys = {}, {}, ("believed", "true", "over", "off", "plain", "wrong", "bound", "broken", "flow", "over_pattern")
    for d in R:
        for m in {**R[d], **C.get(d, {})}:
            if m in CHECKED:
                v = knowledge(R[d][m] if m in R[d] else C[d][m])
                vals.update({f"kn.{d}.{m.replace(':', '.')}.{k}": num(v[k].mean()) for k in keys if k in v})
        # a flow takes one number of 32 bits per feature
        ratio[d] = np.mean([FEATURES[d] * r["receipts"][0] / r["receipts"][1] for r in R[d][OURS]])
        vals[f"receipt.{d}"] = f"{ratio[d]:.0f}"
        for i, n in enumerate((0, 10, 100, 1000)):
            vals[f"resist.{d}.{n}"] = num(100 * np.mean([np.mean(r["resists"], 0)[i][0] for r in R[d][OURS]]))
    vals["receipt.min"], vals["receipt.max"] = f"{min(ratio.values()):.0f}", f"{max(ratio.values()):.0f}"
    for m in CHECKED:
        v = [knowledge(R[d][m] if m in R[d] else C[d][m]) for d in R if m in R[d] or m in C.get(d, {})]
        if len(v) == len(R):
            name = m.replace(":", ".")
            vals.update({f"kn.all.{name}.{k}": num(np.mean([q[k].mean() for q in v])) for k in keys if k in v[0]})
            # the audit fails on NSL-KDD (see the paper), so the text also gives averages over the others
            vals.update({f"kn.rest.{name}.{k}": num(np.mean([q[k].mean() for d, q in zip(R, v) if d != "nsl"])) for k in keys if k in v[0]})
            for k in ("acc", "f1", "tpr"):
                vals[f"kn.all.{name}.{k}"] = num(np.mean([col(R[d][m] if m in R[d] else C[d][m], k).mean() for d in R]))
    learn = [m for m in BASELINES if m != "frozen"]
    if all(f"kn.all.{m}.over" in vals for m in (*learn, OURS)):
        for d in (*R, "rest", "all"):
            x = [float(vals[f"kn.{d}.{m}.over"]) for m in learn]
            vals[f"kn.{d}.learn.min"], vals[f"kn.{d}.learn.max"] = num(min(x)), num(max(x))
        x = [float(vals[f"kn.{d}.{OURS}.over"]) for d in R if d != "nsl"]
        vals["kn.rest.ours.min"], vals["kn.rest.ours.max"] = num(min(x)), num(max(x))
    for m, s, mode in ((m, s, q) for m in HIDDEN for s in SHARES for q in MODES) if H else ():
        name = f"{m}:hidden{s}{mode}"
        if all(name in H[d] for d in H):
            for k in ("acc", "f1", "tpr", "fpr", "believed", "true", "over", "flow", *(("bound", "broken") if m == OURS or "self" in mode else ())):
                v = hidden_rows(H, m, s, mode, k)
                vals[f"hid.{name.replace(':hidden', '.').replace(':', '.')}.{k}"] = num(np.mean([x.mean() for x in v]))
                vals.update({f"hid.{d}.{name.replace(':hidden', '.').replace(':', '.')}.{k}": num(x.mean()) for d, x in zip(H, v)})
    for d, m, rows in ((d, m, v) for d in L for m, v in L[d].items()):
        m = m.replace(":", ".")
        for k in ("acc", "f1", "tpr", "fpr"):
            vals[f"long.{d}.{m}.{k}"] = num(col(rows, k).mean())
        if not m.startswith("joint"):
            vals.update({f"long.{d}.{m}.{k}": num(x.mean()) for k, x in knowledge(rows).items()})
    return vals


def side_macros():
    """Timings (code/latency.py) and the small checks (code/extra.py), if they were run."""
    vals, read = {}, lambda name: json.loads((RES / name).read_text()) if (RES / name).exists() else {}
    T, N, M, H = read("timing.json"), read("extra_types.json"), read("extra_memory.json"), read("extra_hidden.json")
    for m in dict.fromkeys(k.split(".")[1] for k in T):
        v = [x for k, x in T.items() if k.split(".")[1] == m]
        for k, name in (("train", "train_s"), ("score", "score_us")):
            x = [q[name] for q in v]
            vals[f"time.{m}.{k}.min"], vals[f"time.{m}.{k}.max"] = f"{min(x):.1f}", f"{max(x):.1f}"
    x = [T[f"{d}.{OURS}"]["score_us"] / T[f"{d}.ewc"]["score_us"] for d in DATA if f"{d}.{OURS}" in T]
    if x:
        vals["time.ratio.min"], vals["time.ratio.max"] = f"{min(x):.0f}", f"{max(x):.0f}"
    for fam in (k for k in N if k != "types"):
        vals.update({f"nt.{fam}.{k}": num(100 * x) for k, x in N[fam].items() if k != "cases"})
    for fam, types in N.get("types", {}).items():
        for k, (recall, _, train) in types.items():
            vals[f"nt.{k}.train"], vals[f"nt.{k}.recall"] = f"{train:,}", num(100 * recall)
    for k, v in M.items():  # validation data
        vals |= {f"mem.{k}.over": num(100 * v["over"]), f"mem.{k}.iot": num(100 * v["per"]["iot"])}
    for d, v in H.items():
        vals |= {f"share.{d}.{s}": num(100 * x) for s, x in v.items()}
    first = read("ssf_planned/ssf_cic18.json")  # before SSF could choose its authors' scaling, which it does only here
    for l in (0.01, 0.1) if first else ():
        vals[f"cic18.ssf{l:g}.planned.f1"] = num(100 * np.mean([r["f1"] for r in first if r["labels"] == l]))
    if H:
        x = [100 * v["0.2"] for d, v in H.items() if d != "cic"]  # the families of CIC-IDS2017 are far too small
        vals |= {"share.min.0.2": f"{min(x):.0f}", "share.max.0.2": f"{max(x):.0f}"}
    return vals


def macros(R, U, A, S, Q, extra):
    r"""\\res{key} lookups for numbers quoted in the prose; an unknown key is a LaTeX error."""
    vals = {}
    for tag, src in (("", R), ("dedup.", U)):
        for d, rows in src.items():
            for m, v in rows.items():
                for k, _, _ in METRICS:
                    vals[f"{tag}{d}.{m}.{k}"] = num(col(v, k).mean())
                    vals[f"{tag}{d}.{m}.{k}.sd"] = f"{col(v, k).std(ddof=1):.1f}"
                vals[f"{tag}{d}.{m}.params"] = f"{np.mean([r['params'] for r in v]):,.0f}"
    for d in R:
        for k, _, _ in METRICS[:3]:
            T, b = paired(R[d], k, BASELINES), max(BASELINES, key=lambda m: col(R[d][m], k).mean())
            vals[f"{d}.best.{k}"], vals[f"{d}.best.{k}.name"] = num(col(R[d][b], k).mean()), NAMES[b]
            vals[f"{d}.wins.{k}"] = str(sum(p < 0.05 and x > 0 for x, p in T.values()))
            vals[f"{d}.losses.{k}"] = str(sum(p < 0.05 and x < 0 for x, p in T.values()))
        for m in R[d]:
            for j, x in enumerate(100 * np.mean([r["per_tpr"] for r in R[d][m]], 0)):
                vals[f"{d}.{m}.tpr.{j}"] = f"{x:.1f}"
    ms = [*BASELINES, FIXED, OURS]
    for k, _, _ in METRICS[:2]:
        V = np.array([[col(R[d][m], k).mean() for m in ms] for d in R])
        rank = np.mean([stats.rankdata(-v) for v in V], 0)
        for i, m in enumerate(ms):
            vals[f"all.{m}.{k}"], vals[f"all.{m}.{k}.rank"] = f"{V[:, i].mean():.1f}", f"{rank[i]:.1f}"
        for w in ("wins", "losses"):
            vals[f"all.{w}.{k}"] = str(sum(int(vals[f"{d}.{w}.{k}"]) for d in R))
        vals[f"all.ties.{k}"] = str(len(BASELINES) * len(R) - int(vals[f"all.wins.{k}"]) - int(vals[f"all.losses.{k}"]))
        for m in ("joint", *TREES):
            if all(m in R[d] for d in R):
                vals[f"all.{m}.{k}"] = f"{np.mean([col(R[d][m], k).mean() for d in R]):.1f}"
    for k in ("acc", "f1"):
        vals[f"all.gap.{k}"] = num(abs(np.mean([(col(R[d][OURS], k) - col(R[d][FIXED], k)).mean() for d in R])))
    if all("hgb_spec" in R[d] for d in R):
        vals["all.hgb_spec.params.max"] = f"{max(r['params'] for d in R for r in R[d]['hgb_spec']):,}"
    for d, rows in A.items():
        for v in rows or {}:
            for k in ("acc", "f1"):
                vals[f"abl.{d}.{v}.{k}"] = f"{col(rows[v], k).mean():.1f}"
    for d in A:
        if A[d] and f"{OURS}:no_receipts" in A[d]:
            vals[f"abl.{d}.receipts.loss"] = num((col(A[d][f"{OURS}:no_receipts"], "f1") - col(A[d][OURS], "f1")).mean())
    for v in ABL:
        if all(A[d] and v in A[d] for d in A):  # points lost without a part, on average over the datasets
            vals[f"abl.all.{v}.f1.loss"] = num(np.mean([(col(A[d][OURS], "f1") - col(A[d][v], "f1")).mean() for d in A]))
    for d, rows in S.items():
        for m, v in rows.items():
            for k in ("acc", "f1", "tpr", "fpr"):
                vals[f"{d}.{m}.{k}"] = num(col(v, k).mean())
            if all(r.get("wrong") is not None for r in v):  # attacks of later tasks that SSF stores as benign
                vals[f"{d}.{m}.wrong"] = num(col(v, "wrong").mean(), ".0f")
    if S:
        x = [r["memory"] for rows in S.values() for v in rows.values() for r in v]
        vals |= {"ssf.memory.min": f"{min(x):,}", "ssf.memory.max": f"{max(x):,}"}
    for m in ("ssf0.01", "ssf0.1"):
        if S and all(m in S[d] for d in S):  # over the datasets on which SSF was run
            for k in ("acc", "f1"):
                T = [paired({OURS: R[d][OURS], **S[d]}, k, list(S[d]))[m] for d in S]
                vals[f"all.{m}.{k}"] = num(np.mean([col(S[d][m], k).mean() for d in S]))
                vals[f"all.{m}.{k}.behind"] = str(sum(p < 0.05 and x > 0 for x, p in T))
                vals[f"all.{m}.{k}.ahead"] = str(sum(p < 0.05 and x < 0 for x, p in T))
            if all(f"{d}.{m}.wrong" in vals for d in S):
                x = [int(vals[f"{d}.{m}.wrong"]) for d in S]
                vals |= {f"all.{m}.wrong.min": str(min(x)), f"all.{m}.wrong.max": str(max(x))}
    for d, rows in Q.items():
        for m, v in rows.items():
            for k in ("acc", "f1", "tpr", "rf", "flow_fpr", "group_fpr"):
                vals[f"bud.{d}.{m}.{k}"], vals[f"bud.{d}.{m}.{k}.max"] = num(col(v, k).mean()), num(col(v, k).max())
    for m in BUDGET if Q else ():
        for k in ("acc", "f1", "tpr", "rf", "flow_fpr", "group_fpr"):
            vals[f"bud.all.{m}.{k}"] = num(np.mean([col(Q[d][m], k).mean() for d in Q]))
            vals[f"bud.all.{m}.{k}.max"] = num(max(col(Q[d][m], k).max() for d in Q))
    if all("r1" in r for d in R for v in R[d].values() for r in v):
        for m in (*NAMES, *TREES):
            if all(m in R[d] for d in R):
                x = [col(R[d][m], "r1").mean() for d in R]
                vals[f"all.{m}.r1"] = num(np.mean(x))
                vals.update({f"{d}.{m}.r1": num(y) for d, y in zip(R, x)})
    vals |= extra
    lines = [r"\newcommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\errmessage{unknown result: #1}\fi}"]
    return "\n".join(lines + [rf"\expandafter\def\csname res@{k}\endcsname{{{v}}}" for k, v in vals.items()])


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    R = {d: r for d in DATA if (r := load("final", d))}
    A = {d: load("ablate", d) for d in DATA}
    for d in R:  # the model with fixed shares was tuned and run on its own
        if A[d]:
            A[d][FIXED] = R[d][FIXED]
    U = {d: r for d in DATA if (r := load("final", f"{d}_dedup")) and OURS in r}
    S = {}
    for d in R:
        if (RES / f"ssf_{d}.json").exists():
            for r in sorted(json.loads((RES / f"ssf_{d}.json").read_text()), key=lambda r: r["seed"]):
                S.setdefault(d, {}).setdefault(f"ssf{r['labels']:g}", []).append(r)
    Q = {d: r for d in DATA if (r := load("budget", d))}
    C = {d: r for d in DATA if (r := load("check", d))}
    H = {d: r for d in DATA if (r := load("hidden", d))}
    L = {d: r for d in LONG if (r := load("long", d))}
    E = {d: {OURS: r[OURS], **e} for stage, src in (("final", R), ("long", L)) for d, r in src.items() if (e := load(f"ecbrs_{stage}", d))}
    out = ["# Results summary", "", "Generated by `python code/report.py`. Percent, mean ± sample std over seeds. "
           "Bold = best among methods that see the tasks one after another.", ""]
    out += ["## Scoreboard against the ten baselines", "", scoreboard(R), ""]
    half = list(R)[: (len(R) + 1) // 2]  # the main table fills two pages
    (TAB / "main2.tex").write_text(main_table({d: r for d, r in R.items() if d not in half})[0] + "\n")
    for name, (tex, md) in {"main": main_table(R), "significance": significance(R)}.items():
        (TAB / f"{name}.tex").write_text((main_table({d: R[d] for d in half})[0] if name == "main" else tex) + "\n")
        out += [f"## {name.capitalize()}", "", md, ""]
    if any(A[d] and OURS in A[d] for d in A):
        (TAB / "ablation.tex").write_text(ablation(A, ABL, "f1")[0] + "\n")
        out += [f"## Ablation of the tally forest, {n}\n\n{ablation(A, ABL, k)[1]}\n" for k, n in (("f1", "macro-F1"), ("acc", "accuracy"))]
    out += ["## Ablation of the earlier neural AFB-NSLA, accuracy", "", ablation(A, ABL_AFB)[1], ""]
    (TAB / "compact_acc.tex").write_text(compact(R, ("acc", "f1")) + "\n")
    (TAB / "compact_recall.tex").write_text(compact(R, ("tpr", "fpr")) + "\n")
    (TAB / "per_task.tex").write_text(per_task(R) + "\n")
    (TAB / "per_task_iot.tex").write_text(per_task(R, iot=True) + "\n")
    knows = all("known" in r for d in R for m in (*BASELINES, FIXED, OURS) for r in R[d][m])
    (TAB / "numbers.tex").write_text(macros(R, U, A, S, Q, side_macros() | (knowledge_macros(R, C, H, L) if knows else {}) | (added_macros(E) if E else {})) + "\n")
    extra = {"references": ("Boosted trees and SSF ((−)/(+): significantly worse/better than ours)", references, (R, S))}
    if knows:
        extra["self_knowledge"] = ("What the detectors know about their own recall on older families", self_knowledge, (R, C))
        extra["resistance"] = ("Recall of a new family that survives n contradicting flows, certified in advance", resistance, (R,))
    if H:
        extra["hidden"] = ("Attacks of earlier families reappear, labelled as benign (averages over the datasets)", hidden, (H,))
        (TAB / "beliefs.tex").write_text(belief_figure(H) + "\n")
    if L:
        extra["long"] = ("Long streams, one attack type per task", long_stream, (L,))
    if E:
        extra["ecbrs"] = ("ECBRS, a published method for intrusion detection (added later, not among the ten baselines)", added, (E,))
    if Q:
        extra["budget"] = ("Optional alarm-budget mode", budget, (Q,))
    if all("r1" in r for d in R for v in R[d].values() for r in v):
        extra["low_fpr"] = ("Recall at 1% false positives", low_fpr, (R,))
    for name, (title, fn, args) in extra.items():
        tex, md = fn(*args)
        (TAB / f"{name}.tex").write_text(tex + "\n")
        out += [f"## {title}", "", md, ""]
    if U:
        out += ["## Main table with duplicate test rows removed", "", main_table(U)[1], ""]
    (RES / "SUMMARY.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
