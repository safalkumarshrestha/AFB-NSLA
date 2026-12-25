"""Task streams for the corrected AFB-NSLA benchmark.

Differences from the loaders in ``fb_nsla_real.py`` / ``test_fb_nsla_cicids2017.py``:
  * UNSW-NB15 is evaluated on its official test partition, not on a random slice of the
    training partition (which shares 97% of its Generic attack rows with training).
  * Every random split is a *group* split: rows that agree to two significant digits in every
    feature always land on the same side, so near-duplicates never straddle a split.
  * Tuning uses ``load_tuning_stream``: training files only, with ordinary validation rows plus
    a *shifted* set made of whole attack types and benign services that training never sees.
Normalisation statistics come from the Task-0 training split only.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from download_data import iot_file
from fb_nsla_real import DOS_ATTACKS, PROBE_ATTACKS, R2L_ATTACKS, U2R_ATTACKS, resolve_data_file

CIC_FILES = [
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
CIC18_FILES = [  # chronological: brute force, DDoS, web attacks, botnet
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
]
TON_FAMILIES = [("dos", "ddos"), ("scanning", "mitm"), ("injection", "password", "xss"), ("backdoor", "ransomware")]
UNSW_FAMILIES = [
    ("Generic",),
    ("Exploits", "DoS"),
    ("Fuzzers", "Reconnaissance"),
    ("Analysis", "Backdoor", "Shellcode", "Worms"),
]
IOT_FAMILIES = {  # the seven attack categories of CICIoT2023, one task each
    "DDoS": ("DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood", "DDoS-ICMP_Flood", "DDoS-ICMP_Fragmentation", "DDoS-PSHACK_Flood",
             "DDoS-RSTFINFlood", "DDoS-SYN_Flood", "DDoS-SlowLoris", "DDoS-SynonymousIP_Flood", "DDoS-TCP_Flood",
             "DDoS-UDP_Flood", "DDoS-UDP_Fragmentation"),
    "DoS": ("DoS-HTTP_Flood", "DoS-SYN_Flood", "DoS-TCP_Flood", "DoS-UDP_Flood"),
    "Recon": ("Recon-HostDiscovery", "Recon-OSScan", "Recon-PingSweep", "Recon-PortScan", "VulnerabilityScan"),
    "Web": ("Backdoor_Malware", "BrowserHijacking", "CommandInjection", "SqlInjection", "Uploading_Attack", "XSS"),
    "Brute force": ("DictionaryBruteForce",),
    "Spoofing": ("DNS_Spoofing", "MITM-ArpSpoofing"),
    "Mirai": ("Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain"),
}
IOMT_FAMILIES = {  # the attack categories of CICIoMT2024, in the order in which they were captured
    "MQTT": ("MQTT-DDoS-Connect_Flood", "MQTT-DDoS-Publish_Flood", "MQTT-DoS-Connect_Flood", "MQTT-DoS-Publish_Flood", "MQTT-Malformed_Data"),
    "DoS": ("TCP_IP-DoS-ICMP", "TCP_IP-DoS-SYN", "TCP_IP-DoS-TCP", "TCP_IP-DoS-UDP"),
    "DDoS": ("TCP_IP-DDoS-ICMP", "TCP_IP-DDoS-SYN", "TCP_IP-DDoS-TCP", "TCP_IP-DDoS-UDP"),
    "Spoofing": ("ARP_Spoofing",),
    "Recon": ("Recon-OS_Scan", "Recon-Ping_Sweep", "Recon-Port_Scan", "Recon-VulScan"),
}
GENIS_FAMILIES = {  # in the order in which the attacks were captured
    "Brute force": ("bruteforce-ftp", "bruteforce-smb", "bruteforce-ssh"),
    "Slow DoS": ("dos-slowloris",),
    "Packet floods": ("dos-icmp", "dos-pushack", "dos-udp"),
    "HTTP flood": ("dos-hulk",),
}
IOT_BENIGN = ("BenignTraffic", "BenignTraffic1", "BenignTraffic2", "BenignTraffic3")
TASK_NAMES = {
    "nsl": ["DoS", "Probe", "R2L", "U2R"],
    "unsw": ["Generic", "Expl.+DoS", "Fuzz.+Recon", "Rare"],
    "cic": ["Brute force", "Web attack", "Botnet", "DDoS"],
    "ton": ["DoS+DDoS", "Scan+MITM", "Inj.+Pwd+XSS", "Backd.+Ransom"],
    "cic18": ["Brute force", "DDoS", "Web attack", "Botnet"],
    "iot": list(IOT_FAMILIES),
    "iomt": list(IOMT_FAMILIES),
    "genis": list(GENIS_FAMILIES),
}
LONG = {"iot33": "iot", "iomt18": "iomt"}  # the same data with one attack type per task
TASK_NAMES["iot33"] = [f"type {t + 1}" for t in range(33)]
TASK_NAMES["iomt18"] = [f"type {t + 1}" for t in range(18)]
BY_DAY = ("cic", "cic18", "iot", "iot33", "iomt", "iomt18", "genis")  # benign rows belong to a task by capture time, as -1 - task


def _row_hash(X):
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()


def _near_key(X):
    """Hash of X rounded to two significant digits; near-duplicate flows share a key."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 10.0 ** (1 - np.floor(np.log10(np.abs(X))))
    m[~np.isfinite(m)] = 1.0
    return _row_hash(np.round(X * m) / m + 0.0)


def _side(hashes, seed, salt):
    """Deterministic U[0,1) draw per distinct key, so duplicates share a side."""
    mix = hashes ^ np.uint64((seed * 1_000_003 + salt) * 0x9E3779B97F4A7C15 % 2**64)
    mix = (mix ^ (mix >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mix = (mix ^ (mix >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((mix ^ (mix >> np.uint64(31))) >> np.uint64(11)).astype(np.float64) / 2**53


def _raw_nsl():
    tr = pd.read_csv(resolve_data_file("nsl_kdd/KDDTrain+.txt"), header=None)
    te = pd.read_csv(resolve_data_file("nsl_kdd/KDDTest+.txt"), header=None)
    num = [c for c in range(41) if c not in (1, 2, 3)]
    protos, flags = sorted(tr[1].unique()), sorted(tr[3].unique())

    def feat(df):
        return np.hstack(
            [df[num].to_numpy(float)]
            + [(df[1] == p).to_numpy(float)[:, None] for p in protos]
            + [(df[3] == f).to_numpy(float)[:, None] for f in flags]
        )

    fam = {a: t for t, s in enumerate((DOS_ATTACKS, PROBE_ATTACKS, R2L_ATTACKS, U2R_ATTACKS)) for a in s}
    fam["normal"] = -1
    f_tr, f_te = (d[41].astype(str).str.strip().map(fam) for d in (tr, te))
    if f_tr.isna().any() or f_te.isna().any():
        raise ValueError("Unmapped NSL-KDD attack label")
    group = np.where(f_tr < 0, tr[2], tr[41])
    return feat(tr), f_tr.to_numpy(int), group.astype("U40"), feat(te), f_te.to_numpy(int)


def _raw_unsw():
    fam = {a: t for t, s in enumerate(UNSW_FAMILIES) for a in s}
    fam["Normal"] = -1

    def part(name):
        df = pd.read_csv(resolve_data_file(f"unsw_nb15/{name}"), encoding="utf-8-sig")
        cat = df["attack_cat"].astype(str).str.strip()
        y = cat.map(fam)
        if y.isna().any():
            raise ValueError("Unmapped UNSW-NB15 attack label")
        g = df["proto"].astype(str) + "/" + df["service"].astype(str) + "/" + df["state"].astype(str)
        X = df.drop(columns=["id", "label", "attack_cat"]).select_dtypes(include=[np.number])
        return X, y.to_numpy(int), np.where(y < 0, g, cat + "/" + g).astype("U40")

    Xtr, ytr, gtr = part("UNSW_NB15_training-set.csv")
    Xte, yte, _ = part("UNSW_NB15_testing-set.csv")
    return Xtr.to_numpy(float), ytr, gtr, Xte[Xtr.columns].to_numpy(float), yte


def _raw_days(files, folder, port, fwd, pool=None):
    """One task per CICFlowMeter day. Benign rows remember their day as -1 - day."""
    Xs, fs, gs, cols = [], [], [], None
    for t, fn in enumerate(files):
        df = pd.read_csv(resolve_data_file(f"{folder}/{fn}"), low_memory=False, encoding="latin1")
        df.columns = [c.strip() for c in df.columns]
        label = df.pop("Label").astype(str).str.strip()
        df = df.drop(columns=["Timestamp", "Flow ID", "Src IP", "Src Port", "Dst IP"], errors="ignore")
        df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        label = label[df.index]
        if pool and len(df) > pool:  # keep the cache small; at least 500 attacks if the day has them
            rng, atk = np.random.default_rng(t), (label.str.upper() != "BENIGN").to_numpy()
            a, b = np.where(atk)[0], np.where(~atk)[0]
            na = min(len(a), max(500, round(len(a) * pool / len(df))))
            keep = np.concatenate([rng.choice(a, na, False), rng.choice(b, pool - na, False)])
            df, label = df.iloc[keep], label.iloc[keep]
        cols = cols or list(df.columns)
        p = df[port].to_numpy(int)
        p = np.where(p < 1024, p.astype(str), np.char.add("hi", (p // 4096).astype(str)))
        n = df[fwd].clip(upper=8).astype(int).astype(str).to_numpy(str)
        atk = (label.str.upper() != "BENIGN").to_numpy()
        Xs.append(df[cols].to_numpy(float))
        fs.append(np.where(atk, t, -1 - t))
        gs.append(np.where(atk, np.char.add(np.char.add(label.to_numpy(str), "/"), n), p).astype("U40"))
    return np.vstack(Xs), np.concatenate(fs), np.concatenate(gs)


def _raw_cic():
    return _raw_days(CIC_FILES, "cicids2017", "Destination Port", "Total Fwd Packets")


def _raw_cic18():
    return _raw_days(CIC18_FILES, "cicids2018", "Dst Port", "Tot Fwd Pkts", pool=150_000)


def _raw_ton():
    df = pd.read_csv(resolve_data_file("toniot/train_test_network.csv"), low_memory=False)
    fam = {a: t for t, s in enumerate(TON_FAMILIES) for a in s}
    fam["normal"] = -1
    f = df["type"].map(fam)
    if f.isna().any():
        raise ValueError("Unmapped TON_IoT attack label")
    num = df.drop(columns=["src_port", "dst_port", "label"]).select_dtypes(include=[np.number])
    hot = pd.get_dummies(df[["proto", "conn_state"]].assign(
        service=df["service"].where(df["service"].isin(["-", "dns", "http", "ftp", "ssl"]), "other")))
    g = df["service"].astype(str) + "/" + df["conn_state"].astype(str)
    return (np.hstack([num.to_numpy(float), hot.to_numpy(float)]), f.to_numpy(int),
            np.where(f < 0, g, df["type"].astype(str) + "/" + g).astype("U40"))


def _stack8(col):
    """Eight-bin payload histograms. They are missing only for lone TCP packets without payload: all zeros."""
    return np.stack([np.zeros(8) if v is None else np.asarray(v, float) for v in col])


def _iot_read(name, pool=None, seed=0):
    """Flow statistics of one capture. No address, port, name or time is used as a feature."""
    import pyarrow.parquet as pq

    hist = ["sphistsize", "sphistipt", "dphistsize", "dphistipt"]
    num = ["packets", "packets_rev", "bytes", "bytes_rev", "duration"]
    pf, rng = pq.ParquetFile(resolve_data_file(f"ciciot2023/{iot_file(name)}")), np.random.default_rng(seed)
    n = pf.metadata.num_row_groups
    groups = np.unique(np.linspace(0, n - 1, min(n, 10)).astype(int))  # evenly spaced over the capture
    parts = []
    for g in groups:
        tab = pf.read_row_group(int(g), columns=num + hist + ["protocol", "tcp_flags", "tcp_flags_rev", "dst_port", "ts_start"])
        if pool:
            k = min(len(tab), int(np.ceil(pool / len(groups))))
            tab = tab.take(np.sort(rng.choice(len(tab), k, False)))
        df = tab.to_pandas()
        bits = [((df[c].to_numpy(int)[:, None] >> np.arange(8)) & 1) for c in ("tcp_flags", "tcp_flags_rev")]
        proto = df["protocol"].to_numpy(int)[:, None] == np.array([1, 2, 6, 17])
        parts.append((np.hstack([df[num].to_numpy(float), proto, *bits, *(_stack8(df[h]) for h in hist)]).astype(float),
                      df["dst_port"].to_numpy(int), df["ts_start"].to_numpy(float)))
    return tuple(np.concatenate(p) for p in zip(*parts))


def _raw_iot(pool=10_000):
    """CICIoT2023: at most ``pool`` flows per attack type; all benign flows, in time order."""
    Xs, fs, gs = [], [], []
    for t, names in enumerate(IOT_FAMILIES.values()):
        for i, a in enumerate(names):
            X = _iot_read(a, pool, seed=100 * t + i)[0]
            Xs.append(X)
            fs.append(np.full(len(X), t))
            gs.append(np.full(len(X), a, dtype="U40"))
    X, port, ts = (np.concatenate(p) for p in zip(*(_iot_read(b) for b in IOT_BENIGN)))
    task = np.empty(len(X), int)
    for t, rows in enumerate(np.array_split(np.argsort(ts, kind="stable"), len(IOT_FAMILIES))):
        task[rows] = t
    Xs.append(X)
    fs.append(-1 - task)
    gs.append(np.where(port < 1024, port.astype(str), np.char.add("hi", (port // 4096).astype(str))).astype("U40"))
    return np.vstack(Xs), np.concatenate(fs), np.concatenate(gs)


def _raw_iomt(pool=10_000):
    """CICIoMT2024 as CICFlowMeter flows: at most ``pool`` flows per attack type; all benign flows, in time order.
    Addresses, ports and times are not used as features."""
    def read(name, seed=0, cap=None):
        df = pd.read_csv(resolve_data_file(f"ciciomt2024/{name}.csv"), low_memory=False)
        if cap and len(df) > cap:
            df = df.iloc[np.sort(np.random.default_rng(seed).choice(len(df), cap, False))]
        port, ts = df["Dst Port"].to_numpy(int), pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p").astype("int64").to_numpy()
        proto = df["Protocol"].to_numpy(int)[:, None] == np.array([1, 6, 17])
        X = df.drop(columns=["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp", "Label"])
        X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        return np.hstack([X, proto.astype(float)]), port, ts

    Xs, fs, gs = [], [], []
    for t, names in enumerate(IOMT_FAMILIES.values()):
        for i, a in enumerate(names):
            X = read(a, 100 * t + i, pool)[0]
            Xs.append(X)
            fs.append(np.full(len(X), t))
            gs.append(np.full(len(X), a, dtype="U40"))
    X, port, ts = read("Benign")
    task = np.empty(len(X), int)
    for t, rows in enumerate(np.array_split(np.argsort(ts, kind="stable"), len(IOMT_FAMILIES))):
        task[rows] = t
    Xs.append(X)
    fs.append(-1 - task)
    gs.append(np.where(port < 1024, port.astype(str), np.char.add("hi", (port // 4096).astype(str))).astype("U40"))
    return np.vstack(Xs), np.concatenate(fs), np.concatenate(gs)


def _raw_genis(pool=10_000):
    """GeNIS, flows of at most ten seconds: at most ``pool`` flows per attack type; all benign flows, in time order.
    Addresses, ports, times, TTLs, sequence numbers and counts over neighbouring flows are not used as features."""
    num = ["Dur", "RunTime", "Mean", "StdDev", "Sum", "Min", "Max", "TotPkts", "SrcPkts", "DstPkts", "TotBytes", "SrcBytes", "DstBytes",
           "TotAppByte", "SAppBytes", "DAppBytes", "PCRatio", "Load", "SrcLoad", "DstLoad", "Loss", "SrcLoss", "DstLoss", "pLoss", "Retrans",
           "SrcRetra", "DstRetra", "pRetran", "SrcGap", "DstGap", "Rate", "SrcRate", "DstRate", "SIntPkt", "SIntPktMin", "SIntPktMax", "DIntPkt",
           "DIntPktMin", "DIntPktMax", "SrcJitter", "DstJitter", "SrcWin", "DstWin", "TcpRtt", "SynAck", "AckDat", "sMeanPktSz", "dMeanPktSz",
           "sMaxPktSz", "dMaxPktSz", "sMinPktSz", "dMinPktSz"]
    states = ("CON", "INT", "REQ", "ACC", "RST", "FIN", "ECO", "ECR", "URP")

    def read(name, seed=0, cap=None):
        df = pd.read_csv(resolve_data_file(f"genis/{name}.csv"), usecols=[*num, "Proto", "State", "Dport", "StartTime"], low_memory=False)
        if cap and len(df) > cap:
            df = df.iloc[np.sort(np.random.default_rng(seed).choice(len(df), cap, False))]
        hot = [df["Proto"].to_numpy(str)[:, None] == np.array(["tcp", "udp", "icmp", "arp"]), df["State"].to_numpy(str)[:, None] == np.array(states)]
        X = df[num].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        port = pd.to_numeric(df["Dport"], errors="coerce").fillna(-1).to_numpy(int)
        return np.hstack([X, *(h.astype(float) for h in hot)]), port, df["StartTime"].to_numpy(float)

    Xs, fs, gs = [], [], []
    for t, names in enumerate(GENIS_FAMILIES.values()):
        for i, a in enumerate(names):
            X = read(f"attack-{a}", 100 * t + i, pool)[0]
            Xs.append(X)
            fs.append(np.full(len(X), t))
            n = np.minimum(X[:, num.index("TotPkts")], 8).astype(int).astype(str)  # some families have one type only
            gs.append(np.char.add(a + "/", n).astype("U40"))
    X, port, ts = (np.concatenate(p) for p in zip(*(read(f"benign-{b}-activity") for b in ("admin", "background", "user"))))
    task = np.empty(len(X), int)
    for t, rows in enumerate(np.array_split(np.argsort(ts, kind="stable"), len(GENIS_FAMILIES))):
        task[rows] = t
    Xs.append(X)
    fs.append(-1 - task)
    gs.append(np.where(port < 1024, port.astype(str), np.char.add("hi", (port // 4096).astype(str))).astype("U40"))
    return np.vstack(Xs), np.concatenate(fs), np.concatenate(gs)


def _cached(name, fn):
    root = Path(os.environ.get("AFB_NSLA_DATA_DIR") or Path(__file__).resolve().parent.parent / "data")
    path = root / "cache" / f"{name}_v2.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{name}.{os.getpid()}.npz")
        np.savez(tmp, **{f"a{i}": a for i, a in enumerate(fn())})
        os.replace(tmp, path)
    with np.load(path) as z:
        return [z[f"a{i}"] for i in range(len(z.files))]


RAW = {"nsl": _raw_nsl, "unsw": _raw_unsw, "cic": _raw_cic, "cic18": _raw_cic18, "ton": _raw_ton, "iot": _raw_iot,
       "iomt": _raw_iomt, "genis": _raw_genis}


def _subsample(rng, idx, f, cap):
    if len(idx) <= cap:
        return idx
    a, b = idx[f[idx] >= 0], idx[f[idx] < 0]
    na = max(1, round(len(a) * cap / len(idx)))
    return np.concatenate([rng.choice(a, na, False), rng.choice(b, cap - na, False)])


def _split_tasks(name, seed, rng, cap):
    """Training/test pools: ``(X, f, group, train_idx)`` and ``(X_test, f_test, test_idx)``.

    The streams in LONG have one task per attack type, in random order. If benign flows belong to a period,
    the types of a category share the benign traffic of its period evenly.
    """
    raw = LONG.get(name, name)
    data = _cached(raw, RAW[raw])
    if raw != name:
        X, f, g = data
        types = rng.permutation(np.unique(g[f >= 0]))
        new = {k: t for t, k in enumerate(types)}
        category = np.array([f[g == k].max() for k in types])
        f = np.array([new.get(k, -1) for k in g]) * (f >= 0) + f * (f < 0)
        for c in range(len(TASK_NAMES[raw])):
            rows = rng.permutation(np.where(f == -1 - c)[0])
            for t, part in zip(np.where(category == c)[0], np.array_split(rows, (category == c).sum())):
                f[part] = -101 - t
        data = X, np.where(f <= -101, f + 100, f), g
    if len(data) == 5:  # official test partition
        X, f, g, Xte, fte = data
    else:
        (X, f, g), u = data, _side(_near_key(data[0]), seed, 1)
        Xte, fte = X, f

    n_tasks = len(TASK_NAMES[name])

    def tasks_of(f, rows):
        if name in BY_DAY:
            day = np.where(f >= 0, f, -1 - f)
            return [_subsample(rng, rows[day[rows] == t], f, cap) for t in range(n_tasks)]
        ben = np.array_split(rng.permutation(rows[f[rows] < 0]), n_tasks)
        return [np.concatenate([ben[t], rows[f[rows] == t]]) for t in range(n_tasks)]

    everything = tasks_of(f, np.arange(len(f)))
    if len(data) == 5:
        return (X, f, g, everything), (Xte, fte, tasks_of(fte, np.arange(len(fte))))
    return (X, f, g, [i[u[i] < 0.8] for i in everything]), (X, f, [i[u[i] >= 0.8] for i in everything])


def _normalise(X0):
    skew = np.abs(X0).max(axis=0) > 100.0

    def squash(Z):
        Z = Z.copy()
        Z[:, skew] = np.log1p(np.maximum(0.0, Z[:, skew]))
        return Z

    Z0 = squash(X0)
    mu, sd = Z0.mean(axis=0), np.maximum(Z0.std(axis=0), 1e-6)
    return lambda Z: np.clip((squash(Z) - mu) / sd, -10, 10).astype(np.float32)


def load_stream(name, seed=0, cic_cap=120_000, drop_test_duplicates=False):
    """``[{'train', 'test'} -> (X, y)]`` per task, and the input dimension."""
    rng = np.random.default_rng([seed, 11])
    (X, f, _, tr), (Xte, fte, te) = _split_tasks(name, seed, rng, cic_cap)
    if drop_test_duplicates:
        seen = np.unique(_row_hash(X[np.concatenate(tr)]))
        te = [i[~np.isin(_row_hash(Xte[i]), seen)] for i in te]
    norm = _normalise(X[tr[0]])
    tasks = []
    for a, b in zip(tr, te):
        a, b = rng.permutation(a), rng.permutation(b)
        tasks.append({"train": (norm(X[a]), (f[a] >= 0).astype(np.int64)),
                      "test": (norm(Xte[b]), (fte[b] >= 0).astype(np.int64))})
    return tasks, X.shape[1]


def load_tuning_stream(name, seed=1000, val_frac=0.15, cap=60_000, shift_cap=12_000):
    """``{'train', 'val', 'shift'}`` per task, built from training rows only.

    About a third of the attack types and benign services are withheld from training (never
    the most common one). They form 'shift'; 'val' is an ordinary duplicate-aware split.
    """
    rng = np.random.default_rng([seed, 77])
    (X, f, g, tr), _ = _split_tasks(name, seed, rng, cap)
    held = np.zeros(len(X), bool)
    ben_groups = None
    for rows in tr:
        for attack in (False, True):
            r = rows[(f[rows] >= 0) == attack]
            names, n = np.unique(g[r], return_counts=True)
            rest = names[np.argsort(-n)][1:]
            pick = rest[rng.random(len(rest)) < 1 / 3]
            if attack and len(rest) and not len(pick):
                pick = rng.choice(rest, 1)
            if not attack:  # the same benign services are withheld from every task
                ben_groups = pick if ben_groups is None else ben_groups
                pick = ben_groups
            held[r[np.isin(g[r], pick)]] = True
    is_val = _side(_near_key(X), seed, 2) < val_frac
    split = []
    for rows in tr:
        rows = rng.permutation(rows)
        h, v = held[rows], is_val[rows]
        split.append({"train": rows[~h & ~v], "val": rows[~h & v], "shift": rows[h][:shift_cap]})
    norm = _normalise(X[split[0]["train"]])
    return [{k: (norm(X[i]), (f[i] >= 0).astype(np.int64)) for k, i in s.items()} for s in split], X.shape[1]
