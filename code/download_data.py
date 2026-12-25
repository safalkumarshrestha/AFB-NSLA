"""Fetch the eight public datasets into data/ (or $AFB_NSLA_DATA_DIR) and verify SHA-256.

    python code/download_data.py            # everything, about 3.2 GB
    python code/download_data.py nsl unsw   # a small subset (names: nsl unsw cic ton cic18 iot iomt genis)

The files come from public mirrors; the checksums pin the exact bytes used in the paper.
"""

import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

GH = "https://raw.githubusercontent.com"
NSL, UNSW = f"{GH}/defcom17/NSL_KDD/master", f"{GH}/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification"
HF = "https://huggingface.co/datasets"
CIC, CIC18 = f"{HF}/c01dsnap/CIC-IDS2017/resolve/main", f"{HF}/c01dsnap/CIC-IDS2018/resolve/main"
# CICIoT2023 as flows, re-extracted from the original captures by a third party; pinned to one revision.
IOT = f"{HF}/Lystea/CICIOT2023-PARQUET/resolve/90bb35d85cc4213b6626e6c1cdc92e9e5bce6648"
IOT_SHA = {
    "DDoS-ACK_Fragmentation": "1a2014579c89ce1a357911ec99f44dba6796923aefb1025980cdf17a64919fc3",
    "DDoS-HTTP_Flood": "22346d230fad22f2b07368509a0c775b54573abb890c3e4fc18cc1ffa820c192",
    "DDoS-ICMP_Flood": "06bef8fb8489dbf7410290696559b7509d2b6187518cab476ed7b205b61472b1",
    "DDoS-ICMP_Fragmentation": "7365b7903c3abd9479a5e64fb0b096017d2c1070206ab01b1f3f99a2216516c3",
    "DDoS-PSHACK_Flood": "fdc3bf325cf33f55bd9b2019268c18da66bd5bd75c4adc4efa502065944bf9c6",
    "DDoS-RSTFINFlood": "1f5c2a9a09f99f80426413f68b7cd901f52b66e556b41f49cd9e053f50cec170",
    "DDoS-SYN_Flood": "15eb9315bc203b1c3fe81d91c34948025a7b34c8bbd6678470c52cd69c6e801a",
    "DDoS-SlowLoris": "e96b7e91be35bf56509c0d79e0fa553a9a13f855b5e6df701a40b1da2adb71aa",
    "DDoS-SynonymousIP_Flood": "8663169559d1c6abb13830aa40076eb266141e21e98280954e466b334bbe9c28",
    "DDoS-TCP_Flood": "7fd3bd8bbb885dcb636b481bbe8c47b92072b23dcd72fad7d945035efc70542c",
    "DDoS-UDP_Flood": "8b532c655fd6de33a2f35d10e8cc2b5695b517361cc72b738895e82250e3eb3d",
    "DDoS-UDP_Fragmentation": "ebc382378b7b26af8702c1724316aff4b9a0b73f1a039c1b2ccdb656a17ecde4",
    "DoS-HTTP_Flood": "185b547f179bcc80c49fa867e8ba83c17783f0f1d19b683140da373274034f7e",
    "DoS-SYN_Flood": "5eb2de1893c29160ebe8824ff4ca0a9c6b8a8aef458fa2deceb389d2340c3ac3",
    "DoS-TCP_Flood": "8ebb7d3f3e4125d421674aa5903d40015078c16bf854d28e4e52baaa89874920",
    "DoS-UDP_Flood": "cb0a563ce188165988914f1624e695af6e50e1deb71b3f914f38442f21bbc77f",
    "Recon-HostDiscovery": "cd07c6f2db1e0455eb0b5e222fa9bef74d789e2b0f710c1d740ccbf68bceb877",
    "Recon-OSScan": "e26818bd028b62534571185cd39efb88beee8d6d19c61497a948ec66674d48ea",
    "Recon-PingSweep": "add2b50eb393b226fdfd46f5d4129c71a4c7612de42962b2eabe8697da2a94e8",
    "Recon-PortScan": "da203b9c85cf977796d384858698fd42d77f54249e85f6294dc71845ad437544",
    "VulnerabilityScan": "1a67a03f4bc27d1b6a419a4652345210a3769079a6d9ab052f5010a7c1fea368",
    "Backdoor_Malware": "3534c5ab934a7bbf15a3c602406917435be2bbb5b878329598c648ae52a05fc6",
    "BrowserHijacking": "332b5458dad31578c70dce5400d945662186dd421d819635ae75f9a592a670ea",
    "CommandInjection": "dc6f9e38e9ad7952d84835ac61b7560edb0b05b1ed0a782b06ac7f7046e9b3f0",
    "SqlInjection": "1910ff798e34f917dee264cb1438ad2d0d75294ffb26d05c73dc4e357a924d93",
    "Uploading_Attack": "60ae23539f798ff0ce67ba5ae08bf2007cfb7f5f2a5bfe032eb402ebba3dd104",
    "XSS": "80dacb710e501f304d1d429489c39b7e627cb01fb35c79110167d2164c49461a",
    "DictionaryBruteForce": "b1d2da487c66145b4c375172ecf9c82ee357f3b74ea82491eb996d98b19077d5",
    "DNS_Spoofing": "43c230d10851e0cca311f6b3edb4c6d35b49e9a61908e69d2e0b91a0fdbc3685",
    "MITM-ArpSpoofing": "74f4579cc1b060c4114773786881d9417beba7723bb3e6a15ba11aafc0db87be",
    "Mirai-greeth_flood": "bf43e6fceddfaf7563c85b57449ee3a387647e1898f9ea64cd05fbca4daef18b",
    "Mirai-greip_flood": "a6024bdae1d8f8724f284ec42afbd53b847dbcd8f3083512cfc63ec41720034d",
    "Mirai-udpplain": "fcfabfbb374890093bb819c11d83261846acb154c986f383c1fb180030ba8f9d",
    "BenignTraffic": "c773d9720a95eb64d778fc6fc6585e20e104fa33d4ec77ae1671e8ba326afa67",
    "BenignTraffic1": "0cdd42a682ade6e4191654c973bc013075cc3212a1db9b50fedb7ee17e7718fe",
    "BenignTraffic2": "2de346b765eb34e526f3110e2e068c7ce2a5266cb36d14e35e292fd93d857167",
    "BenignTraffic3": "832dbbd0c9c9c7b4eab6d66459997cbedb758d2c367871d076df32bd10826534",
}


# CICIoMT2024 as CICFlowMeter flows, extracted from the original captures by a third party; pinned to one revision.
# The files of the floods have up to 3 GB, so SLICES pieces of 1 MB are taken at even distances from each attack type.
IOMT = f"{HF}/somnath0100/CICIoMT2024Small/resolve/de8fee5b7550b0a2db95659a0a7fb2b75aaab73f/CSVS"
SLICES = 12
IOMT_PARTS = {  # attack type: number of files (0: one file without a number)
    "ARP_Spoofing": 0, "Benign": 0, "MQTT-DDoS-Connect_Flood": 0, "MQTT-DDoS-Publish_Flood": 0, "MQTT-DoS-Connect_Flood": 0,
    "MQTT-DoS-Publish_Flood": 0, "MQTT-Malformed_Data": 0, "Recon-OS_Scan": 0, "Recon-Ping_Sweep": 0, "Recon-Port_Scan": 0, "Recon-VulScan": 0,
    "TCP_IP-DDoS-ICMP": 8, "TCP_IP-DDoS-SYN": 4, "TCP_IP-DDoS-TCP": 4, "TCP_IP-DDoS-UDP": 8,
    "TCP_IP-DoS-ICMP": 4, "TCP_IP-DoS-SYN": 4, "TCP_IP-DoS-TCP": 4, "TCP_IP-DoS-UDP": 4,
}
# GeNIS comes as one archive (Zenodo 14919237); the flows of at most ten seconds are unpacked from it.
IOMT_SHA = {
    "ARP_Spoofing": "aeed0f9c0ffbc13884eb2898197c7395bd0e24a6a01bcf16e8138cec68f8a738",
    "Benign": "8cd3033dc71be8f398dcf263b67394c57d3d457ca0a79bfa21bf0c83b17d8892",
    "MQTT-DDoS-Connect_Flood": "1ffcd943370643139270fcad1549f911cd094fb6f2fbba6fc631dda84b4e8888",
    "MQTT-DDoS-Publish_Flood": "a85a8a57aad0f18c5f7261083c56ffefed989a2a67a755a5cc270e3ff7d7599f",
    "MQTT-DoS-Connect_Flood": "9d3e6d3bd15a8949a177eefde6a4abd3d898797896db475611286f817f49a2c6",
    "MQTT-DoS-Publish_Flood": "21c0bcf02528ef9b5294edd37ceb0cfec95fa1a694e293748021d8408da11962",
    "MQTT-Malformed_Data": "e6f79630fda596e319aa7ad71a6083dc203f587ad4ae8c1b5f4daf0814edcada",
    "Recon-OS_Scan": "391182422923f87f281d53745696cef71ac1ff03b2222b978b56c0e3860ad1fe",
    "Recon-Ping_Sweep": "c7e07a6b204f830e8871331ebc670341e70f99a44241b13108dc0f1080954215",
    "Recon-Port_Scan": "3bfbc9ed4d153aeaee825e9d9222ae89e8318e3c5111e209437645e09b7a6b2a",
    "Recon-VulScan": "5844291fc68a9cc2321683bc560bf0b4dc4c9645564b123bfb51597be9fa5eba",
    "TCP_IP-DDoS-ICMP": "672fe3f08ae6abe6cfe111c79ff8179f0dd0fe4500b54fbb1fb5ac14ac083396",
    "TCP_IP-DDoS-SYN": "bccabfd6ca6d8dbdbb8046db7792b7161435a46b02ecc9a721dc1888a610b7cf",
    "TCP_IP-DDoS-TCP": "af708a70f1ff04d2b751fcec412373dfc99370589445bd3775e9a85da7eff210",
    "TCP_IP-DDoS-UDP": "ad98526e84b6d35d3f29e19c9c09c28f75243497033bb4f6897b71fbf8796816",
    "TCP_IP-DoS-ICMP": "26151a12093639904af1f559667fe6b7d74ed41beef0d763dd4731677289aa2f",
    "TCP_IP-DoS-SYN": "13b68c4fb2795587e24cf94a7c7450468782089b112e913fe6b0df6c232d3910",
    "TCP_IP-DoS-TCP": "6e8fe576a609383b4d84799738e7fd8471bfca9646c7ca4330d12cdaae383406",
    "TCP_IP-DoS-UDP": "5ac98802c51433e1d96d9b0d11a58adb15b42085ddc437ffb5d2f13cbb0af620",
}
GENIS = "https://zenodo.org/api/records/14919237/files/2-flows.zip/content"
GENIS_PARTS = [f"attack-{a}" for a in ("bruteforce-ftp", "bruteforce-smb", "bruteforce-ssh", "dos-hulk", "dos-icmp", "dos-pushack",
                                       "dos-slowloris", "dos-udp")] + [f"benign-{b}-activity" for b in ("admin", "background", "user")]


def iot_file(name):
    if name.startswith("BenignTraffic"):
        return f"Benign_Final__{name}.parquet"
    return f"{name}__{name}{ {'DDoS-HTTP_Flood': '-', 'DDoS-ICMP_Flood': '1'}.get(name, '')}.parquet"


FILES = {
    "nsl": [
        ("nsl_kdd/KDDTrain+.txt", f"{NSL}/KDDTrain%2B.txt", "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95"),
        ("nsl_kdd/KDDTest+.txt", f"{NSL}/KDDTest%2B.txt", "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84"),
    ],
    "unsw": [
        ("unsw_nb15/UNSW_NB15_training-set.csv", f"{UNSW}/UNSW_NB15_training-set.csv", "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"),
        ("unsw_nb15/UNSW_NB15_testing-set.csv", f"{UNSW}/UNSW_NB15_testing-set.csv", "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"),
    ],
    "cic": [
        (f"cicids2017/{f}.pcap_ISCX.csv", f"{CIC}/{f}.pcap_ISCX.csv", h)
        for f, h in (
            ("Tuesday-WorkingHours", "52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851"),
            ("Thursday-WorkingHours-Morning-WebAttacks", "d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d"),
            ("Friday-WorkingHours-Morning", "53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000"),
            ("Friday-WorkingHours-Afternoon-DDos", "6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee"),
        )
    ],
    "ton": [
        ("toniot/train_test_network.csv", f"{HF}/codymlewis/TON_IoT_network/resolve/main/train_test_network.csv", "26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974"),
    ],
    "cic18": [
        (f"cicids2018/{f}_TrafficForML_CICFlowMeter.csv", f"{CIC18}/{f}_TrafficForML_CICFlowMeter.csv", h)
        for f, h in (
            ("Wednesday-14-02-2018", "acff8bc61376ee031d80878ee6099e0b1a87a1bd711d8068298421418c9f8147"),
            ("Wednesday-21-02-2018", "a5f4a1c2689e0aa6566c03a58466de9c407c0be0cbd3cc69306544026611be04"),
            ("Friday-23-02-2018", "d0a7f5059d9823b6e9b392b759e306481a3502d190dea7a1b5502ae079ea069b"),
            ("Friday-02-03-2018", "d96f38e7496aba83475031e6fb8c6fdf1abf6aa1b71325a917798f3c7de93de1"),
        )
    ],
    "iot": [(f"ciciot2023/{iot_file(n)}", f"{IOT}/{iot_file(n)}", h) for n, h in IOT_SHA.items()],
    "iomt": [(f"ciciomt2024/{n}.csv", n, h) for n, h in IOMT_SHA.items()],
    "genis": [("genis/2-flows.zip", GENIS, "72033b5e3df6e45cda9a339985194d8232c437c243a5037a62ebeff457489b30")],
}


def fetch_slices(name, dest):
    """One CSV per attack type of CICIoMT2024: whole files if they are small, otherwise even slices without cut rows."""
    n, head, body = IOMT_PARTS[name], None, []
    for part in [f"{name}{i}" for i in range(1, n + 1)] or [name]:
        url = f"{IOMT}/{part}_train.pcap_Flow.csv"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-1048575"}), timeout=60) as r:
            first, size = r.read(), int(r.headers["Content-Range"].split("/")[1])
        k = -(-SLICES // max(1, n))
        if name == "Benign" or size <= k << 20:
            with urllib.request.urlopen(url, timeout=300) as r:
                chunks = [r.read() + b"\n"]
        else:
            chunks = [first]
            for i in range(1, k):
                a = i * (size - (1 << 20)) // (k - 1) if k > 1 else 0
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{a + (1 << 20) - 1}"}), timeout=60) as r:
                    chunks.append(r.read())
        for i, c in enumerate(chunks):
            rows = c.replace(b"\r", b"").split(b"\n")
            if i == 0:
                head = head or rows[0]
            body += [x for x in rows[1:-1] if x]  # the first line is the header or cut, the last one cut or empty
    dest.write_bytes(b"\n".join([head, *body]) + b"\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main(names):
    root = Path(os.environ.get("AFB_NSLA_DATA_DIR") or Path(__file__).resolve().parent.parent / "data")
    for name in names or FILES:
        for rel, url, digest in FILES[name]:
            path = root / rel
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                print("downloading", rel, flush=True)
                tmp = path.with_suffix(".part")
                if name == "iomt":
                    fetch_slices(url, tmp)
                else:
                    urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, path)
            if sha256(path) != digest:
                sys.exit(f"checksum mismatch: {path}")
            print("ok", rel, flush=True)
            if name == "genis":
                with zipfile.ZipFile(path) as z:
                    for part in GENIS_PARTS:
                        (path.parent / f"{part}.csv").write_bytes(z.read(f"2-flows/flows-10-sec/{part}.csv"))


if __name__ == "__main__":
    main(sys.argv[1:])
