"""HPWREN FIgLib'in tutuşma ÖNCESİ karelerinden dumansız (negatif) örnek indirir.

Dosya adı: <epoch>_<ofset sn>.jpg; ofset, dumanın ilk göründüğü ana göredir. Yalnızca ofseti
-min_before saniyeden küçük kareler alınır. Veri: HPWREN, University of California San Diego
(CC BY-NC 4.0); atıf: Dewangan vd. (2022), Remote Sensing 14(4), 1007.

    python -m src.fetch_figlib_neg
"""
import argparse
import csv
import random
import re
import urllib.request
from pathlib import Path
from urllib.parse import quote, unquote, urljoin

BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/"
FRAME = re.compile(r"(\d{9,11})_(-\d{5})\.jpg$")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def links(url):
    html = get(url).decode("utf-8", "replace")
    return [unquote(h) for h in re.findall(r'href="?([^"\s>]+)', html, flags=re.I)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/figlib_neg")
    ap.add_argument("--sequences", type=int, default=150)
    ap.add_argument("--per_seq", type=int, default=5)
    ap.add_argument("--min_before", type=int, default=600, help="tutuşmadan en az bu kadar saniye önce")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Yalnız renkli kamera sekansları (AFM görüntüleriyle aynı tür)
    seqs = sorted({m.group(1) for h in links(BASE + "index.html")
                   if (m := re.search(r"(?:^|/)(\d{8}[^/]*mobo-c)(?:/|$)", h))})
    if not seqs:
        raise SystemExit("Sekans listesi okunamadı")
    rng = random.Random(args.seed)
    rng.shuffle(seqs)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows, used = [], 0
    for seq in seqs:
        if used == args.sequences:
            break
        folder = urljoin(BASE, quote(seq) + "/")
        try:
            names = sorted({h.split("/")[-1] for h in links(folder + "index.html")})
            pre = [n for n in names if (m := FRAME.search(n)) and int(m.group(2)) <= -args.min_before]
            if len(pre) < args.per_seq:
                continue
            for n in sorted(rng.sample(pre, args.per_seq)):
                dest = out / "images" / f"{seq}__{n}"
                if not dest.exists():
                    dest.write_bytes(get(folder + quote(n)))
                rows.append({"file": dest.name, "sequence": seq, "offset_s": int(FRAME.search(n).group(2)),
                             "url": folder + quote(n)})
        except OSError as e:
            print("atlandı:", seq, e)
            continue
        used += 1
        if used % 10 == 0:
            print(f"{used}/{args.sequences} sekans", flush=True)

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "sequence", "offset_s", "url"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} görüntü, {used} sekans -> {out}")


if __name__ == "__main__":
    main()
