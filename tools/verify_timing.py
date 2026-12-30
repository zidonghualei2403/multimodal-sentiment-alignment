"""Check public aggregate tables and their recorded uncertainty, using the standard library.

No model or private inputs are loaded. A stored standard error is not a
replacement for a new bootstrap on independent source videos.
"""

from pathlib import Path
from statistics import mean, NormalDist
from functools import lru_cache
from math import isclose
import csv
import hashlib

ROOT = Path(__file__).resolve().parents[1] / "results" / "timing"
DATASETS = ("mosi", "mosei")
FIELDS = ("mae", "corr", "acc2", "f1", "acc7")


@lru_cache(None)
def table(stem):
    with (ROOT / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(stem, **keys):
    return [r for r in table(stem) if all(r[k] == str(v) for k, v in keys.items())]


def one(stem, **keys):
    rows = select(stem, **keys)
    if len(rows) != 1:
        raise ValueError((stem, keys, len(rows)))
    return rows[0]


def check(a, b, tol=1e-10):
    if not isclose(float(a), float(b), abs_tol=tol, rel_tol=0):
        raise ValueError((a, b, tol))


def checksum():
    m = ROOT / "SHA256SUMS"
    entries = {}
    for line in m.read_text("ascii").splitlines():
        h, rel = line.split("  ", 1)
        f = (ROOT / rel).resolve()
        if not f.is_relative_to(ROOT.resolve()) or f.suffix != ".csv" or rel in entries:
            raise ValueError(rel)
        # EOL normalization lets Git checkouts with CRLF use the same manifest.
        if hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h:
            raise ValueError(rel)
        entries[rel] = h
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.csv")}
    if set(entries) != actual:
        raise ValueError(set(entries) ^ actual)
    print(f"{len(actual)} aggregate files verified.")


def check_interval(r, key="estimate", critical=None):
    k = (
        critical
        if critical is not None
        else NormalDist().inv_cdf(1 - 0.025 / int(r["family"]))
    )
    mu, se = float(r[key]), float(r["se"])
    if se < 0:
        raise ValueError("negative standard error")
    check(mu - k * se, r["lo" if "lo" in r else "lower"])
    check(mu + k * se, r["hi" if "hi" in r else "upper"])


def probes():
    for mode in ["input", "branch"]:
        positive = 0
        for i in range(1, 8):
            q = select("probes/native_confusion", job=i, path=mode, ranker="fixed")
            if len(q) != 9:
                raise ValueError((i, mode))
            m = {(int(r["audio"]), int(r["visual"])): float(r["fraction"]) for r in q}
            for a in range(3):
                check(sum(m[a, t] for t in range(3)), 1)
            bal = mean(m[t, t] for t in range(3))
            fixed = m[0, 0]
            s = one("probes/native_summary", job=i, path=mode)
            check(bal, s["balanced_top1"])
            check(fixed, s["top1"])
            row = one("probes/native_probes", job=i, path=mode, contrast="shortcut_gap")
            check(fixed - bal, row["estimate"])
            check(int(row["family"]), 70)
            positive += float(row["lower"]) > 0
        check(positive, 4 if mode == "input" else 6)
        print(f"{mode}: {positive}/7 adjusted intervals for the drop are positive.")
    for r in table("probes/native_probes"):
        check_interval(r)
    a = one("probes/same_batch", mode="original", probe="fixed")
    b = one("probes/same_batch", mode="matched", probe="fixed")
    check(a["constant"], 4534)
    check(b["constant"], 4532)
    d = one("probes/same_secondary", key="fixed_substitution")
    check(float(a["fixed"]) - float(b["fixed"]), d["estimate"])
    check_interval(d)
    print(
        "Fixed probe, original speech origin: %.2f%% before, %.2f%% after the anchor-matched replacement."
        % (100 * float(a["fixed"]), 100 * float(b["fixed"]))
    )
    s = table("probes/switch_matrix")
    check(sum(int(r["count"]) for r in s), 4537)
    check(
        sum((int(r["original"]) - int(r["after"])) * int(r["count"]) for r in s) / 4537,
        one("probes/same_cohort", key="relative_drop")["estimate"],
    )


def full_pairing(ds):
    fits = select("pairing/replicate_metrics", dataset=ds)
    check(len(fits), 18)
    main = {k: mean(float(r[k]) for r in fits) for k in FIELDS}
    for r in fits:
        t = one("pairing/own_fits", dataset=ds, seed=r["seed"], init=r["init"])
        for a, b in zip(
            ["post_B", "post_R", "post_Rlip"], ["balanced", "relative", "replace_lip"]
        ):
            check(r[a], t[b])
    full = one("pairing/title_metrics", dataset=ds, method="full_true")
    acoustic = one("pairing/title_metrics", dataset=ds, method="full_audio")
    check(full["mae"], main["mae"])
    check(full["acc7"], main["acc7"])
    dlip = float(acoustic["mae"]) - main["mae"]
    check(dlip, one("pairing/title_intervals", dataset=ds, key="lip")["estimate"])
    for t in select("pairing/all_baselines", dataset=ds, model="392"):
        check(t["mae"], main["mae"])
        check(float(t["base_mae"]) - main["mae"], t["gain"])
    for k in ["all_baselines", "title_intervals"]:
        for r in select("pairing/" + k, dataset=ds):
            check_interval(r, "gain" if k == "all_baselines" else "estimate")
    for r in select("pairing/retrain_primary", dataset=ds):
        check_interval(r, critical=float(r["maxq"]))
    g = one("pairing/geometry_equivalence", dataset=ds)
    count = int(g["observations"])
    check(count, int(g["utterances"]) * 18 * 64)
    check(int(g["n_same_side"]) / count, g["same_side"])
    check(float(g["balanced"]) - 1.5 * float(g["relative"]), g["deviation"])
    if abs(float(g["deviation"])) > float(g["absolute_deviation"]) + 1e-12:
        raise ValueError("residual bound")
    labels = select("pairing/seven_grade", dataset=ds)
    check(len(labels), 49)
    for grade in range(-3, 4):
        row = select("pairing/seven_grade", dataset=ds, true=grade)
        check(sum(int(r["sum"]) for r in row), int(row[0]["denom"]))
        for r in row:
            check(r["rate"], int(r["sum"]) / int(r["denom"]))
    check(
        100
        * sum(int(r["sum"]) for r in labels if r["true"] == r["predicted"])
        / sum(int(r["sum"]) for r in labels),
        main["acc7"],
    )
    print(
        f"{ds}: full pairing MAE {main['mae']:.6f}, disabled minus full {dlip:+.6f}, same side {100 * float(g['same_side']):.2f}%."
    )


def order_weighting(ds):
    scores = select("order/metrics", dataset=ds)
    for r in scores:
        group = select("order/fits", dataset=ds, version=r["version"])
        check(len(group), int(r["fits"]))
        for key in FIELDS:
            check(r[key], mean(float(z[key]) for z in group))
    base = one("order/metrics", dataset=ds, version="chosen")
    pairs = select("order/pairs", dataset=ds)
    check(len(pairs), 20)
    for r in pairs:
        check(int(r["family"]), 40)
        check_interval(r)
        avg = mean(float(r[k]) for k in ("s1", "s11", "s111"))
        check(avg, r["estimate"])
        key = r["key"]
        if key != "same_size":
            ref = one("order/metrics", dataset=ds, version=key)
            col = "mae" if r["cohort"] == "all" else "nonzero"
            check(float(ref[col]) - float(base[col]), avg)
    total = one("order/pairs", dataset=ds, cohort="all", key="both")
    nz = one("order/pairs", dataset=ds, cohort="nonzero", key="both")
    n0 = int(total["n"]) - int(nz["n"])
    delta0 = float(one("order/metrics", dataset=ds, version="both")["zero"]) - float(
        base["zero"]
    )
    check(
        int(total["n"]) * float(total["estimate"]),
        int(nz["n"]) * float(nz["estimate"]) + n0 * delta0,
        1e-8,
    )
    print(
        f"{ds}: order-weighted MAE {float(base['mae']):.6f}, mismatch {float(total['estimate']):+.6f} (nonzero {float(nz['estimate']):+.6f}, exact zero {delta0:+.6f})."
    )


def run():
    checksum()
    probes()
    for ds in DATASETS:
        full_pairing(ds)
        order_weighting(ds)
    print("Public aggregate checks passed. No per-utterance labels or media used.")


if __name__ == "__main__":
    run()
