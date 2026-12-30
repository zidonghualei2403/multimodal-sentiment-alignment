"""NumPy specification of the order-weighted word input for one grid cell.
Uses fixed parameters fitted externally. See docs/timing.md for shapes.
Rows of C and D are acoustic slots. Columns of C are lip slots. The clock and expression
are never permuted by apply_order. Arrays are for one word. No fitting or task labels.
"""

import numpy as np

PERMS = np.array(
    [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0]], int
)


def scores(C):
    return C[np.arange(3), PERMS].mean(axis=1)


def probability(o, C):
    score = scores(o["D"]) + o["temperature"] * scores(C)
    w = np.exp(score - score.max())
    return w / w.sum()


def encode(short, long):
    mid = (short + long) / 2
    delta = (short - long) / 2
    return np.r_[mid, delta, mid * delta, short * long].astype("f4").astype("f8")


def scale_vector(o, c):
    v = o["v"]
    res = o["Y"] - o["A"]
    z = c / max(1e-12, np.linalg.norm(c))
    cost = scores(z)
    p = probability(o, c)
    link = (v - 1.0 / 3.0) @ z @ res
    agreement = v @ np.diag(z)
    shape = np.r_[cost[0], p[0], agreement, p @ p]
    info = np.r_[z.ravel(), cost, p, link, shape, (v @ res) * agreement]
    assert info.shape == (39,)
    return info, shape


def response(o, c, speech_only=False):
    v = o["v"]
    y = o["Y"][PERMS] - o["A"][None, :, :]
    sal = np.stack([np.roll(v, k) - v.mean() for k in range(3)])
    raw = np.einsum("ki,pid->pkd", sal, y)
    T = raw[:, 0] / np.sqrt((raw**2).mean(1) + 0.01 * o["motion"] ** 2 + 1.0e-10)
    if speech_only:
        return T[0]

    def p(x):
        return probability(o, x)

    pi = 0.25 * (p(c) - p(c[::-1, :]) - p(c[:, ::-1]) + p(c[::-1, ::-1]))
    return T[0] + o["boost"] * (pi @ T)


def feature(scales, cs, speech_only=False):
    return encode(*[response(o, c, speech_only) for o, c in zip(scales, cs)])


def description(scales, cs):
    (z1, t1), (z2, t2) = [scale_vector(o, c) for o, c in zip(scales, cs)]
    delta = feature(scales, cs) - feature(scales, cs, True)
    return np.r_[z1, z2, t2 - t1, delta, np.abs(delta)]


def apply_order(short, long, h, word_multiplier, beta, eta, rms, theta, permutation):
    # If long is missing, the original long input repeats the short one.
    scales = [short, long if long is not None else short]
    if not np.isfinite(rms).all() or np.any(rms <= 0) or not np.isfinite(theta).all():
        raise ValueError("Need finite parameters and positive normalization scales")
    if not np.all(np.isfinite([word_multiplier, beta, eta])):
        raise ValueError("Non-finite gate input")
    cols = np.asarray(permutation, int)
    if (
        cols.shape != (3,)
        or not np.array_equal(permutation, cols)
        or sorted(cols.tolist()) != [0, 1, 2]
        or h not in (0, 1, 2)
    ):
        raise ValueError("Invalid permutation or anchor")

    def c(a):
        return [o["C"][:, a] for o in scales]

    reflect = (2 * h - np.arange(3)) % 3
    # h stays in the original clock; we do not use inverse(permutation)[h].
    flipped = cols[reflect]
    current = c(cols)
    mirror = c(flipped)
    phi = 0.5 * (description(scales, current) - description(scales, mirror))
    out = np.r_[phi, (np.clip(word_multiplier, 0.25, 4.0) - 1.0) * phi].astype("f4")
    assert out.shape == rms.shape == theta.shape == (276,)
    scaled = np.clip(out / rms, -5.0, 5.0) / np.sqrt(276.0)
    gate = float(np.clip(beta * np.tanh(0.5 * (scaled @ theta)), 0.0, 1.0))
    V = feature(scales, current)
    U = feature(scales, mirror)
    m = np.mean([feature(scales, c(a)) for a in PERMS], axis=0)
    G = (V + 0.5 * gate * (U - V)).astype("f4").astype(float)
    Z = (G + (eta - 1.0) * (V - m)).astype("f4")
    return dict(columns=cols, reflected=flipped, V=V, U=U, gate=gate, mean=m, G=G, Z=Z)


def interventions(short, long, h, word_multiplier, beta, eta, rms, theta):
    """Return 28-dimensional word inputs for the frozen order-weighted controls.

    Use the same assignment index across every eligible word and scale in
    a sentence. Average the five mismatch *losses* after prediction.
    """
    states = [
        apply_order(short, long, h, word_multiplier, beta, eta, rms, theta, p)
        for p in PERMS
    ]
    src = states[0]
    v, u = src["V"], src["U"]
    m = src["mean"]
    scales = [short, long if long is not None else short]
    no_match = feature(scales, [s["C"] for s in scales], True)
    reflected = (2 * h - np.arange(3)) % 3
    j = int(np.flatnonzero((PERMS == reflected).all(1))[0])
    out = dict(
        chosen=src["Z"],
        off=no_match.astype("f4"),
        old=src["G"].astype("f4"),
        mean0=np.mean([s["G"] for s in states], 0).astype("f4"),
        noguard=(v + (eta - 1) * (v - m)).astype("f4"),
        anchor=states[j]["Z"],
    )
    for i, alt in enumerate(states[1:], 1):
        out["both" + str(i)] = alt["Z"]
        gated = (v + 0.5 * alt["gate"] * (u - v)).astype("f4").astype(float)
        out["gate" + str(i)] = (gated + (eta - 1.0) * (v - m)).astype("f4")
    return out


def finish_scores(raw, beta, k, eligible, fallback):
    """Apply the shared correction and the score map to [draw,utterance] scores.

    'off' is the historical joint-off condition. Its input omits explicit
    matching AND its score omits the shared correction. The reported
    order-weighted benchmarks contain no matching-off, correction-on row.
    """
    from .frozen import rate_map

    z = np.asarray(raw["off"], float)
    b = np.asarray(beta, float)
    ok = np.asarray(eligible, bool)
    missing = np.asarray(fallback, bool)
    if z.ndim != 2 or any(q.shape != (z.shape[1],) for q in (b, ok, missing)):
        raise ValueError("Require scalar coefficients and masks per utterance")
    if np.any(ok & missing) or not np.isfinite(b).all() or k <= 0:
        raise ValueError("Inconsistent fallback, coefficient or calibration")
    if any(np.shape(v) != z.shape or not np.isfinite(v).all() for v in raw.values()):
        raise ValueError("All score arrays must have the same shape and be finite")
    c = np.where(ok, b * (np.asarray(raw["template"]) - z), 0.0)
    out = {}
    for name, arr in raw.items():
        if name == "template":
            continue
        x = z if name == "off" else np.asarray(arr) - c
        out[name] = np.where(missing, z, rate_map(x, k))
    return out
