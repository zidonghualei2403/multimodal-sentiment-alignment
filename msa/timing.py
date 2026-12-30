"""Minimal executable reference for the three checks. NumPy only. No encoded recordings required.
Input h has shape (utterances,3,3,hidden_dim). Axis 1 is audio, axis 2 is visual.
Each row has three alternative visual positions. The imposed answer is the row's own index.
"""

import numpy as np
import hashlib

idx = np.arange(3)
offset = (idx[None, :] - idx[:, None]) % 3


def plan(uid, pairs, n_audio, n_visual, k=1, level="word", vtime=None):
    """Pass valid (audio, visual) indices in time order. The UID seeds a local RNG."""
    if k < 1 or k % 2 != 1 or level not in ("word", "timestamp", "ordinal"):
        raise ValueError("kernel/level")
    if level == "timestamp" and vtime is None:
        raise ValueError("clock")
    seed = int.from_bytes(
        hashlib.blake2b(("17501:" + str(uid)).encode("utf8"), digest_size=8).digest(),
        "little",
    )
    rng = np.random.default_rng(seed)
    for x, y in pairs:
        if not (0 <= x < n_audio and 0 <= y < n_visual):
            raise ValueError("pair index out of bounds")
    pick = []
    u, v = set(), set()
    for j in rng.permutation(len(pairs)):
        a, b = map(int, pairs[j])
        if a in u or b in v:
            continue
        u.update(range(a - k + 1, a + k))
        v.update(range(b - k + 1, b + k))
        pick.append((a, b))
    pick.sort()
    if len(pick) % 3:
        rem = set(rng.choice(len(pick), len(pick) % 3, replace=False))
        pick = [p for j, p in enumerate(pick) if j not in rem]
    a, b = np.arange(n_audio), np.arange(n_visual)
    for j in range(0, len(pick), 3):
        t = pick[j : j + 3]
        if level == "word" and t[-1][0] - t[0][0] > 12:
            continue
        if level == "timestamp" and np.ptp([vtime[z[1]] for z in t]) > 0.60:
            continue
        if rng.integers(2):
            t.reverse()
        for (x, y), (p, q) in zip(t, t[1:] + t[:1]):
            a[x] = p
            b[y] = q
    assert np.array_equal(a[a[a]], np.arange(len(a))) and np.array_equal(
        b[b[b]], np.arange(len(b))
    )
    return a, b


def branch(m, x, y, a, b):
    """Abstract frozen path on unbatched projected features. Inside m: destination positions, fixed causal mask, attention with residuals, feedforward with residuals. Undo query permutation last."""
    return m(x[a], y[b], y[b])[np.argsort(a)]


def relative(h):
    return np.stack([h[:, offset == k].mean(1) for k in idx], axis=1)


def fit(dev, mode="fixed"):
    """Give only eligible development examples to this function. No task labels."""
    h = np.asarray(dev, dtype=float)
    if h.ndim != 4 or h.shape[1:3] != (3, 3) or h.size == 0 or not np.isfinite(h).all():
        raise ValueError("dev")
    y = np.eye(3) - 1 / 3
    if mode == "fixed":
        h = h[:, :1]
        y = y[:1]
    elif mode == "relative":
        h = relative(h)[:, None]
        y = y[:1]
    elif mode != "pooled":
        raise ValueError("mode")
    y = np.broadcast_to(y[None], h.shape[:-1]).ravel()
    h = (h - h.mean(2, keepdims=True)).reshape(-1, h.shape[-1])
    norm = np.sqrt(np.sum(h * h) / len(h))
    if norm < 1e-12:
        return np.zeros(h.shape[1])
    h = h / norm
    return (
        np.linalg.solve(h.T @ h / len(h) + 0.1 * np.eye(h.shape[-1]), h.T @ y / len(h))
        / norm
    )


def decisions(test, w, mode="fixed"):
    if mode not in ("fixed", "pooled", "relative"):
        raise ValueError("mode")
    score = np.asarray(test, float) @ w
    if score.ndim != 3 or score.shape[1:] != (3, 3):
        raise ValueError("test grid")
    if mode == "relative":
        score = relative(score)[:, offset]
    if not np.isfinite(score).all():
        raise ValueError("score")
    ties = np.isclose(score, score.max(-1, keepdims=True), rtol=0, atol=1e-9)
    return ties / ties.sum(-1, keepdims=True)


def origin(q):
    """Return fixed and balanced credit plus the total-variation bound, by item."""
    q = as_grid(q)
    if (q < 0).any() or not np.allclose(q.sum(2), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Invalid credits")
    f = q[:, 0, 0]
    b = np.trace(q, axis1=1, axis2=2) / 3
    bound = 0.5 * np.abs(q - q.mean(1, keepdims=True)).sum(-1).mean(1)
    assert np.all(abs(b - 1 / 3) <= bound + 1e-12)
    return f, b, bound


def replacement(x, xprime, weights=None):
    """Correct-answer credit, with identical response keys and anchors under substitution."""
    x, xprime = np.asarray(x, float), np.asarray(xprime, float)
    if x.shape != xprime.shape or not np.isfinite(x + xprime).all():
        raise ValueError("paired observations required")
    d = x - xprime
    lost = np.average(np.maximum(0, d), weights=weights)
    gained = np.average(np.maximum(0, -d), weights=weights)
    return dict(
        loss=lost,
        recovery=gained,
        net=lost - gained,
        variation=lost + gained,
        lower_bound=(lost + gained) / 2,
    )


def as_grid(f):
    q = np.asarray(f, dtype=float)
    if q.ndim != 3 or q.shape[1:] != (3, 3) or not np.isfinite(q).all() or len(q) == 0:
        raise ValueError("Expected a finite, nonempty [N,3,3] grid")
    return q


def decomposition(f):
    """Unique decomposition for equal weight on each of the nine cells.

    Rows are speech rotations i and columns visual rotations j. K depends on
    j-i, H on i+j. All indices are modulo 3. Both K and H are interactions.
    """
    f = as_grid(f)
    m = f.mean((1, 2))
    a = f.mean(2) - m[:, None]
    v = f.mean(1) - m[:, None]
    k = relative(f) - m[:, None]
    total = (idx[:, None] + idx[None, :]) % 3
    h = np.stack([f[:, total == i].mean(1) for i in idx], 1) - m[:, None]
    return dict(mean=m, audio=a, visual=v, K=k, H=h)


def task(f, y, alternative=None):
    """Run per grid, before averaging over fits or draws.

    In the frozen full-pairing analysis, alternative retains acoustic
    weighting and disables only the lip update at identical fitted weights.
    A positive B (or R) means that a mismatch (or removing K) raises error.
    'same_side' uses the strict criterion in the reported counts. The
    identity also holds if equality is allowed on a common half-line.
    """
    f = as_grid(f)
    y = np.asarray(y, float)
    if y.shape != (len(f),) or not np.isfinite(y).all():
        raise ValueError("One finite rating is required per grid")
    d = decomposition(f)
    k = d["K"]
    e = np.abs(f - y[:, None, None])
    B = e[:, ~np.eye(3, dtype=bool)].mean(1) - e[:, idx, idx].mean(1)
    edited = f[:, 0, 0] - k[:, 0]
    R = np.abs(edited - y) - e[:, 0, 0]
    lo = np.minimum(f.min((1, 2)), edited)
    hi = np.maximum(f.max((1, 2)), edited)
    same = (lo > y) | (hi < y)
    v = {
        "B": B,
        "R": R,
        "K": k,
        "H": d["H"],
        "same_side": same,
        "deviation": B - 1.5 * R,
        "adjusted_score": edited,
        "remove_all_interaction": np.abs(edited - d["H"][:, 0] - y) - e[:, 0, 0],
    }
    if alternative is not None:
        alternative = as_grid(alternative)
        if f.shape != alternative.shape:
            raise ValueError("matched grid")
        k2 = decomposition(alternative)["K"]
        v["R_lip"] = np.abs(edited + k2[:, 0] - y) - e[:, 0, 0]
    return v


def paired_interval_from_totals(sums, counts, family_size, seed, draws=20000):
    """Paired video bootstrap with a two-sided Bonferroni normal critical value.

    sums[video,contrast] is a sum of paired losses, one per utterance.
    counts[video] is the number of eligible utterances. Resample whole
    videos together. Use disjoint source groups for paired substitutions.
    """
    from statistics import NormalDist

    s = np.asarray(sums, float)
    w = np.asarray(counts, float)
    if s.ndim != 2 or w.shape != (len(s),) or len(s) < 2 or s.shape[1] < 1:
        raise ValueError(
            "Need at least two video groups and a nonempty contrast matrix"
        )
    if not np.isfinite(s).all() or not np.isfinite(w).all() or np.min(w) <= 0:
        raise ValueError("Check group totals and denominators")
    if int(family_size) != family_size or family_size < s.shape[1] or draws < 2:
        raise ValueError("Invalid family size or draw count")
    rng = np.random.default_rng(seed)
    n = len(w)
    mu = s.sum(0) / w.sum()
    boot = []
    for j in range(0, draws, 250):
        freq = rng.multinomial(n, np.full(n, 1 / n), size=min(draws - j, 250))
        boot.append((freq @ s) / (freq @ w)[:, None])
    se = np.vstack(boot).std(0, ddof=1)
    radius = se * NormalDist().inv_cdf(1 - 0.025 / family_size)
    return dict(
        mean=mu,
        video_mean=(s / w[:, None]).mean(0),
        se=se,
        lower=mu - radius,
        upper=mu + radius,
    )


def run():
    # A visual-only origin signal scores perfectly on row zero and at chance when balanced.
    h = np.broadcast_to(np.eye(3)[0][None, None, :, None], (10, 3, 3, 1))
    f, b, _ = origin(decisions(h, fit(h)))
    np.testing.assert_allclose(f, 1)
    np.testing.assert_allclose(b, 1 / 3)
    # Two independent midpoint detectors can solve the relative task.
    a = np.broadcast_to(np.eye(3)[None, :, :, None], h.shape)
    p = decisions(a, fit(a, "relative"), "relative")
    np.testing.assert_allclose(origin(p)[1], 1)
    # A signed difference near zero can hide large churn in correctness.
    out = replacement([1, 0], [0, 1])
    assert out["net"] == 0 and out["variation"] == 1
    v = np.arange(-1.0, 2.0)
    grids = np.stack([np.repeat(v[:, None], 3, 1), v[:, None] - v[None, :]])
    d = task(grids, np.zeros(2), grids)
    np.testing.assert_allclose(d["B"], [0, 4 / 3])
    np.testing.assert_allclose(d["R"], [0, 0])
    np.testing.assert_allclose(d["R_lip"], 0)
    a, b = plan("toy", [(i, i) for i in range(9)], 9, 9)
    assert np.all(a != np.arange(9)) and np.array_equal(a, b)
    print("Synthetic controls passed. No model or data loaded.")


if __name__ == "__main__":
    run()
