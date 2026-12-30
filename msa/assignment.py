"""Word-local assignment contrast. No sentiment input, no upstream scores, no disk IO."""

import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import brentq
from types import SimpleNamespace

PERMS = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0]])
IND = np.eye(3)[PERMS]
ORDER = np.arange(3)


def scores(C):
    return (C.reshape(-1, 9) @ IND.reshape(6, 9).T) / 3.0


def recover(s):
    return (s @ IND.reshape(6, 9)).reshape(-1, 3, 3)


def split(C, which):
    s = scores(C)
    if which == "g_only":
        s[:, 3:] = 0
    elif which == "h_only":
        s[:, :3] = 0
    else:
        raise ValueError(which)
    return recover(s)


def clock_probs(B, C, t):
    b = scores(B)
    h = scores(C)
    return softmax(b, axis=1), softmax(b + t * h, axis=1)


def equal_weight(video):
    _, i, n = np.unique(video, return_inverse=True, return_counts=True)
    return 1.0 / (len(n) * n[i.ravel()])


def fit_temperature(C, video):
    assert len(C) == len(video) > 0
    s = scores(C)
    w = equal_weight(video)

    def derivative(t):
        return w @ ((softmax(s * t, axis=1) * s).sum(1) - s[:, 0]) + 0.01 * t

    hi = 1.0
    while derivative(hi) < 0:
        hi *= 2.0
    t = brentq(derivative, 0.0, hi, xtol=1.0e-12) if derivative(0.0) < 0 else 0.0
    loss = w @ (logsumexp(t * s, axis=1) - t * s[:, 0]) + 0.005 * t * t
    return dict(
        t=float(t),
        n=len(C),
        videos=len(np.unique(video)),
        objective=float(loss),
        slope=float(derivative(t)),
        slope0=float(derivative(0)),
    )


def fit(q, mask, v):
    assert mask.dtype == np.bool_ and len(mask) == len(q.g)
    return {
        k: fit_temperature(q.z[k + "C"][m].astype("f8"), v[g[m]])
        for k, g, m in [("9", q.g, mask), ("15", q.g[q.L], mask[q.L])]
    }


def orbit(u, resid, scale):
    m = u.mean(1, keepdims=True)
    xyz = np.stack(
        [np.einsum("ni,nij->nj", np.roll(u, k, axis=1) - m, resid) for k in range(3)],
        axis=1,
    )
    return xyz[:, 0] / np.sqrt((xyz * xyz).mean(1) + (0.1 * scale) ** 2 + 1.0e-10)


def prepare(q, sz, ii=0, jj=0):
    g = q.g if sz == "9" else q.g[q.L]
    B, C, U, Y, A = [
        q.z[sz + x].astype("f8", copy=False) for x in ["B", "C", "U", "Y", "onlyA"]
    ]
    if ii or jj:
        U = np.roll(U, ii, 1)
        A = np.roll(A, ii, 1)
        Y = np.roll(Y, jj, 1)
        C = np.roll(C, (ii, jj), axis=(1, 2))
    scale = q.scale[g]
    T = np.stack([orbit(U, Y[:, p, :] - A, scale) for p in PERMS], axis=1)
    b = scores(B)
    r = softmax(b, axis=1)
    return SimpleNamespace(B=B, C=C, U=U, Y=Y, A=A, T=T, g=g, scale=scale, b=b, r=r)


def move(c, view, sh=None):
    if view == "left":
        return np.roll(c, -1, 2)
    if view == "right":
        return np.roll(c, 1, 2)
    if view == "sham":
        assert sh.shape == (len(c),) and np.isin(sh, [1, 2]).all()
        return np.take_along_axis(
            c, ((ORDER[None, :] - sh[:, None]) % 3)[:, None, :], axis=2
        )
    if view == "transpose":
        return c.transpose(0, 2, 1)
    if view in ("g_only", "h_only"):
        return split(c, view)
    if view in ("true", "linear"):
        return c
    raise ValueError(view)


def evaluate(a, t, view="true", sh=None):
    base = a.T[:, 0, :]
    if view == "audio":
        return base
    C = move(a.C, view, sh)
    p = softmax(a.b + t * scores(C), axis=1)
    if view == "linear":

        def read(weights):
            k = recover(weights)
            return orbit(a.U, k @ a.Y - a.A, a.scale)

        return base + (read(p) - read(a.r))
    return base + np.einsum("nk,nkd->nd", p - a.r, a.T)


def encode(s, long_response):
    m = (s + long_response) / 2.0
    d = (s - long_response) / 2.0
    return np.concatenate([m, d, m * d, s * long_response], axis=-1).astype("f4")


def both(q, ii=0, jj=0):
    return {k: prepare(q, k, ii, jj) for k in ("9", "15")}


def feature(q, z, temp, view="true", random_shift=None):
    s = evaluate(z["9"], temp["9"], view, random_shift)
    long_response = s.copy()
    sh = random_shift[q.L] if random_shift is not None else None
    if q.L.any():
        long_response[q.L] = evaluate(z["15"], temp["15"], view, sh)
    return encode(s, long_response)


def numerical(a, t):
    c = a.C
    h = scores(c)
    p = softmax(a.b + t * h, axis=1)
    r = a.r
    back = recover(h)
    K = recover(p)
    delta = np.einsum("nk,nkd->nd", p - r, a.T)
    cov = np.einsum(
        "nk,nkd->nd", p - r, a.T - np.einsum("nk,nkd->nd", r, a.T)[:, None, :]
    )
    y = np.array(a.Y.mean(1, keepdims=True))
    base = np.repeat(y, 3, axis=1) - a.A
    f = np.repeat(orbit(a.U, base, a.scale)[:, None], 6, axis=1)
    out = dict(
        raw_inverse=float(abs(c - back).max(initial=0)),
        sum_row=float(abs(K.sum(2) - 1).max(initial=0)),
        sum_col=float(abs(K.sum(1) - 1).max(initial=0)),
        covariance=float(abs(delta - cov).max(initial=0)),
        flat=float(abs(np.einsum("nk,nkd->nd", p - r, f)).max(initial=0)),
        centered=float(max(abs(c.sum(2)).max(initial=0), abs(c.sum(1)).max(initial=0))),
        zero_contrast=float(abs(evaluate(a, 0.0) - a.T[:, 0]).max(initial=0)),
    )
    if t > 1e-10:
        d = np.log(p) - np.log(r)
        out["posterior_inverse"] = float(
            abs(recover((d - d.mean(1, keepdims=True)) / t) - c).max(initial=0)
        )
    assert max(out.values()) < 1.0e-9, out
    return out, dict(
        tv=float((0.5 * abs(p - r).sum(1)).mean()),
        r_identity=float(r[:, 0].mean()),
        p_identity=float(p[:, 0].mean()),
        shift_rms=float(np.sqrt((delta**2).mean())),
        base_rms=float(np.sqrt((a.T[:, 0] ** 2).mean())),
        cyc_rms=float(np.sqrt((h[:, :3] ** 2).mean())),
        flip_rms=float(np.sqrt((h[:, 3:] ** 2).mean())),
    )


def selftest():
    d = np.random.default_rng(392)
    M = np.eye(3) - np.ones((3, 3)) / 3
    C = M @ d.normal(size=(150, 3, 3)) @ M
    B = d.normal(size=C.shape)
    Y = d.normal(size=(150, 3, 7))
    U = softmax(d.normal(size=(150, 3)), axis=1)
    S = np.ones((150, 7))
    A = d.normal(size=Y.shape)
    np.testing.assert_allclose(recover(scores(C)), C, atol=1.0e-12)
    np.testing.assert_allclose(split(C, "g_only") + split(C, "h_only"), C, atol=1.0e-12)
    np.testing.assert_allclose(
        np.sum(split(C, "g_only") * split(C, "h_only"), axis=(1, 2)), 0, atol=1.0e-12
    )
    T = np.stack([orbit(U, Y[:, p, :] - A, S) for p in PERMS], axis=1)
    a = SimpleNamespace(
        B=B, C=C, b=scores(B), U=U, A=A, Y=Y, T=T, scale=S, r=softmax(scores(B), axis=1)
    )
    numerical(a, 0.81)
    for shift in [1, 2]:
        np.testing.assert_array_equal(
            move(C, "sham", np.full(len(C), shift)), np.roll(C, shift, 2)
        )
    assert fit_temperature(np.zeros_like(C), np.arange(len(C)))["t"] == 0
    assert fit_temperature(np.tile(M, (150, 1, 1)), np.arange(len(C)))["t"] > 0
    np.testing.assert_allclose(evaluate(a, 0.0, "linear"), a.T[:, 0], atol=1.0e-12)
    a.C = np.zeros_like(C)
    for view in ["true", "left", "right", "g_only", "h_only", "linear", "transpose"]:
        np.testing.assert_allclose(evaluate(a, 0.81, view), a.T[:, 0], atol=1.0e-12)


if __name__ == "__main__":
    selftest()
    print("Word assignment invariants passed.")
