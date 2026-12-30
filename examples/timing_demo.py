"""Offline smoke test. All examples here are synthetic. No values are scientific results.
The two small frozen functions stand in for the learned paths. The probe, assignment,
orientation, pooling, row gains and loss contrasts are executable on custom inputs.
"""

from pathlib import Path
import os
import sys
import json

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402  limit BLAS threads before initialization
from msa.timing import plan, branch, decisions, fit, origin, replacement, task  # noqa: E402

D = Path(__file__).resolve().parent
axes = np.arange(3)
P = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0]])
J = np.eye(3) - np.ones((3, 3)) / 3


def soft(x, axis=-1):
    x = np.exp(x - x.max(axis, keepdims=True))
    return x / x.sum(axis, keepdims=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)


def norm(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def groups(x):
    k = np.arange(len(x))
    z = x[x]
    i = k[(k < x) & (k < z)]
    return np.sort(np.column_stack([i, x[i], z[i]]), axis=1)


def anchor(v):
    return np.argmin(np.sum((v - v.mean(0)) ** 2, axis=1))


def donor(v, ids, maps):
    # Pair neighboring sources by number of triples. A final group of three is a ring.
    triples = [
        (i, row, anchor(v[i, row])) for i, vm in enumerate(maps) for row in groups(vm)
    ]
    src = np.asarray([ids[i] for i, _, _ in triples])
    u, n = np.unique(src, return_counts=True)
    if len(u) < 2:
        raise ValueError("Need two sources")
    order = u[np.lexsort((u, n))]
    pools = [order[i : i + 2] for i in range(0, len(order), 2)]
    if len(pools[-1]) == 1:
        pools = pools[:-2] + [np.r_[pools[-2], pools[-1]]]
    out = v.copy()
    swaps = 0
    for pool in pools:
        for a, b in zip(pool, np.roll(pool, 1)):
            for k in axes:
                here = [r for r in triples if ids[r[0]] == a and r[2] == k]
                there = [r for r in triples if ids[r[0]] == b and r[2] == k]
                if not there:
                    continue
                for t, (i, row, _) in enumerate(here):
                    other, rr, _ = there[int((t + 0.5) * len(there) / len(here))]
                    out[i, row] = v[other, rr]
                    assert ids[other] != ids[i] and anchor(out[i, row]) == k
                    swaps += 1
    return out, swaps, len(triples)


def cross(query, key, value):
    # An illustrative attention callback with position codes and a fixed future mask.
    n, d = query.shape
    pos = 0.4 * np.sin(np.arange(n)[:, None] / np.arange(1, d + 1)[None])
    q = query + pos
    k = key + pos
    v = value + pos
    logits = q @ k.T / np.sqrt(d) + np.triu(np.full((n, n), -np.inf), 1)
    return q + soft(logits) @ v


def paired(a, v, text, subs, maps):
    # Only two AV directions receive new visual features. Static text/face terms remain original.
    allh = []
    for i, (am, vm) in enumerate(maps):
        static = np.mean(text[i] + 0.05 * v[i], axis=0)
        m0 = np.arange(len(am))
        X = []
        for r in (m0, am, am[am]):
            Y = []
            for s in (m0, vm, vm[vm]):
                A = branch(cross, a[i], subs[i], r, s)
                V = branch(cross, subs[i], a[i], s, r)
                Y.append(np.r_[A[-1], V[-1], (A * V).mean(0), static])
            X.append(Y)
        allh.append(X)
    return np.array(allh)


def probe_demo():
    rng = np.random.default_rng(430)

    def sample(tag, n):
        a = rng.normal(size=(n, 9, 4))
        v = 0.4 * a + rng.normal(size=a.shape)
        t = rng.normal(size=a.shape)
        for i in range(n):  # Valid but unselected positions never change.
            for j in (0, 3, 6):
                v[i, j + 1] = 0.5 * (v[i, j] + v[i, j + 2])
        maps = [
            plan(tag + str(i), list(zip(range(9), range(9))), 9, 9) for i in range(n)
        ]
        return a, v, t, maps

    a, v, t, m = sample("dev", 16)
    dev = paired(a, v, t, v, m)
    a, v, t, m = sample("test", 12)
    r, sw, n = donor(v, np.repeat(np.arange(4), 3), [x[1] for x in m])
    old = paired(a, v, t, v, m)
    new = paired(a, v, t, r, m)
    z = {"triples": n, "swaps": sw}
    for mode in ["fixed", "relative", "pooled"]:
        w = fit(dev, mode)
        f, b, d = origin(decisions(old, w, mode))
        _, q, _ = origin(decisions(new, w, mode))
        same = np.broadcast_to(old[:, :1, :1], old.shape)
        np.testing.assert_allclose(
            origin(decisions(same, w, mode))[1], 1 / 3, atol=1e-12
        )
        z[mode] = dict(
            fixed=f.mean(),
            balanced=b.mean(),
            variation_bound=d.mean(),
            **replacement(b, q),
        )
    return z


def assignments(A, V, Y, U, ta, tv, W, G, scale, temp, i, j, lip=True):
    # A and V are already training-mean centered. G here is for the acoustic projection.
    # In a real run the matching and acoustic-projection means are estimated separately.
    clock = -0.5 * ((ta[:, None] - tv[None, :]) / ((tv[2] - tv[0]) / 2)) ** 2
    us = np.roll(U, i)
    projected = np.roll(J @ unit(A) @ G, i, axis=0)
    expression = np.roll(J @ (Y - Y.mean(1, keepdims=True)), j, axis=0)
    C = np.roll(J @ unit(A) @ W @ unit(V).T @ J, (i, j), axis=(0, 1))

    def scores(m):
        return m[axes[None, :], P].mean(1)

    r = soft(scores(clock))
    p = soft(scores(clock) + temp * scores(C)) if lip else r
    T = []
    for sel in P:
        residual = expression[sel] - projected
        Z = np.stack([(np.roll(us, k) - us.mean()) @ residual for k in axes])
        T.append(Z[0] / np.sqrt(np.mean(Z**2, axis=0) + 0.01 * scale**2 + 1e-10))
    update = np.array(T)[0] + (p - r) @ np.array(T)
    return update, p, r, C, np.array(T)


def example():
    rng = np.random.default_rng(403)
    Y = rng.normal(size=(2, 3, 7))
    V = rng.normal(size=(2, 3, 5))
    A = rng.normal(size=(2, 3, 9, 4))
    text = rng.normal(size=(2, 6))
    speech = rng.normal(size=(2, 6))
    face = rng.normal(size=(2, 6))
    gate = rng.normal(size=(12, 6)) * 0.1
    loc = rng.normal(size=(28, 6)) * 0.12
    body = text + 0.4 * speech + 0.2 * face
    g = sigmoid(np.c_[text, speech] @ gate)
    scales = [(3, 0.9), (9, 1.1)]
    projection = {
        u: (rng.normal(size=(u * 4, 5)) * 0.4, rng.normal(size=(u * 4, 7)) * 0.3)
        for u, _ in scales
    }
    sigma = Y.std((0, 1)) + 0.001
    W_att = rng.normal(size=6) * 0.1
    H = rng.normal(size=(12, 9)) * 0.17

    def heads(x):
        # A small deterministic feature-to-logit map, not the paper's fitted weights.
        word = norm(body + 0.35 * g * (x @ loc))
        z = np.r_[word.mean(0), soft(word @ W_att) @ word] @ H
        a = soft(z[:3])
        p = soft(z[3:6])
        v = z[6:]
        d = 0.55 * v[0] + 0.45 * (a[1] * np.tanh(v[1]) + 3 * a[2] * np.tanh(v[2]))
        width = (0.03 + 0.8 * sigmoid(v[1:])) @ soft(z[4:6])
        med = (
            0
            if p[0] >= 0.5
            else np.sign(v[0])
            * max(0, abs(v[0]) + width * np.log(max(1e-6, 1 - 2 * p[0])))
        )
        return d, med, (a[0] + p[0]) / 2

    d0, z0, pi = heads(np.zeros((2, 28)))
    background = np.array([d0, z0, 0.25])
    w = np.abs(background - background.mean()).mean()
    # Two fixed downstream residuals; no outcome is used here.
    base = background.mean() + 0.013 - 0.005
    bits = np.array([1, -1])
    co = rng.normal(size=7) * 0.005
    result = {"width": w, "base": base, "neutral": pi}
    for lip in (True, False):
        L = np.empty((3, 3))
        details = {}
        for i, j in np.ndindex(3, 3):
            X = []
            C = []
            for b in range(2):
                feats = []
                motion = []
                for u, temp in scales:
                    k = (9 - u) // 2
                    aud = A[b, :, k : k + u].reshape(3, -1)
                    U = soft(np.log1p(np.mean(aud * aud, axis=1)))
                    pos = bits[b]
                    out, p, r, mat, T = assignments(
                        aud,
                        V[b],
                        Y[b],
                        U,
                        np.array([0.101, 0.164, 0.226]),
                        np.array([0.1, 0.16, 0.23]),
                        *projection[u],
                        sigma,
                        temp,
                        i * pos,
                        j * pos,
                        lip,
                    )
                    if not lip:
                        np.testing.assert_array_equal(out, T[0])
                    if i == j == b == 0 and u == 3:
                        details = {"C": mat, "posterior": p, "clock": r, "U": out}
                    feats.append(out)
                    motion.append(T[0])
                short, long = feats
                mid = (short + long) / 2
                dif = (short - long) / 2
                X.append(np.r_[mid, dif, mid * dif, short * long])
                C.append(0.5 * (motion[0] + motion[1]))
            d, z, _ = heads(np.stack(X))
            motion = 0.02 * np.tanh((np.mean(C, 0) @ co) / 0.02)
            L[i, j] = ((d - d0) + (z - z0) + motion) / 3
        interaction = J @ L @ J
        gamma = (1 - pi) * np.clip(
            np.sqrt(w / (np.sqrt((interaction * interaction).mean(1)) + 1e-8)) - 1,
            0.0,
            3.0,
        )
        t = base + (L + gamma[:, None] * interaction).astype(np.float32).astype(float)
        F = t - np.sin(10 * np.pi * t) / (10 * np.pi)
        result["full" if lip else "acoustic"] = dict(
            L=L, I=interaction, gamma=gamma, F=F, word0=details
        )
    result["outcome"] = 0.2
    result["effects"] = task(
        result["full"]["F"][None], np.array([0.2]), result["acoustic"]["F"][None]
    )
    # Keep the frozen reference schema from the original demonstration.
    result["effects"] = {
        key: result["effects"][key] for key in ("B", "R", "K", "R_lip")
    }
    return result


def run():
    x = dict(
        input_type="artificial unit test, not scientific evidence",
        diagnostic=probe_demo(),
        local=example(),
    )
    return json.loads(json.dumps(x, default=lambda z: np.asarray(z).tolist()))


def verify(x, y):
    if isinstance(x, dict):
        assert set(x) == set(y)
        for k, v in x.items():
            verify(v, y[k])
    elif isinstance(x, str):
        assert x == y
    else:
        np.testing.assert_allclose(x, y, atol=2.0e-10, rtol=0)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    z = run()
    verify(z, json.loads((D / "synthetic_reference.json").read_text(encoding="utf8")))
    print(
        "Two isolated synthetic checks passed. No scientific metrics are estimated here."
    )
