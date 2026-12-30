"""Small, synthetic examples for the paper review. Requires only the Python standard library.
No media, real labels, fitted weights, local paths or stored test predictions are used.
This illustrates output-space equivalence, its boundary and the distinction between K and H.
"""

from fractions import Fraction as Q
from itertools import product
from statistics import mean

C = (0, 1, 2)


def grid(k, h, base=Q(1)):
    return [[base + k[(j - i) % 3] + h[(i + j) % 3] for j in C] for i in C]


def audit(x, y=Q(0)):
    cells = list(product(C, C))
    M = mean(x[i][j] for i, j in cells)
    K = [mean(x[i][j] for i, j in cells if (j - i) % 3 == q) - M for q in C]
    H = [mean(x[i][j] for i, j in cells if (i + j) % 3 == q) - M for q in C]
    A = [mean(x[i]) - M for i in C]
    V = [mean(x[i][j] for i in C) - M for j in C]
    assert all(
        x[i][j] == M + A[i] + V[j] + K[(j - i) % 3] + H[(i + j) % 3] for i, j in cells
    )

    def loss(a):
        return abs(a - y)

    p = x[0][0]
    w = p - K[0]
    B = mean(loss(x[i][j]) for i, j in cells if i != j) - mean(loss(x[i][i]) for i in C)
    R = loss(w) - loss(p)
    J = loss(w - H[0]) - loss(p)
    seq = sum(x, []) + [w]
    one_side = min(seq) >= y or max(seq) <= y
    if one_side:
        assert 2 * B == 3 * R
    return dict(
        K0=K[0], H0=H[0], diagnostic=w, B=B, R=R, remove_both=J, common_side=one_side
    )


def probe(choices):
    # Column chosen for each of the three rotated speech origins.
    return int(choices[0] == 0), Q(sum(i == v for i, v in enumerate(choices)), 3)


def main():
    x = grid([Q(-3, 10), Q(3, 20), Q(3, 20)], [Q(9, 20), Q(-9, 40), Q(-9, 40)])
    z = audit(x)
    assert z["common_side"] and z["R"] == Q(3, 10) and z["remove_both"] == Q(-3, 20)
    y = [
        [Q("0.2"), Q(".8"), Q(".8")],
        [Q(".8"), Q(2), Q(".8")],
        [Q(".8"), Q(".8"), Q(2)],
    ]
    w = audit(y)
    assert not w["common_side"] and w["B"] == Q(-3, 5) and w["R"] == 0
    q = audit([[Q(i - j) for j in C] for i in C])
    assert q["K0"] == q["R"] == 0 and q["B"] == Q(4, 3)
    assert probe([0, 0, 0]) == (1, Q(1, 3)) and probe([0, 1, 2]) == (1, Q(1))
    print("Fixed choice. First row = 1, balanced = 1/3.")
    print("Following the rotated answer. First row = 1, balanced = 1.")
    for s, ex in [("Component distinction", z), ("Crossing zero", w), ("Additive", q)]:
        print(s, " | ".join(key + "=" + str(val) for key, val in ex.items()))
    print("Pass. Mathematical illustrations only.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without the Python -O switch.")
    main()
