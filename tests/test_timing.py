"""Small numerical tests. All inputs here are generated, with no recorded features."""

import unittest
from types import SimpleNamespace
import numpy as np
from msa import timing, assignment, order_weighting as order
from msa.frozen import rate_map

eq = np.testing.assert_allclose


def word(r):
    C = np.eye(3) - np.ones((3, 3)) / 3
    return dict(
        D=-((np.arange(3)[:, None] - np.arange(3)[None, :]) ** 2) / 2,
        C=C @ r.normal(size=(3, 3)) @ C,
        temperature=0.85,
        boost=1.3,
        v=np.array([0.5, 0.4, 0.1]),
        Y=r.normal(size=(3, 7)),
        A=r.normal(size=(3, 7)),
        motion=np.abs(r.normal(size=7)) + 0.001,
    )


class Diagnostics(unittest.TestCase):
    def test_starting_points_and_ties(self):
        h = np.broadcast_to(np.eye(3)[0][None, None, :, None], (8, 3, 3, 1))
        w = timing.fit(h[:4])
        f, b, tv = timing.origin(timing.decisions(h[4:], w))
        eq(f, 1)
        eq(b, 1 / 3)
        eq(tv, 0)
        tie = timing.decisions(np.zeros_like(h), w)
        eq(tie, 1 / 3)
        for bad in (
            np.zeros((1, 3, 2)),
            np.full((2, 3, 3), np.nan),
            np.zeros((1, 3, 3)),
        ):
            with self.assertRaises(ValueError):
                timing.origin(bad)

    def test_probe_changes_and_replacement(self):
        x = np.broadcast_to(np.eye(3)[None, :, :, None], (10, 3, 3, 1))
        for mode in ["pooled", "relative"]:
            w = timing.fit(x[:5], mode)
            f, b, tv = timing.origin(timing.decisions(x[5:], w, mode))
            eq(b, 1)
            self.assertTrue(np.all(abs(b - 1 / 3) <= tv + 1e-12))
        r = timing.replacement([0, 1], [1, 0])
        eq(r["net"], 0)
        eq(r["variation"], 1)

    def test_projection_for_all_basis_cells(self):
        x = np.eye(9).reshape(9, 3, 3)
        d = timing.decomposition(x)
        i, j = np.indices((3, 3))
        k = d["K"][:, (j - i) % 3]
        h = d["H"][:, (i + j) % 3]
        full = (
            d["mean"][:, None, None]
            + d["audio"][:, :, None]
            + d["visual"][:, None, :]
            + k
            + h
        )
        eq(full, x, atol=1e-14)
        eq((k * h).sum((1, 2)), 0, atol=1e-14)

    def test_all_ten_scores_required(self):
        x = np.array([[[0.2, 0.8, 0.8], [0.8, 2, 0.8], [0.8, 0.8, 2]]])
        d = timing.task(x, [0.0])
        eq(d["B"], -0.6)
        eq(d["R"], 0, atol=1e-14)
        self.assertFalse(d["same_side"][0])
        q = timing.task(x, [5.0], x)
        eq(q["R_lip"], 0, atol=1e-14)
        eq(q["B"], 1.5 * q["R"], atol=1e-14)
        with self.assertRaises(ValueError):
            timing.task(x, [[0.0]])

    def test_two_interactions(self):
        i, j = np.indices((3, 3))
        x = (
            1
            + np.array([-0.3, 0.15, 0.15])[(j - i) % 3]
            + np.array([0.45, -0.225, -0.225])[(j + i) % 3]
        )
        d = timing.task(x[None], [0])
        eq(d["R"], 0.3)
        eq(d["remove_all_interaction"], -0.15)
        additive = (i - j)[None]
        a = timing.task(additive, [0])
        eq(a["R"], 0)
        eq(a["B"], 4 / 3)

    def test_clustered_uncertainty(self):
        # Different group sizes must not silently change the estimand.
        q = timing.paired_interval_from_totals([[1.0], [0.0]], [1, 4], 2, 17, 500)
        eq(q["mean"], 0.2)
        eq(q["video_mean"], 0.5)
        self.assertTrue(q["lower"][0] < q["mean"][0] < q["upper"][0])
        with self.assertRaises(ValueError):
            timing.paired_interval_from_totals([[1.0]], [1], 1, 0)

    def test_time_triplets(self):
        a, b = timing.plan("artificial", [(i, i) for i in range(9)], 9, 9)
        eq(a, b)
        eq(a[a[a]], np.arange(9))
        self.assertTrue(np.all(a != np.arange(9)))
        with self.assertRaises(ValueError):
            timing.plan("toy", [(8, 11)], 9, 9)
        with self.assertRaises(ValueError):
            timing.plan("toy", [(0, 0)], 3, 3, level="timestamp")


class WordModel(unittest.TestCase):
    def test_six_assignment_math(self):
        assignment.selftest()
        p = assignment.recover(np.full((1, 6), 1 / 6))
        eq(p, 1 / 3)

    def test_full_pairing_and_missing_long(self):
        r = np.random.default_rng(10)
        q = SimpleNamespace(
            g=np.array([0, 0, 1]),
            L=np.array([True, False, True]),
            scale=np.ones((2, 7)),
            z={},
        )
        for scale, num in [("9", 3), ("15", 2)]:
            examples = [word(r) for _ in range(num)]
            for k, key in [
                ("B", "D"),
                ("C", "C"),
                ("Y", "Y"),
                ("U", "v"),
                ("onlyA", "A"),
            ]:
                q.z[scale + k] = np.stack([item[key] for item in examples])
        a = assignment.both(q)
        out = assignment.feature(q, a, {"9": 0.85, "15": 1.1})
        self.assertEqual(out.shape, (3, 28))
        eq(out[1, 7:21], 0, atol=1e-7)
        no = assignment.feature(q, a, {"9": 0.0, "15": 0.0})
        eq(no, assignment.feature(q, a, {"9": 1.0, "15": 1.0}, "audio"))

    def test_word_gate_controls(self):
        r = np.random.default_rng(21)
        a = word(r)
        b = word(r)
        args = (a, b, 1, 1.2, -0.74, -0.21, np.ones(276), r.normal(size=276))
        states = [order.apply_order(*args, p) for p in order.PERMS]
        all_versions = order.interventions(*args)
        self.assertTrue(
            all(
                v.shape == (28,) and np.isfinite(v).all() for v in all_versions.values()
            )
        )
        eq(states[1]["reflected"], [0, 2, 1])
        eq(states[0]["Z"], all_versions["chosen"])
        eq(
            all_versions["mean0"],
            np.mean([z["G"] for z in states], axis=0),
            rtol=1e-6,
            atol=1e-7,
        )
        eq(
            np.mean([z["Z"].astype(float) for z in states], 0),
            all_versions["mean0"],
            atol=1e-6,
        )
        for i in range(1, 6):
            eq(all_versions["both" + str(i)], states[i]["Z"])
        dup = order.apply_order(a, None, *args[2:], order.PERMS[1])
        same = order.apply_order(a, a, *args[2:], order.PERMS[1])
        eq(dup["Z"], same["Z"])
        with self.assertRaises(ValueError):
            order.apply_order(*args, [1, 1, 2])

    def test_joint_off_is_distinct(self):
        raw = {
            "chosen": np.array([[0.2, 0.38, 0.51]]),
            "off": np.array([[0.15, 0.38, 0.51]]),
            "template": np.array([[0.25, 0.47, 0.61]]),
        }
        z = order.finish_scores(raw, [0.5, 0.5, 0.5], 5, [1, 0, 0], [0, 0, 1])
        eq(z["off"][0, 0], rate_map(np.array([0.15]), 5)[0])
        eq(z["chosen"][0, 0], rate_map(np.array([0.2 - 0.05]), 5)[0])
        eq(z["chosen"][0, 1], z["off"][0, 1])
        eq(z["chosen"][0, 2], 0.51)
        self.assertNotIn("template", z)
        with self.assertRaises(ValueError):
            order.finish_scores(raw, [1, 1, 1], 5, [1, 1, 1], [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
