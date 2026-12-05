import unittest

import numpy as np
import pandas as pd

from mrna_ml.acquisition import expected_improvement
from mrna_ml.data import FORMULATION, formulation_keys, target_values
from mrna_ml.features import FeatureEncoder
from mrna_ml.models import MultitaskGP, fit_model
from mrna_ml.workflows import grouped_split


class CoreTests(unittest.TestCase):
    def test_equal_weight_objective_and_explicit_clipping(self):
        frame = pd.DataFrame({"transfection": [0.2, 0.8], "viability": [0.8, 1.2]})
        np.testing.assert_allclose(target_values(frame, "balanced"), [0.5, 1.0])
        np.testing.assert_allclose(target_values(frame, "balanced", True), [0.5, 0.9])

    def test_ei_known_limits_and_direction(self):
        np.testing.assert_allclose(expected_improvement([0, 2, -1], [1, 0, 0], 0),
                                   [1/np.sqrt(2*np.pi), 2, 0])
        np.testing.assert_allclose(expected_improvement([-2, 1], [0, 0], 0, maximize=False), [2, 0])
        with self.assertRaises(ValueError):
            expected_improvement([0], [-1], 0)

    def test_effective_efficiency_product_clipping_and_invalid_inputs(self):
        frame = pd.DataFrame({"transfection": [0.2, 0.8, 0.0], "viability": [0.8, 1.2, 0.9]})
        np.testing.assert_allclose(target_values(frame, "effective_efficiency"), [0.16, 0.96, 0.0])
        np.testing.assert_allclose(target_values(frame, "effective_efficiency", True), [0.16, 0.8, 0.0])
        for target in ("balanced", "effective_efficiency"):
            for field, value in [("viability", np.inf), ("viability", np.nan),
                                 ("viability", -0.1), ("transfection", 20.0)]:
                with self.subTest(target=target, field=field, value=value):
                    invalid = frame.copy()
                    invalid.loc[0, field] = value
                    with self.assertRaises(ValueError):
                        target_values(invalid, target, True)

    def test_split_preserves_replicate_and_cross_task_groups(self):
        frame = pd.DataFrame({"corona": ["Short"]*24, "amine": np.repeat(["a", "b", "c", "d", "e", "f"], 4),
                              "payload_ug": [0.5]*24, "np_ratio": [10]*24})
        train, test = grouped_split(frame)
        keys = formulation_keys(frame)
        self.assertFalse(set(keys.iloc[train]) & set(keys.iloc[test]))
        np.testing.assert_array_equal(train, grouped_split(frame)[0])

    def test_transform_does_not_fit_on_test_rows(self):
        frame = pd.DataFrame({"corona": ["Short", "Medium"], "amine": ["a", "a"],
                              "payload_ug": [0.25, 0.5], "np_ratio": [5, 10]})
        encoder = FeatureEncoder("onehot")
        encoder.fit_transform(frame)
        test = frame.iloc[[0]].copy()
        test["np_ratio"] = 20
        transformed = encoder.transform(test)
        self.assertAlmostEqual(transformed[0, encoder.names().index("np_ratio")], 3.0)
        test["amine"] = "unseen"
        with self.assertRaises(ValueError):
            encoder.transform(test)

    def test_single_gp_posterior_and_ei_finite(self):
        x = np.linspace(0, 1, 8).reshape(-1, 1)
        model = fit_model("gp", x, np.sin(x[:, 0]*3), iterations=20)
        mean, std = model.predict(x, return_std=True)
        self.assertEqual(mean.shape, (8,))
        self.assertTrue(np.isfinite(mean).all() and (std >= 0).all())
        self.assertTrue((expected_improvement(mean, std, 1) >= 0).all())

    def test_multitask_covariance_and_prediction_units(self):
        x = np.tile(np.linspace(0, 1, 6), 2).reshape(-1, 1)
        tasks = np.array(["a"]*6 + ["b"]*6)
        y = np.concatenate([np.sin(x[:6, 0]*3), 10 + 2*np.sin(x[:6, 0]*3)])
        model = MultitaskGP(iterations=20).fit(x, y, tasks)
        covariance, correlation, raw = model.covariance()
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-10)
        self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-10)
        np.testing.assert_allclose(np.diag(correlation), 1)
        means, std = model.predict(x, tasks)
        self.assertEqual(means.shape, y.shape)
        self.assertTrue(np.isfinite(means).all() and (std >= 0).all())
        self.assertGreater(means[6:].mean(), 5)
        scales = np.array([model.scales[k][1] for k in model.labels])
        np.testing.assert_allclose(raw, covariance*np.outer(scales, scales))


if __name__ == "__main__":
    unittest.main()
