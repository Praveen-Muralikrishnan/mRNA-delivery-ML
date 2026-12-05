from pathlib import Path
import tempfile
import unittest
import importlib.util
import json

import numpy as np
import pandas as pd

from mrna_ml.features import add_rdkit_features
from mrna_ml.data import read_source_table, target_values, file_hash, as_tasks
from mrna_ml.acquisition import expected_improvement
from mrna_ml.workflows import benchmark, explain, screen

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.read_csv(ROOT / "examples/synthetic/formulations.csv")

    def test_rf_and_nn_benchmark(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            benchmark(self.frame, {"target": "balanced", "feature_sets": ["onehot", "experimental"],
                                   "models": ["rf", "nn"], "iterations": 100}, output)
            self.assertTrue((output / "metrics.json").exists())
            self.assertEqual(len(list(output.glob("*_predictions.csv"))), 4)

    def test_shap_additivity_on_holdout(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            explain(self.frame, {"target": "transfection", "features": "experimental"}, output)
            importance = pd.read_csv(output / "feature_importance.csv")
            self.assertEqual(len(importance), 6)
            self.assertTrue((importance.mean_abs_shap >= 0).all())

    def test_screen_excludes_known_and_sorts_ei(self):
        candidates = pd.read_csv(ROOT / "examples/synthetic/candidates.csv")
        known = self.frame.iloc[[0]].copy()
        known["candidate_id"] = "already_measured"
        candidates = pd.concat([candidates, known], ignore_index=True)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            screen(self.frame, candidates, {"features": "cheminformatics", "target": "balanced",
                                           "iterations": 20}, output)
            ranked = pd.read_csv(output / "ranked_candidates.csv")
            self.assertNotIn("already_measured", ranked.candidate_id.tolist())
            self.assertTrue(ranked.ei.is_monotonic_decreasing)

    def test_rdkit_mapping_does_not_infer_unknown_amines(self):
        frame = pd.DataFrame({"amine": ["demo"]})
        result = add_rdkit_features(frame, pd.DataFrame({"amine": ["demo"], "smiles": ["CCN"]}))
        self.assertGreater(result.rdkit_molwt.iloc[0], 0)
        with self.assertRaises(ValueError):
            add_rdkit_features(frame, pd.DataFrame({"amine": ["different"], "smiles": ["CCN"]}))

    def test_effective_efficiency_screen_uses_product_incumbent_and_ei(self):
        candidates = pd.read_csv(ROOT / "examples/synthetic/candidates.csv")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            screen(self.frame, candidates, {"features": "cheminformatics",
                   "target": "effective_efficiency", "iterations": 20}, output)
            record = json.loads((output / "screening.json").read_text())
            best = float((self.frame.transfection * self.frame.viability).max())
            self.assertAlmostEqual(record["best_observed"], best)
            self.assertEqual(record["objective_formula"], "transfection * viability")
            self.assertIsNone(record["objective_weights"])
            ranked = pd.read_csv(output / "ranked_candidates.csv")
            np.testing.assert_allclose(ranked.ei, expected_improvement(
                ranked.posterior_mean, ranked.posterior_std_latent, best), atol=1e-12)
            self.assertTrue(ranked.ei.is_monotonic_decreasing)

    def test_bundled_experimental_sources_and_effective_efficiency(self):
        directory = ROOT / "data/experimental"
        manifest = json.loads((directory / "provenance.json").read_text())
        frames = {}
        for item in manifest["files"]:
            path = directory / item["file"]
            self.assertEqual(file_hash(path), item["sha256"])
            frames[item["assay"]] = read_source_table(path, item["assay"])
            self.assertEqual(len(frames[item["assay"]]), item["rows"])
        opt = frames["optimem"]
        np.testing.assert_allclose(target_values(opt, "effective_efficiency"),
                                   opt.reported_effective_efficiency, rtol=0, atol=1e-7)
        self.assertEqual(len(as_tasks(opt, frames["serum"])), 240)

    def test_synthetic_generator_matches_committed_fixtures(self):
        spec = importlib.util.spec_from_file_location("fixture_generator", ROOT / "scripts/make_synthetic_data.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fixtures"
            module.generate(output)
            for name in ("formulations", "candidates", "tasks"):
                generated = pd.read_csv(output / f"{name}.csv")
                expected = pd.read_csv(ROOT / f"examples/synthetic/{name}.csv")
                pd.testing.assert_frame_equal(generated, expected)


if __name__ == "__main__":
    unittest.main()
