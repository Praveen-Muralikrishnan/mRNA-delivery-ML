"""Reproducible experiment runners with group-disjoint evaluation."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from .acquisition import expected_improvement
from .data import FORMULATION, file_hash, formulation_keys, target_values
from .features import FeatureEncoder
from .models import MultitaskGP, fit_model


def grouped_split(frame, seed=42, test_size=0.25, group_by="formulation"):
    groups = formulation_keys(frame) if group_by == "formulation" else frame["amine"]
    if group_by not in ("formulation", "amine"):
        raise ValueError("group_by must be formulation or amine")
    if groups.nunique() < 3:
        raise ValueError("At least three distinct groups required")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(frame, groups=groups))
    return train, test


def metrics(y, predictions):
    return {"mae": float(mean_absolute_error(y, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
            "r2": float(r2_score(y, predictions)) if len(y) > 1 and np.var(y) > 0 else None}


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split_record(frame, train, test, output):
    if "row_id" not in frame or frame.row_id.duplicated().any():
        raise ValueError("Input must have unique row_id values")
    split = frame[["row_id"]].copy()
    split["formulation_id"] = formulation_keys(frame)
    split["partition"] = ""
    split.loc[split.index[train], "partition"] = "train"
    split.loc[split.index[test], "partition"] = "test"
    split.to_csv(output / "split.csv", index=False)


def benchmark(frame, cfg, output):
    seed = cfg.get("seed", 42)
    y = target_values(frame, cfg["target"], cfg.get("clip_viability", False))
    train, test = grouped_split(frame, seed, cfg.get("test_size", 0.25), cfg.get("group_by", "formulation"))
    split_record(frame, train, test, output)
    reports = []
    for features in cfg["feature_sets"]:
        encoder = FeatureEncoder(features)
        x_train = encoder.fit_transform(frame.iloc[train])
        x_test = encoder.transform(frame.iloc[test])
        for name in cfg["models"]:
            model = fit_model(name, x_train, y[train], seed, cfg.get("iterations", 200))
            prediction = model.predict(x_test)
            tag = f"{features}__{name}"
            reports.append({"features": features, "model": name, "target": cfg["target"],
                            "train_rows": len(train), "test_rows": len(test), **metrics(y[test], prediction)})
            pd.DataFrame({"row_id": frame.iloc[test].row_id, "observed": y[test],
                          "predicted": prediction}).to_csv(output / f"{tag}_predictions.csv", index=False)
            joblib.dump({"encoder": encoder, "model": model}, output / f"{tag}.joblib")
    write_json(output / "metrics.json", reports)


def screen(frame, candidates, cfg, output):
    if "candidate_id" not in candidates or candidates.candidate_id.isna().any() or candidates.candidate_id.duplicated().any():
        raise ValueError("Candidates require unique nonempty candidate_id values")
    keys = formulation_keys(candidates)
    if keys.duplicated().any():
        raise ValueError("Candidate table contains duplicate formulations")
    known = set(formulation_keys(frame))
    observed = keys.isin(known)
    candidates.loc[observed, ["candidate_id"]].to_csv(output / "excluded_observed.csv", index=False)
    candidates = candidates.loc[~observed].copy()
    if candidates.empty:
        raise ValueError("No unobserved formulations remain after excluding training formulations")
    target = cfg.get("target", "balanced")
    direction = cfg.get("direction", "maximize")
    if direction not in ("maximize", "minimize"):
        raise ValueError("direction must be maximize or minimize")
    y = target_values(frame, target, cfg.get("clip_viability", False))
    encoder = FeatureEncoder(cfg["features"])
    x = encoder.fit_transform(frame)
    xc = encoder.transform(candidates)
    gp = fit_model("gp", x, y, cfg.get("seed", 42), cfg.get("iterations", 200))
    mean, std = gp.predict(xc, return_std=True)
    best = float(y.max() if direction == "maximize" else y.min())
    candidates["posterior_mean"] = mean
    candidates["posterior_std_latent"] = std
    candidates["ei"] = expected_improvement(mean, std, best, cfg.get("xi", 0), direction == "maximize")
    candidates = candidates.sort_values(["ei", "candidate_id"], ascending=[False, True], kind="stable")
    candidates.insert(0, "rank", np.arange(1, len(candidates)+1))
    candidates.to_csv(output / "ranked_candidates.csv", index=False)
    write_json(output / "screening.json", {"target": target, "direction": direction, "best_observed": best,
               "objective_formula": {"balanced": "0.5 * transfection + 0.5 * viability",
                                     "effective_efficiency": "transfection * viability"}.get(target, target),
               "objective_weights": {"transfection": 0.5, "viability": 0.5} if target == "balanced" else None,
               "clip_viability": cfg.get("clip_viability", False),
               "xi": cfg.get("xi", 0), "excluded_observed": int(observed.sum()),
               "training_rows": len(frame), "candidates": len(candidates),
               "uncertainty": "latent objective posterior; observation_noise=False",
               "status": "model-ranked candidates; experimental validation required"})
    joblib.dump({"encoder": encoder, "model": gp}, output / "screening_model.joblib")


def multitask(frame, cfg, output):
    if "tasks" in cfg:
        frame = frame.loc[frame.task.isin(cfg["tasks"])].reset_index(drop=True)
        if set(frame.task) != set(cfg["tasks"]):
            raise ValueError("One or more configured tasks are missing")
    if not np.isfinite(frame.response.to_numpy(dtype=float)).all():
        raise ValueError("Task responses must be finite")
    seed = cfg.get("seed", 42)
    train, test = grouped_split(frame, seed, cfg.get("test_size", 0.25), cfg.get("group_by", "formulation"))
    split_record(frame, train, test, output)
    encoder = FeatureEncoder(cfg["features"])
    x_train = encoder.fit_transform(frame.iloc[train])
    x_test = encoder.transform(frame.iloc[test])
    model = MultitaskGP(seed, cfg.get("iterations", 200)).fit(
        x_train, frame.iloc[train].response.to_numpy(), frame.iloc[train].task.to_numpy())
    means, stds = model.predict(x_test, frame.iloc[test].task.to_numpy())
    predictions = frame.iloc[test][["row_id", "task", "response"]].copy()
    predictions["predicted"], predictions["std_latent"] = means, stds
    predictions.to_csv(output / "multitask_predictions.csv", index=False)
    reports = []
    # Compare target-only GPs on the exact same global holdout and raw feature basis.
    for task in model.labels:
        tr = frame.iloc[train].task.to_numpy() == task
        te = frame.iloc[test].task.to_numpy() == task
        if not te.any():
            raise ValueError(f"Task {task} has no held-out rows; change the split")
        task_encoder = FeatureEncoder(cfg["features"])
        st_x = task_encoder.fit_transform(frame.iloc[train].loc[tr])
        st_test = task_encoder.transform(frame.iloc[test].loc[te])
        single = fit_model("gp", st_x, frame.iloc[train].response.to_numpy()[tr], seed, cfg.get("iterations", 200))
        single_predictions = single.predict(st_test)
        y = frame.iloc[test].response.to_numpy()[te]
        reports.extend([{"task": task, "model": "multitask_gp", **metrics(y, means[te])},
                        {"task": task, "model": "single_task_gp", **metrics(y, single_predictions)}])
        pd.DataFrame({"row_id": frame.iloc[test].row_id.to_numpy()[te], "observed": y,
                      "predicted": single_predictions}).to_csv(output / f"single_{task}.csv", index=False)
    covariance, correlation, raw_covariance = model.covariance()
    for name, values in [("task_covariance_standardized", covariance), ("task_correlation", correlation),
                         ("task_covariance_response_units", raw_covariance)]:
        pd.DataFrame(values, index=model.labels, columns=model.labels).to_csv(output / f"{name}.csv")
    write_json(output / "target_scaling.json", model.scales)
    write_json(output / "metrics.json", reports)
    joblib.dump({"encoder": encoder, "model": model}, output / "multitask_model.joblib")


def explain(frame, cfg, output):
    import shap
    seed = cfg.get("seed", 42)
    train, test = grouped_split(frame, seed, cfg.get("test_size", 0.25), cfg.get("group_by", "formulation"))
    split_record(frame, train, test, output)
    y = target_values(frame, cfg["target"], cfg.get("clip_viability", False))
    encoder = FeatureEncoder(cfg.get("features", "experimental"))
    x_train, x_test = encoder.fit_transform(frame.iloc[train]), encoder.transform(frame.iloc[test])
    model = fit_model("rf", x_train, y[train], seed)
    # Explicit path-dependent SHAP semantics without a background dataset.
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
    values = np.asarray(explainer.shap_values(x_test, check_additivity=True))
    if values.shape != x_test.shape:
        raise ValueError(f"Unexpected SHAP shape {values.shape}")
    reconstructed = float(np.asarray(explainer.expected_value).reshape(-1)[0]) + values.sum(axis=1)
    prediction = model.predict(x_test)
    if not np.allclose(reconstructed, prediction, rtol=1e-5, atol=1e-7):
        raise ValueError("SHAP additivity check failed")
    importance = np.abs(values).mean(axis=0)
    normalization = importance.max()
    pd.DataFrame({"feature": encoder.names(), "mean_abs_shap": importance,
                  "normalized_shap_max": importance/normalization if normalization > 0 else np.zeros_like(importance),
                  "rf_impurity_importance": model.feature_importances_}).sort_values(
                      "mean_abs_shap", ascending=False).to_csv(output / "feature_importance.csv", index=False)
    detail = pd.DataFrame(values, columns=encoder.names())
    detail.insert(0, "row_id", frame.iloc[test].row_id.to_numpy())
    detail.to_csv(output / "shap_values.csv", index=False)
    write_json(output / "explanation.json", {"target": cfg["target"], "explained_partition": "test",
               "method": "TreeExplainer tree_path_dependent", "expected_value": float(np.asarray(explainer.expected_value).reshape(-1)[0]),
               "max_additivity_error": float(np.max(np.abs(reconstructed-prediction))), **metrics(y[test], prediction)})
    joblib.dump({"encoder": encoder, "model": model}, output / "rf_model.joblib")


def run_config(config_path):
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    resolve = lambda value: (config_path.parent / value).resolve()
    output = resolve(cfg["output"])
    if output.exists():
        raise FileExistsError(f"Use a new run directory; refusing to overwrite {output}")
    input_path = resolve(cfg["data"])
    frame = pd.read_csv(input_path)
    inputs = {"data": {"path": str(input_path), "sha256": file_hash(input_path)}}
    candidates = None
    if cfg["workflow"] == "screen":
        candidate_path = resolve(cfg["candidates"])
        candidates = pd.read_csv(candidate_path)
        inputs["candidates"] = {"path": str(candidate_path), "sha256": file_hash(candidate_path)}
    output.mkdir(parents=True)
    packages = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "torch", "gpytorch", "botorch", "shap", "rdkit"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    repo = Path(__file__).resolve().parents[2]
    git = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    source_hashes = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
    record = {"config": cfg, "config_sha256": file_hash(config_path), "inputs": inputs,
              "python": platform.python_version(), "packages": packages,
              "git_commit": git.stdout.strip() if git.returncode == 0 else None,
              "source_sha256": source_hashes, "status": "running"}
    write_json(output / "run.json", record)
    captured = []
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            if cfg["workflow"] == "screen":
                screen(frame, candidates, cfg, output)
            elif cfg["workflow"] in ("benchmark", "multitask", "explain"):
                globals()[cfg["workflow"]](frame, cfg, output)
            else:
                raise ValueError(f"Unknown workflow {cfg['workflow']}")
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "run.json", record)
        raise
    warning_records = sorted({(w.category.__name__, str(w.message)) for w in captured})
    record["warnings"] = [{"category": category, "message": message} for category, message in warning_records]
    record["status"] = "complete_with_warnings" if warning_records else "complete"
    if warning_records:
        print(f"Completed with {len(warning_records)} warning types/messages; inspect run.json before interpreting results.")
    write_json(output / "run.json", record)
    return output
