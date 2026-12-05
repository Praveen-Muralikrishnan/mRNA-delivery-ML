"""Explicit adapters for source tables; never infer missing measurements."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

FORMULATION = ["corona", "amine", "payload_ug", "np_ratio"]
COMMON = {
    "Corona length": "corona", "Amine": "amine", "N/P": "np_ratio",
    "µg mRNA": "payload_ug", "μg mRNA": "payload_ug", "�g mRNA": "payload_ug",
    "Transfection Efficiency": "transfection", "Viability": "viability",
    "Effective Efficiency": "reported_effective_efficiency",
    "pKa": "pka", "Micelle Size": "micelle_size", "GFP MFI": "gfp_mfi",
}
ALIASES = {
    "optimem": {
        "cLog P (Protonated)": "clogp", "Volume (Å3)": "molecular_volume",
        "Volume (�3)": "molecular_volume", "Binding Strength": "binding_strength",
        "Micelleplex Size (OptiMEM)": "micelleplex_size",
    },
    "serum": {
        "cLogP": "clogp", "Molecular Volume": "molecular_volume",
        "Relative Binding Strength": "binding_strength",
        "Micelleplex Size": "micelleplex_size", "Serum Performance": "serum_performance",
        "In Vivo Activity": "in_vivo_activity",
    },
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def formulation_keys(frame):
    missing = set(FORMULATION) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing formulation fields: {sorted(missing)}")
    if frame[FORMULATION].isna().any().any():
        raise ValueError("Missing formulation identifiers are not allowed")
    return frame[FORMULATION].apply(
        lambda row: "|".join(str(row[c]).strip() if c in ("corona", "amine")
                             else format(float(row[c]), ".12g") for c in FORMULATION), axis=1)


def read_source_table(path, assay):
    """Map original CSV headers, preserve raw response values and replicate rows."""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    frame = frame.rename(columns={**COMMON, **ALIASES[assay]})
    required = FORMULATION + ["transfection", "viability", "clogp", "molecular_volume",
                              "pka", "micelle_size", "micelleplex_size", "binding_strength"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Unrecognized/missing columns: {sorted(missing)}")
    numeric = [c for c in required if c not in ("corona", "amine")]
    numeric += [c for c in ("serum_performance", "in_vivo_activity", "reported_effective_efficiency") if c in frame]
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Source contains missing or non-finite required values")
    frame["assay"] = assay
    frame["row_id"] = [f"{assay}:{i}" for i in range(len(frame))]
    frame["formulation_id"] = formulation_keys(frame)
    return frame


def target_values(frame, target, clip_viability=False):
    """Composite objectives use fraction-scale responses, not min-max scaling."""
    if target in ("balanced", "effective_efficiency"):
        transfection = frame["transfection"].to_numpy(dtype=float)
        viability = frame["viability"].to_numpy(dtype=float)
        if not (np.isfinite(transfection).all() and np.isfinite(viability).all()):
            raise ValueError("Composite objectives require finite responses before clipping")
        if np.any((transfection < 0) | (transfection > 1)) or np.any(viability < 0):
            raise ValueError("Composite objectives require fraction-scale nonnegative responses")
        if clip_viability:
            viability = np.minimum(viability, 1.0)
        values = (0.5 * transfection + 0.5 * viability if target == "balanced"
                  else transfection * viability)
    elif target == "log_in_vivo_activity":
        raw = frame["in_vivo_activity"].to_numpy(dtype=float)
        if np.any(raw <= 0):
            raise ValueError("In-vivo activity must be positive for natural log")
        values = np.log(raw)
    else:
        values = frame[target].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Missing/non-finite target values for {target}; no target imputation")
    return values


def as_tasks(optimem, serum):
    pieces = []
    for frame, task, target in [
        (optimem, "optimem_transfection", "transfection"),
        (serum, "serum_performance", "serum_performance"),
        (serum, "log_in_vivo_activity", "log_in_vivo_activity"),
    ]:
        part = frame.copy()
        part["task"] = task
        part["response"] = target_values(part, target)
        part["row_id"] = part.row_id + ":" + task
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)
