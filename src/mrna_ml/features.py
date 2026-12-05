"""Train-fitted feature encoders and explicit chemistry descriptors."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

DESCRIPTORS = ["clogp", "molecular_volume", "pka", "micelle_size",
               "log_micelleplex_size", "binding_strength"]
SETS = {
    "onehot": (["payload_ug", "np_ratio"], ["corona", "amine"]),
    "cheminformatics": (["clogp", "molecular_volume", "pka", "payload_ug", "np_ratio"], ["corona"]),
    "experimental": (DESCRIPTORS, []),
    "combined": (DESCRIPTORS + ["payload_ug", "np_ratio"], ["corona"]),
    "rdkit": (["rdkit_molwt", "rdkit_logp", "rdkit_tpsa", "rdkit_hbd", "rdkit_hba",
               "rdkit_rotatable", "payload_ug", "np_ratio"], ["corona"]),
}


class FeatureEncoder:
    def __init__(self, name):
        if name not in SETS:
            raise ValueError(f"Unknown feature set: {name}")
        self.name = name
        self.numeric, self.categorical = SETS[name]
        transformers = [("numeric", MinMaxScaler(), self.numeric)]
        if self.categorical:
            transformers.append(("category", OneHotEncoder(sparse_output=False, handle_unknown="error"), self.categorical))
        self.transformer = ColumnTransformer(transformers, verbose_feature_names_out=False)

    def _frame(self, frame):
        frame = frame.copy()
        if "log_micelleplex_size" in self.numeric:
            raw = frame["micelleplex_size"].to_numpy(dtype=float)
            if np.any(raw <= 0):
                raise ValueError("Micelleplex size must be positive")
            frame["log_micelleplex_size"] = np.log(raw)
        needed = self.numeric + self.categorical
        if frame[needed].isna().any().any():
            raise ValueError("Features contain missing values; supply measured/calculated descriptors")
        if not np.isfinite(frame[self.numeric].to_numpy(dtype=float)).all():
            raise ValueError("Features must be finite")
        return frame

    def fit_transform(self, frame):
        return np.asarray(self.transformer.fit_transform(self._frame(frame)), dtype=float)

    def transform(self, frame):
        return np.asarray(self.transformer.transform(self._frame(frame)), dtype=float)

    def names(self):
        return self.transformer.get_feature_names_out().tolist()


def add_rdkit_features(frame, mapping):
    """Mapping must explicitly contain amine and smiles; never guess A1–A10 structures."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    if mapping.amine.duplicated().any() or mapping[["amine", "smiles"]].isna().any().any():
        raise ValueError("Provide one nonempty SMILES mapping per amine")
    descriptors = []
    for row in mapping.itertuples():
        molecule = Chem.MolFromSmiles(row.smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES for {row.amine}")
        descriptors.append({"amine": row.amine, "rdkit_molwt": Descriptors.MolWt(molecule),
                            "rdkit_logp": Descriptors.MolLogP(molecule), "rdkit_tpsa": Descriptors.TPSA(molecule),
                            "rdkit_hbd": Descriptors.NumHDonors(molecule), "rdkit_hba": Descriptors.NumHAcceptors(molecule),
                            "rdkit_rotatable": Descriptors.NumRotatableBonds(molecule)})
    result = frame.merge(pd.DataFrame(descriptors), on="amine", how="left", validate="many_to_one", sort=False)
    if result.filter(like="rdkit_").isna().any().any():
        raise ValueError("A supplied amine has no SMILES mapping")
    return result
