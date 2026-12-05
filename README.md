# mRNA delivery formulation modeling

A structured research codebase for comparing formulation featurizations and machine-learning models, transferring information between assays with multitask Gaussian processes, prioritizing candidates with expected improvement (EI), and interpreting random forests with SHAP.

This project models **delivery formulations**, not mRNA nucleotide sequences. It provides a maintained implementation of workflows associated with the collaborative study cited below. It is not an exact reproduction package for the publication's figures or numerical results.

## Workflows

| Capability | Implementation |
|---|---|
| Feature/model comparison | One-hot, supplied chemical and experimental descriptors with GP, RF and MLP models |
| Assay transfer | Multitask GP with learned task covariance/correlation and matched single-task baselines |
| Candidate prioritization | Single-task GP with equal-weight transfection/viability objective and expected improvement |
| Interpretation | Held-out RF SHAP values and separately labeled impurity importance |
| Structure-derived features | Optional RDKit descriptors from an explicit amine-to-SMILES mapping |

## Repository layout

```text
src/mrna_ml/          Data adapters, features, models, acquisition and workflows
configs/             Synthetic examples and templates for local research inputs
notebooks/           Tutorials using the package API
examples/synthetic/  Fictional data for portable examples
data/experimental/   Attributed experimental CSVs and source hashes
tests/               Numerical and workflow checks
docs/                Data contracts, methods and validation scope
scripts/             Synthetic fixture generation and tutorial verification
```

## Feature sets

| Name | Features |
|---|---|
| `onehot` | Amine and corona one-hot encodings, mRNA dose and N/P ratio |
| `cheminformatics` | Supplied cLogP, molecular volume and pKa, plus corona, dose and N/P ratio |
| `experimental` | The six-feature SHAP set: cLogP, molecular volume, pKa, micelle size, log micelleplex size and binding strength |
| `combined` | The six-feature set plus corona, dose and N/P ratio, for assay-transfer experiments |
| `rdkit` | Optional structural baseline from a supplied SMILES mapping, plus formulation conditions |

The “experimental descriptors” set mixes computed and experimentally measured descriptors. Measured descriptors must be available at screening time. No unknown experimental property or amine structure is inferred. The `rdkit` baseline is distinct from the supplied chemical descriptors; RDKit LogP is not automatically the source's protonated cLogP.

## Installation

Use Python 3.11 or 3.12 in a dedicated environment. Direct dependency versions are pinned in `pyproject.toml` for the supported implementation. This is not a cross-platform, transitive lockfile.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[all]'
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. CPU execution is sufficient for these small datasets. For only RF/NN comparisons, install `-e .`; add `[gp]`, `[explain]` or `[chem]` for the optional workflows. An editable install makes `mrna-ml` available. If a managed Windows policy blocks the generated executable, replace `mrna-ml` with `python -m mrna_ml.cli` in every command below.

## Run a synthetic example

The fixtures are generated test data with fictional amine labels, not experimental observations or proposed experimental designs. All output directories are ignored by Git.

```bash
mrna-ml run configs/synthetic_benchmark.json
mrna-ml run configs/synthetic_screen.json
mrna-ml run configs/synthetic_multitask.json
mrna-ml run configs/synthetic_shap_optimem.json
```

Each command uses a fresh output directory. To repeat an experiment, change `output` in a copied config; the runner refuses to overwrite an existing run. Paths inside JSON configurations are relative to the configuration file.

## Run with the experimental data

The two experimental CSVs are included unchanged in [data/experimental](data/experimental/README.md), with study attribution and source hashes. Prepare the canonical tables from a fresh clone:

```bash
mrna-ml prepare --optimem data/experimental/Diblock_Micelles_ML_Raw_Data.csv --serum data/experimental/serum-invivo-data.csv --output data/local/prepared
```

For your own experiments, replace those paths with compatible CSV inputs. The adapter refuses to overwrite an existing prepared directory; reuse it or choose a new output path and update your configs. Preparation preserves replicate rows, source response values and source hashes, and produces canonical OptiMEM/serum tables plus a long-form task table.

```bash
mrna-ml run configs/benchmark.json
mrna-ml run configs/multitask.json
mrna-ml run configs/shap_optimem.json
mrna-ml run configs/shap_serum.json
```

Read [data contracts](docs/data.md) before using a different table or changing units.

## Candidate screening objective

Select the target in the screening JSON configuration. Both options maximize a scalar objective:

```text
balanced:             0.5 * transfection_fraction + 0.5 * viability_fraction
effective_efficiency: transfection_fraction * viability_fraction
```

Both quantities must use the same fraction scale (not a mixture of percent and fraction). Control-normalized viability may exceed one. Values are preserved by default; `clip_viability: true` explicitly caps viability at one. The product matches the source `Effective Efficiency` values within rounding precision; it is recomputed from the responses so clipping is applied consistently. The average remains the default.

Provide a canonical candidate table at the path in `configs/screen.json`, then run:

```bash
mrna-ml run configs/screen.json                       # equal-weight average
mrna-ml run configs/screen_effective_efficiency.json  # product objective
```

A candidate-free setup check is available with `mrna-ml run configs/synthetic_screen_effective_efficiency.json`, which uses the bundled fictional candidate table.

The workflow refits a GP to all supplied labeled data and ranks unobserved formulations by analytic EI. It exports candidate IDs, posterior means, latent standard deviations and EI, and records the incumbent/direction/weights policy. Known formulations are excluded. Candidate structures, feasibility bounds and experimental descriptors must be supplied; the candidate library is an explicit user input. See [methods](docs/methods.md) for assumptions and uncertainty interpretation.

## Outputs and reproducibility

- `run.json`: resolved configuration, input hashes, package versions, source hashes, Git revision and warnings.
- `split.csv`: exact train/test row IDs and formulation IDs.
- `metrics.json` and prediction CSVs: held-out comparisons where applicable.
- `task_covariance_standardized.csv`, `task_covariance_response_units.csv`, `task_correlation.csv`: learned task relationships with explicit labels.
- `ranked_candidates.csv`: EI scores and posterior uncertainty.
- `feature_importance.csv`, `shap_values.csv`: SHAP and RF impurity importance, labeled separately.
- Local `.joblib` model/encoder snapshots: load only artifacts you trust; they are not portable across arbitrary library versions.

Replicates of a formulation stay in the same partition, including across tasks. Feature transforms and target scaling are fitted only on training data. A single held-out split is a development comparison, not a final model-selection/generalization claim.

## Related publication

Sidharth Panda, Ella J. Eaton, Praveen Muralikrishnan, Erin M. Stelljes, Davis Seelig, Michael C. Leyden, Alexandria K. Gilkey, Jackson T. Barnes, David V. Morrissey, Sapna Sarupria, Branden S. Moriarity, and Theresa M. Reineke. **Machine Learning Reveals Amine Type in Polymer Micelles Determines mRNA Binding, In Vitro, and In Vivo Performance for Lung-Selective Delivery.** *JACS Au* **5**(4), 1845–1861 (2025). [DOI: 10.1021/jacsau.5c00084](https://doi.org/10.1021/jacsau.5c00084).

This citation identifies the related collaborative study. Current model choices and evaluation protocols are documented in [methods](docs/methods.md); they should not be assumed to match every analysis in the paper. See [references.bib](references.bib).

## Tutorials and validation

The four [tutorial notebooks](notebooks/README.md) use synthetic fixtures and the same package/configuration API as the CLI. They cover benchmarking, GP screening, multitask covariance and RF SHAP. Install `.[all,tutorials]` to open them in Jupyter. Run all tutorial code without a notebook server using `python scripts/check_tutorials.py`.

See [validation](docs/validation.md) for executed checks and limitations. Synthetic execution checks software behavior; it does not establish predictive performance on experimental data. Research configurations use the bundled experimental CSVs after preparation; real candidate screening requires your own candidate table and its descriptors or structures.

## License and citation

Software is available under the [MIT License](LICENSE). Retain its copyright and license notice when redistributing the code. Academic citation is appreciated, not required by the software license; use [references.bib](references.bib) for the associated study. The software license excludes the bundled experimental CSVs, publication, external datasets and dependencies; see the [data attribution and terms](data/experimental/README.md).
