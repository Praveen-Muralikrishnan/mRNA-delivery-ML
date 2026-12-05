# Validation record — 2026-12-05

## Clean installation and package checks

A fresh isolated virtual environment on Windows, Python 3.12.3, installed CPU PyTorch 2.5.1 and this package with the `all` extra. Installation did not reuse the existing scientific environment's site-packages. `pip check` reported no broken requirements. A distributable wheel built successfully; its contents were inspected for unintended data and notebook artifacts.

The Python module CLI (`python -m mrna_ml.cli --help`) passed. The generated console executable was blocked by the validation machine's Windows application-control policy; the documented module invocation is the supported fallback. This is distinct from a package import failure.

Direct scientific dependencies are pinned in `pyproject.toml`. Transitive dependencies are resolved by pip; this is not a complete cross-platform lockfile or a bitwise reproducibility guarantee. Python 3.11 and Linux are supported targets but were not executed during this local check.

## Numerical and workflow tests

All 14 tests passed in the isolated environment. Coverage includes:

- Equal-weight and product objectives, explicit viability clipping, and rejection of non-finite inputs before clipping.
- Bundled experimental source hashes, CSV adaptation, and agreement of the product with the reported effective efficiency within 1e-7.
- Product-objective GP screening, correct incumbent and recomputed EI consistency.
- Analytic EI limits, direction and invalid uncertainty rejection.
- Group-disjoint formulation/replicate splits and training-only transforms.
- GP posterior uncertainty and multitask covariance symmetry, positive semidefiniteness, correlation and response-unit scaling.
- RF/MLP execution, held-out SHAP additivity, known-candidate exclusion and EI ordering.
- Explicit RDKit mapping and deterministic synthetic fixture generation.

All code cells in the four tutorial notebooks executed successfully using the installed package: nine feature/model comparisons, GP screening, multitask/single-task comparison, and RF SHAP. Notebook outputs remain empty in the repository. The headless checker executes Python cells; interactive Jupyter rendering and the optional JupyterLab installation were not tested.

The GitHub Actions workflow is configured to run the tests and tutorial checker on Linux. Its remote execution remains to be verified after publication.

## Publication files

The candidate Git file list contains source, configurations, documentation, tests, synthetic examples and the attributed experimental CSVs. The two authorized experimental CSVs and their attribution/provenance are included. Prepared tables, local model snapshots, generated runs and environments remain ignored. A pattern-based scan found no credential patterns or machine-specific absolute paths in the publication files. Markdown relative links resolve and notebooks contain no saved outputs. Pattern scanning is not an exhaustive security audit.

## Scientific scope and warnings

Limited-iteration MLP runs emitted convergence warnings. BoTorch/NumPy and PyTorch emitted deprecation warnings. Configured runs retain these in `run.json` as `complete_with_warnings`; execution success does not establish optimizer convergence.

Validation establishes executable workflows and numerical invariants, not publication-result reproduction, definitive predictive performance, or prospective experimental improvement. Actual candidate screening requires a user-supplied candidate library and the descriptors or verified structures used by the selected feature set. Synthetic rankings and correlations are demonstrations of software behavior only.

## Experimental-data and objective update

The CLI prepared both bundled source CSVs successfully in a new temporary directory. Both synthetic screening JSON configurations (balanced and effective_efficiency) completed, ranking six fictional candidates each. Existing local inputs and generated results were not overwritten. EI retains the same acquisition formula; the selected scalar response, incumbent and posterior units change with the target.
