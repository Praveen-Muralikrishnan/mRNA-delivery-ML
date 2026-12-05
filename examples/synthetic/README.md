# Synthetic test fixtures

These fictional formulation tables were generated with a fixed seed to exercise software paths. `demo_0`–`demo_5` are not the paper's amine identifiers, and the values are not experimental measurements. Candidate rows test ranking and do not define a feasible research design space.

`formulations.csv` contains two replicate rows for each combination of six fictional amines, two corona categories and two N/P ratios. `tasks.csv` contains two deliberately related synthetic responses. `candidates.csv` uses a different N/P ratio so the screening exclusion logic can distinguish known formulations.

No performance metric or task covariance computed from these fixtures is a scientific result.

Regenerate the CSVs with `python scripts/make_synthetic_data.py --output runs/new_synthetic_fixtures` from the repository root. The destination must not already exist.
