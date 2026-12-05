# Project maintenance

- Maintain one package organized by scientific capability. Document current methods accurately; do not claim exact publication reproduction. Keep personal research history outside this repository.
- Keep original research files outside this checkout unchanged. The user authorized the two attributed CSVs under data/experimental. Do not add other experimental inputs, generated runs, model snapshots or publication PDFs without explicit user instruction.
- Screening supports equal-weight fraction-scale transfection/viability (balanced, default) and their product (effective_efficiency). Clipping viability is an explicit option, not an implicit data-cleaning step.
- Fit preprocessing only on training data. Preserve group-disjoint formulation replicates across tasks. Keep target responses out of features.
- Do not invent amine SMILES, experimental descriptors, candidate libraries, unverified architectures or performance metrics.
- Use synthetic fixtures for portable tests. Run `python -m unittest discover -s tests -v` after model/workflow changes. Keep warnings and dependency versions in run records.
- Changes to task-kernel APIs, normalization, feature definitions or target scaling require corresponding method documentation and numerical tests.
- Commit/push only when requested.
