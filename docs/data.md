# Data contracts

## Canonical formulation table

| Column | Meaning |
|---|---|
| `row_id` | Unique measurement identifier; replicates have distinct IDs |
| `corona`, `amine` | Formulation categories, preserved as text |
| `payload_ug`, `np_ratio` | mRNA dose in micrograms and N/P ratio |
| `clogp`, `molecular_volume`, `pka` | Supplied chemical descriptors; preserve protonation and volume conventions |
| `micelle_size`, `micelleplex_size`, `binding_strength` | Supplied measured descriptors; preserve source units |
| `transfection`, `viability` | Fraction-scale assay responses, not features |
| `reported_effective_efficiency` | Preserved source product column, where supplied; not a feature |
| `serum_performance`, `in_vivo_activity` | Additional serum-table responses |

The adapter maps known source headers explicitly, including trailing spaces and the damaged microgram/angstrom header characters supported by the source adapters. It rejects missing/non-finite required values. It does not fabricate missing responses, deduplicate replicates or silently impute descriptors.

The OptiMEM adapter selects `Micelleplex Size (OptiMEM)`. The serum adapter selects `Micelleplex Size `. These should not be assumed to have identical measurement conditions. Review assay context before making transfer/generalization claims. Original size units must be confirmed from the experiment documentation before adding new data.

`data/local/prepared/provenance.json` records original input paths/hashes and row counts.

## Grouping and tasks

A formulation key combines corona, amine, dose and N/P ratio. Different replicates share this key. The default group split keeps the key out of both training and testing simultaneously, including when it appears in multiple tasks. `group_by: amine` gives a stronger chemical-identity holdout, but a one-hot model cannot represent unseen amine labels and will reject that configuration at transformation time.

The prepared long table has `task` and `response` columns:

- `optimem_transfection`: raw transfection fraction.
- `serum_performance`: the source serum-performance response, whose experimental definition must be retained.
- `log_in_vivo_activity`: natural log of strictly positive in-vivo activity.

Log-transformed response predictions are reported in log units; exponentiating them is not an unbiased arithmetic-mean estimate.

## Candidate table

Candidates require unique `candidate_id` values, all four formulation fields, and every descriptor used by the selected feature set. Responses are not required. Each formulation must be unique. Already observed formulations are excluded before ranking.

`onehot` candidates must use categories seen in training. Chemical/experimental encoders can represent new amine IDs through supplied descriptors, but this does not establish predictive reliability outside training chemistry. Check feasibility and synthesis constraints before screening; no design-space generator or chemical-validity filter is implied.

The `rdkit` workflow requires a separate CSV containing unique `amine,smiles` mappings:

```bash
mrna-ml chemistry --data data/local/prepared/optimem.csv --mapping data/local/amine_smiles.csv --output data/local/optimem_rdkit.csv
```

Apply the same mapping/representation conventions to candidates. Preserve protonation, salt and tautomer choices. RDKit-derived molecular weight/LogP/TPSA/H-bond counts/rotatable bonds form a separate descriptor set; they are not interchangeable with supplied chemical descriptors.

## Local and tracked data

The two authorized experimental CSVs are tracked unchanged under [data/experimental](../data/experimental/README.md), with citation, hashes and attribution terms. Synthetic fixtures are tracked under `examples/synthetic/`. Prepared copies, user-supplied candidate files and generated outputs remain under ignored `data/local/` and `runs/`.

For `target: effective_efficiency`, the package computes transfection × viability from fraction-scale responses. `target: balanced` computes their equal-weight average. Both reject non-finite inputs before clipping and accept `clip_viability: true` to cap viability at one. Neither uses the reported source product as a substitute for missing response measurements.
