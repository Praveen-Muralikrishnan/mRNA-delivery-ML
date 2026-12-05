# Experimental data

These researcher-provided CSVs accompany the formulation-modeling workflows associated with Panda et al., **Machine Learning Reveals Amine Type in Polymer Micelles Determines mRNA Binding, In Vitro, and In Vivo Performance for Lung-Selective Delivery**, *JACS Au* 5(4), 1845–1861 (2025). [Paper and Supporting Information](https://doi.org/10.1021/jacsau.5c00084). Full citation: [references.bib](../../references.bib).

| File | Assay context | Rows |
|---|---|---:|
| `Diblock_Micelles_ML_Raw_Data.csv` | OptiMEM formulation measurements | 180 |
| `serum-invivo-data.csv` | Serum and in-vivo responses; replicate rows retained | 30 |

The contributing researcher confirmed that these experimental data are available in the paper and authorized their inclusion. These are unchanged local CSV exports supplied by the researcher, not files downloaded from the publisher. [provenance.json](provenance.json) records SHA-256 hashes and row counts. Original headers, units, rounding and encoding are preserved. Do not infer byte-for-byte equivalence with publisher supplementary files.

The source `Effective Efficiency` column agrees with transfection × viability within an absolute tolerance of 1e-7. The package computes that product from the response columns and retains the reported column separately as `reported_effective_efficiency`. Viability values above one are retained unless clipping is explicitly requested.

## Attribution and terms

Credit the collaborative study when using these measurements. These experimental data are excluded from the repository's MIT software license; no additional data license is granted here. The linked publication is distributed under CC BY-NC-ND 4.0; consult its publisher notices for the paper and supporting materials. Inclusion in this repository does not relicense those materials under MIT.

## Preparation

From the repository root:

```bash
python -m mrna_ml.cli prepare --optimem data/experimental/Diblock_Micelles_ML_Raw_Data.csv --serum data/experimental/serum-invivo-data.csv --output data/local/prepared
```

Prepared tables and generated run outputs remain ignored. See [data contracts](../../docs/data.md) for headers, transforms, grouping and candidate requirements.
