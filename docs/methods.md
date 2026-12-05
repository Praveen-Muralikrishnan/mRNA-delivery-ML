# Modeling and interpretation

## Common preprocessing and evaluation

Numeric features use a training-fitted MinMaxScaler; categorical features use one-hot encoding with unknown categories rejected. Test/candidate values outside training ranges are not clipped. No target enters the feature matrices. A fixed group split is shared across feature/model comparisons; different one-hot dimensions and measurement availability still change model capabilities.

RF uses 500 trees, minimum leaf size two and seed 42 by default. The MLP has ReLU hidden layers `(64, 32)`, L-BFGS optimization, L2 penalty 0.01, and training-fitted target standardization. Iteration limits are configurable. Convergence warnings are recorded; a produced prediction is not proof of converged optimization.

## Single-task GP and EI

SingleTaskGP uses a scaled ARD Matérn-5/2 kernel and standardized target. Features are transformed outside the model. Predicted means and latent standard deviations are returned on the objective's original scale through the outcome transform.

For maximization, with best observed objective `f_best` and exploration margin `xi >= 0`:

```text
improvement = mean - f_best - xi
z = improvement / std
EI = improvement * Phi(z) + std * phi(z)
```

At zero variance the limit is `max(improvement, 0)`. Minimization reverses the mean/incumbent difference. The default `balanced` objective fits one GP to the equal-weight arithmetic average of observed transfection and viability. The `effective_efficiency` option instead fits one GP to their product. Both use fraction-scale inputs; optional viability clipping is applied before combining responses. The product is computed per observation, not by multiplying independently predicted GP means. EI and its incumbent are evaluated on the chosen objective scale; scores across objectives are not directly comparable. It does not fit independent GPs and incorrectly add their standard deviations.

EI here is ordinary analytic single-point EI with a best-observed incumbent and latent variance. It is not noisy EI, multiobjective/hypervolume optimization, batch optimization or a guarantee of experimental improvement. Noisy assay measurements may favor a noisy-EI method or a different incumbent; that would be an explicitly new extension.

## Multitask GP

MultiTaskGP uses an intrinsic coregionalization model:

```text
K((x,t),(x',t')) = k_Matern(x,x') * B[t,t']
```

Each task's response is standardized with its own training mean and standard deviation; the integer task index is never numerically scaled with molecular features. A learned full-rank task factor and separate spatial-kernel amplitude define the covariance at equal inputs. Exported standardized covariance includes that amplitude; response-unit covariance rescales it with task standard deviations. Correlation divides by the covariance diagonal standard deviations.

These matrices are learned model parameters, not empirical Pearson correlations, posterior covariances between arbitrary test points, causal relationships, or guarantees of useful transfer. The comparison fits single-task baselines using only the corresponding training task and evaluates them on the same held-out groups.

## RF explanations

TreeExplainer uses explicit `tree_path_dependent` semantics with raw RF output. Mean absolute SHAP is aggregated over held-out rows, and additivity is checked against RF predictions. Max-normalized SHAP supports comparison of relative feature magnitudes within a run; it is not a probability or cross-study effect size. The exported impurity-based RF importance is labeled separately.

Correlated chemical/experimental descriptors can share or redistribute importance. SHAP explanations are model-specific associations, not causal evidence. The package exports numerical explanation tables.

## Implementation references

- [BoTorch model documentation](https://botorch.org/docs/models/)
- [GPyTorch multitask examples](https://docs.gpytorch.ai/en/stable/examples/03_Multitask_Exact_GPs/index.html)
- [SHAP TreeExplainer API](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

The package pins BoTorch 0.13.0 and GPyTorch 1.14 because task-kernel APIs change between versions. Verify covariance extraction before upgrading.
