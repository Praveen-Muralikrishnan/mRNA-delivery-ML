"""Gaussian-process and baseline models with explicit hyperparameters."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def fit_model(name, x, y, seed=42, iterations=200):
    if name == "rf":
        model = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                      random_state=seed, n_jobs=1)
        return model.fit(x, y)
    if name == "nn":
        # Compact MLP baseline with training-fitted target scaling.
        model = TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                  solver="lbfgs", alpha=0.01, max_iter=iterations,
                                  random_state=seed), transformer=StandardScaler())
        return model.fit(x, y)
    if name == "gp":
        return SingleGP(seed, iterations).fit(x, y)
    raise ValueError(f"Unknown model: {name}")


class SingleGP:
    def __init__(self, seed=42, iterations=200):
        self.seed, self.iterations = seed, iterations

    def fit(self, x, y):
        import torch
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.kernels import MaternKernel, ScaleKernel
        torch.manual_seed(self.seed)
        self.model = SingleTaskGP(torch.as_tensor(x, dtype=torch.float64),
                                  torch.as_tensor(y, dtype=torch.float64).reshape(-1, 1),
                                  covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=x.shape[1])),
                                  outcome_transform=Standardize(m=1))
        fit_gp(self.model, self.iterations)
        return self

    def predict(self, x, return_std=False):
        import torch
        with torch.no_grad():
            posterior = self.model.posterior(torch.as_tensor(x, dtype=torch.float64), observation_noise=False)
            mean = posterior.mean.squeeze(-1).cpu().numpy()
            std = posterior.variance.clamp_min(0).sqrt().squeeze(-1).cpu().numpy()
        return (mean, std) if return_std else mean


def fit_gp(model, iterations):
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    model.train()
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model),
                    optimizer_kwargs={"options": {"maxiter": iterations}})
    model.eval()


class MultitaskGP:
    """ICM GP with per-task training-only target scaling and explicit task order."""
    def __init__(self, seed=42, iterations=200):
        self.seed, self.iterations = seed, iterations

    def fit(self, x, y, tasks):
        import torch
        from botorch.models import MultiTaskGP
        from gpytorch.kernels import MaternKernel, ScaleKernel
        torch.manual_seed(self.seed)
        self.labels = sorted(set(tasks))
        if len(self.labels) < 2:
            raise ValueError("Multitask GP needs at least two tasks")
        self.scales = {}
        standardized = np.zeros(len(y))
        task_ids = np.zeros(len(y))
        tasks = np.asarray(tasks)
        for i, name in enumerate(self.labels):
            mask = tasks == name
            values = np.asarray(y)[mask]
            if len(values) < 2:
                raise ValueError(f"At least two training measurements required for {name}")
            mean, std = float(values.mean()), float(values.std())
            if std < 1e-12:
                std = 1.0
            self.scales[name] = (mean, std)
            standardized[mask] = (values - mean) / std
            task_ids[mask] = i
        self.model = MultiTaskGP(
            torch.as_tensor(np.column_stack([x, task_ids]), dtype=torch.float64),
            torch.as_tensor(standardized, dtype=torch.float64).reshape(-1, 1),
            task_feature=-1, rank=len(self.labels), outcome_transform=None,
            covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=x.shape[1])))
        fit_gp(self.model, self.iterations)
        return self

    def predict(self, x, tasks):
        import torch
        tasks = np.asarray(tasks)
        if set(tasks) - set(self.labels):
            raise ValueError("Prediction requested for an untrained task")
        ids = np.asarray([self.labels.index(t) for t in tasks])
        with torch.no_grad():
            posterior = self.model.posterior(torch.as_tensor(np.column_stack([x, ids]), dtype=torch.float64))
            means = posterior.mean.squeeze(-1).cpu().numpy()
            stds = posterior.variance.clamp_min(0).sqrt().squeeze(-1).cpu().numpy()
        for name in self.labels:
            mask = tasks == name
            offset, scale = self.scales[name]
            means[mask] = means[mask] * scale + offset
            stds[mask] *= scale
        return means, stds

    def covariance(self):
        # Explicitly targets the pinned BoTorch 0.13 task-kernel API.
        matrix = self.model.task_covar_module.covar_matrix.to_dense().detach().cpu().numpy()
        # Overall kernel amplitude is separate from IndexKernel's task factor.
        covariance = matrix * float(self.model.covar_module.outputscale.detach())
        diagonal = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(diagonal, diagonal)
        scales = np.asarray([self.scales[t][1] for t in self.labels])
        return covariance, correlation, covariance * np.outer(scales, scales)
