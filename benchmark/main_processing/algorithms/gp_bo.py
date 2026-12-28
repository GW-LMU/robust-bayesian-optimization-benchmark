"""GP_BO: Standard-GP-BO als Referenzverfahren (BoTorch SingleTaskGP + LCB).

Enthaelt ausserdem die gemeinsamen Bausteine der BoTorch-Verfahren (GP_BO, RP_BO,
STABLEOPT): Kernel mit dimensionsskaliertem LogNormal-Prior (Hvarfner et al. 2024),
Likelihood, Posterior-Funktionen und Ausgabe der Hyperparameter.
"""

import math

import numpy as np
import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.analytic import LogExpectedImprovement, UpperConfidenceBound
from botorch.optim import optimize_acqf
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood

from main_processing.scenarios.prior_error import fit_with_prior_error

try:
    from botorch.models.utils.gpytorch_modules import (
        get_covar_module_with_dim_scaled_prior,
        get_gaussian_likelihood_with_lognormal_prior,
    )
except ImportError:
    # botorch < 0.12: identischer Nachbau (Hvarfner et al. 2024, wie in botorch 0.12)
    from gpytorch.constraints import GreaterThan
    from gpytorch.kernels import RBFKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.priors import LogNormalPrior

    def _lognormal_mode(loc, scale):
        return math.exp(loc - scale ** 2)

    def get_covar_module_with_dim_scaled_prior(ard_num_dims):
        loc, scale = math.sqrt(2) + 0.5 * math.log(ard_num_dims), math.sqrt(3)
        return RBFKernel(
            ard_num_dims=ard_num_dims,
            lengthscale_prior=LogNormalPrior(loc=loc, scale=scale),
            lengthscale_constraint=GreaterThan(
                2.5e-2, transform=None, initial_value=_lognormal_mode(loc, scale)),
        )

    def get_gaussian_likelihood_with_lognormal_prior():
        return GaussianLikelihood(
            noise_prior=LogNormalPrior(loc=-4.0, scale=1.0),
            noise_constraint=GreaterThan(
                1e-4, transform=None, initial_value=_lognormal_mode(-4.0, 1.0)),
        )


_MATERN_NU = {"Matern52_ARD": 2.5, "Matern32_ARD": 1.5}


def get_covar_module(kernel, ard_num_dims):
    """GPyTorch-Kernel zu einem Kernel-Namen aus config.ALGORITHM_CONFIGS."""
    # Kernel-Name aus config.ALGORITHM_CONFIGS -> GPyTorch-Kernel. Alle Varianten mit
    # ARD und demselben dimensionsskalierten LogNormal-Prior auf die Laengenskalen
    if kernel == "RBF_ARD":
        return get_covar_module_with_dim_scaled_prior(ard_num_dims=ard_num_dims)
    if kernel not in _MATERN_NU:
        raise ValueError(f"Unbekannter Kernel: {kernel} (erlaubt: RBF_ARD, {', '.join(_MATERN_NU)})")
    from gpytorch.constraints import GreaterThan
    from gpytorch.kernels import MaternKernel
    from gpytorch.priors import LogNormalPrior

    loc, scale = math.sqrt(2) + 0.5 * math.log(ard_num_dims), math.sqrt(3)
    return MaternKernel(
        nu=_MATERN_NU[kernel],
        ard_num_dims=ard_num_dims,
        lengthscale_prior=LogNormalPrior(loc=loc, scale=scale),
        lengthscale_constraint=GreaterThan(
            2.5e-2, transform=None, initial_value=math.exp(loc - scale ** 2)),
    )


def posterior_mean_fn(model):
    """Funktion X -> Posterior-Mittelwert auf der Originalskala von y."""
    def mean(X_np):
        X = torch.as_tensor(np.atleast_2d(X_np), dtype=torch.double)
        with torch.no_grad():
            return model.posterior(X).mean.squeeze(-1).cpu().numpy()
    return mean


def posterior_std_fn(model):
    """Funktion X -> Posterior-Standardabweichung der latenten Funktion."""
    # Standardabweichung der latenten Funktion (ohne Beobachtungsrauschen)
    def std(X_np):
        X = torch.as_tensor(np.atleast_2d(X_np), dtype=torch.double)
        with torch.no_grad():
            return model.posterior(X).variance.clamp_min(0).sqrt().squeeze(-1).cpu().numpy()
    return std


def get_hyperparameters(model, prior_offset, kernel, mean_free=None):
    """Geschaetzte Modellparameter als Dict fuer die Ergebnis-CSV."""
    # Alles, was zusammen mit den Trainingsdaten den Posterior eindeutig festlegt.
    # Laengenskalen beziehen sich auf den normierten Eingaberaum [0, 1]^d (Normalize),
    # Rauschen und Mean-Konstante auf standardisierte y-Werte (Standardize).
    # mean_free = frei gefitteter Mittelwert c_hat, mean_constant = verwendeter
    # (bei Prior-Fehler c_hat + delta, siehe scenarios/prior_error.py)
    return {
        "kernel": kernel,
        "lengthscale": model.covar_module.lengthscale.detach().reshape(-1).tolist(),
        "noise": float(model.likelihood.noise.detach().reshape(-1)[0]),
        "mean_free": None if mean_free is None else float(mean_free),
        "mean_constant": float(model.mean_module.constant.detach()),
        "mean_fixed": prior_offset is not None,
        "y_standardize_mean": float(model.outcome_transform.means.detach().reshape(-1)[0]),
        "y_standardize_std": float(model.outcome_transform.stdvs.detach().reshape(-1)[0]),
    }


def run_gaussian_process(train_X, train_Y, dim, acquisition_func, lower_bound, upper_bound, prior_offset=None,
                         *, kernel, beta, num_restarts, raw_samples):
    """Eine BO-Iteration der Standard-GP-BO.

    Rueckgabe: (next_x, acq_value, model_info), wie bei allen run_*()-Funktionen.
    """
    # kernel, beta, num_restarts, raw_samples: aus config.ALGORITHM_CONFIGS["GP_BO"]
    gp_bounds = torch.tensor([[lower_bound] * dim, [upper_bound] * dim], dtype=torch.double)
    model = SingleTaskGP(
        train_X, train_Y,
        covar_module=get_covar_module(kernel, ard_num_dims=dim),
        likelihood=get_gaussian_likelihood_with_lognormal_prior(),
        input_transform=Normalize(d=dim, bounds=gp_bounds),
        outcome_transform=Standardize(m=1),)


    # Mittelwert frei fitten (c_hat); bei Prior-Fehler auf c_hat + delta einfrieren und neu fitten
    mean_free, _ = fit_with_prior_error(model, prior_offset)

    # Minimierung (y = f): EI gegen das kleinste f, LCB = mu - sqrt(beta)*sigma.
    # BoTorch rechnet bei maximize=False intern -LCB und maximiert das.
    if acquisition_func == "EI":
        acqf = LogExpectedImprovement(model, best_f=train_Y.min(), maximize=False)
    elif acquisition_func == "LCB":
        acqf = UpperConfidenceBound(model, beta=beta, maximize=False)
    else:
        raise ValueError(f"Unbekannte Akquisitionsfunktion fuer GausianProzess: {acquisition_func}")


    bounds = torch.tensor([[lower_bound] * dim, [upper_bound] * dim], dtype=torch.double)
    next_x, acq_value = optimize_acqf(
        acqf, bounds=bounds, q=1, num_restarts=num_restarts, raw_samples=raw_samples,
    )

    hyperparameters = get_hyperparameters(model, prior_offset, kernel, mean_free)
    hyperparameters.update({
        "acq_beta": beta if acquisition_func == "LCB" else None,
        "acq_num_restarts": num_restarts,
        "acq_raw_samples": raw_samples,
    })
    return next_x.squeeze(0), acq_value, {
        "posterior_mean": posterior_mean_fn(model),
        "posterior_std": posterior_std_fn(model),
        "hyperparameters": hyperparameters,
    }
