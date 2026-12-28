"""AIRBO-Variante (Yang, Lyu, Lyu, Chen 2023, NeurIPS - "Efficient Robust Bayesian
Optimization for Arbitrary Uncertain inputs") fuer die verteilte Pipeline.

Eigenstaendige, kompakte Neuimplementierung nach den Formeln im Paper (nicht
der schwergewichtige GPyTorch-Produktionscode aus huawei-noah/HEBO/AIRBO, der
eine eigene ExactGP-Unterklasse mit Latent-Mapping-MLP, Batch-Nystroem-Kernel
ueber mehrere Module umfasst und nicht in das einheitliche run_*()-Schema
dieses Projekts passt). Diese Version implementiert den fachlichen Kern:

  - MMD-Kernel ueber Eingabeverteilungen statt exakten Punkten (Sec. 3.1,
    Gl. 8/9): k_hat(P,Q) = s * exp(-alpha * MMD^2(P,Q)), Basiskernel RBF-ARD
  - Nystroem-Approximation der Kernel-Mean-Embeddings (Sec. 3.2, Gl. 12),
    reduziert die Kosten von O(m^2) auf O(m*h) mit h << m
  - Hyperparameter (Laengenskalen des Basiskernels, alpha, Outputscale s,
    Beobachtungsrauschen, konstanter Prior-Mittelwert) per (MAP-)Marginal-
    Likelihood gelernt (Sec. 3.1; Mittelwert wie ConstantMean im Original-Code)
  - GP-Posterior ueber diesen Kernel (Gl. 10/11) + LCB-Akquisition (Gl. 15 in
    Minimierungs-Form; das Paper maximiert die UCB)

Eingabeunsicherheit: um jeden beobachteten (bzw. vorgeschlagenen) Punkt x liegt
P_x = N(x, noise_std^2 * I), approximiert durch n_cloud_samples Stichproben. Wie
im Paper wird das Modell mit (x, y) trainiert, wobei y im Szenario
stochastic_input an x + xi mit xi ~ P_x - x ausgewertet wurde (siehe
scenarios/stochastic_input.py). noise_std wird vom Runner gesetzt (bekannte
Eingabeverteilung wie im Paper, siehe experiment_runner.py).

Damit der MMD-Kernel deterministisch und positiv semidefinit ist, werden alle
Wolken innerhalb einer Iteration mit denselben Basisstichproben gebildet
(cloud(x) = x + sigma * E, Common Random Numbers) und jede Wolke hat genau EIN
festes Nystroem-Embedding (feste Landmarks). MMD ist dann ein Abstand im RKHS,
exp(-alpha * MMD^2) ein gueltiger Kernel und k_hat(P,P) = s exakt.

Anpassung an die Pipeline: Eingaben auf [0,1]^d normiert (wie Normalize bei
GP_BO), y standardisiert. Der Prior-Mittelwert wird gelernt (c_hat); im Szenario
prior_error wird er auf c_hat + prior_offset eingefroren und die uebrigen
Hyperparameter werden erneut gefittet (wie GP_BO, siehe scenarios/prior_error.py).
"""

import math

import numpy as np
import torch
from botorch.acquisition import AcquisitionFunction
from botorch.optim import optimize_acqf
from botorch.utils.transforms import t_batch_mode_transform

from preprocessing import config

_JITTER = 1e-6                      # Regularisierung der Landmark-Gram-Matrix (Nystroem)
_LENGTHSCALE_MIN = 2.5e-2           # wie GP_BO (normierter Eingaberaum)
_NOISE_MIN = 1e-4                   # wie GP_BO (standardisierte y)


def _rbf(A, B, lengthscale):
    """RBF-ARD-Basiskernel (Gl. 8) zwischen den letzten beiden Achsen von A und B."""
    A = A / lengthscale
    B = B / lengthscale
    sqdist = (A**2).sum(-1)[..., :, None] + (B**2).sum(-1)[..., None, :] - 2 * A @ B.transpose(-1, -2)
    return torch.exp(-0.5 * sqdist.clamp_min(0.0))


def _embeddings(clouds, n_landmarks, lengthscale, use_nystrom):
    """Kernel-Mean-Embeddings der Wolken (b x m x d) als Gewichte a (b x h) auf
    Landmarks Z (b x h x d): mu_P ~ sum_k a_k phi(z_k).
    Nystroem (Gl. 12): a = K_ZZ^+ K_ZX 1 / m mit Z = erste h Stichproben jeder Wolke
    (die Stichproben sind iid, das entspricht einer festen Zufallsauswahl).
    Ohne Nystroem: Z = alle Stichproben, a = 1/m (empirisches Embedding)."""
    m = clouds.shape[1]
    if not use_nystrom or n_landmarks >= m:
        return clouds, torch.full(clouds.shape[:2], 1.0 / m, dtype=clouds.dtype)
    Z = clouds[:, :n_landmarks]
    K_zz = _rbf(Z, Z, lengthscale) + _JITTER * torch.eye(n_landmarks, dtype=clouds.dtype)
    K_zx_mean = _rbf(Z, clouds, lengthscale).mean(-1, keepdim=True)
    return Z, torch.linalg.solve(K_zz, K_zx_mean).squeeze(-1)


def _embedding_inner(Z1, a1, Z2, a2, lengthscale):
    """<mu_i, mu_j>_RKHS fuer alle Paare (i aus 1, j aus 2) -> (b1 x b2)."""
    b1, h1, d = Z1.shape
    b2, h2, _ = Z2.shape
    G = _rbf(Z1.reshape(b1 * h1, d), Z2.reshape(b2 * h2, d), lengthscale).reshape(b1, h1, b2, h2)
    return torch.einsum("ih,ihjk,jk->ij", a1, G, a2)


def _self_inner(Z, a, lengthscale):
    """||mu_i||^2 fuer jede Wolke einzeln -> (b,)."""
    return torch.einsum("bh,bhk,bk->b", a, _rbf(Z, Z, lengthscale), a)


def _lognormal_log_prob(value, loc, scale):
    """Log-Dichte einer LogNormal-Verteilung ohne Konstante, summiert."""
    log_v = torch.log(value)
    return (-log_v - 0.5 * ((log_v - loc) / scale) ** 2).sum()


class CloudLCB(AcquisitionFunction):
    """LCB auf dem MMD-GP (Gl. 15, Minimierungs-Form), negiert, damit optimize_acqf
    (maximiert) argmin_x findet. posterior_fn: U (b x d, normiert) -> (Mittelwert, Varianz)."""

    def __init__(self, posterior_fn, beta, offset):
        super().__init__(model=None)          # kein BoTorch-Modell, der GP steckt in posterior_fn
        self.posterior_fn = posterior_fn
        self.beta = beta
        self.offset = offset

    @t_batch_mode_transform(expected_q=1)
    def forward(self, U):
        mean, var = self.posterior_fn(U.squeeze(-2))
        # clamp: der Gradient von sqrt ist bei 0 nicht endlich
        return -(mean + self.offset - self.beta * var.clamp_min(1e-12).sqrt())


def run_airbo(train_X, train_Y, dim, acquisition_func,
              lower_bound=config.BOUNDS[0], upper_bound=config.BOUNDS[1],
              prior_offset=None, rng=None, *, noise_std, n_cloud_samples, sub_samp_size,
              beta, num_restarts, raw_samples, use_nystrom, fit_max_iter):
    """
    Fuehrt eine Iteration von AIRBO aus (Yang et al. 2023, Algorithmus gemaess
    Sec. 3 + Gl. 15):

        1) fuer jeden bisherigen Beobachtungspunkt eine Stichprobenwolke aus der
           Eingabeunsicherheit P_x bilden (gemeinsame Basisstichproben)
        2) Kernel-Mean-Embeddings (Nystroem, Gl. 12) und MMD-Kernel (Gl. 8/9)
        3) Hyperparameter per Marginal Likelihood lernen, GP-Posterior (Gl. 10/11)
        4) LCB der Kandidatenwolke (Gl. 15, Minimierungs-Form) per L-BFGS-B minimieren,
           wie im Paper (Anhang, S. 17): raw_samples Zufallspunkte + Trainingspunkte
           bewerten, die num_restarts besten lokal verfeinern (wie GP_BO/StableOpt)

    train_X : torch.double, shape [n, dim]
    train_Y : torch.double, shape [n, 1] (Minimierungs-Konvention, y = f)
    dim     : int, Dimension des Suchraums
    prior_offset : float (Szenario prior_error) oder None
    rng     : np.random.Generator fuer Basisstichproben und Startpunkte der Suche (vom Runner pro Wiederholung)
    noise_std : Standardabweichung der Eingabeunsicherheit auf der Originalskala
                (vom Runner gesetzt, siehe experiment_runner.py)
    noise_std, ..., fit_max_iter : aus config.ALGORITHM_CONFIGS["AIRBO"]

    Rueckgabe: (next_x, acq_value, model_info); acq_value ist der LCB-Wert auf der
    standardisierten Modellskala
    """
    if acquisition_func != "LCB":
        raise ValueError(
            f"AIRBO verwendet intern eine feste LCB-Akquisition auf dem MMD-GP-Posterior; "
            f"unbekannte/inkompatible Akquisitionsfunktion: {acquisition_func}"
        )
    if noise_std is None:
        raise ValueError("AIRBO: noise_std muss gesetzt sein (wird im experiment_runner bestimmt).")

    rng = np.random.default_rng() if rng is None else rng
    dtype = torch.double
    width = upper_bound - lower_bound

    # Normierter Eingaberaum [0,1]^d, Eingabeunsicherheit entsprechend skaliert
    U_train = (train_X.detach().to(dtype) - lower_bound) / width
    sigma_u = float(noise_std) / width
    n = U_train.shape[0]

    y_raw = train_Y.squeeze(-1).detach().cpu().numpy()
    # y standardisieren wie bei PROBO/Standardize(m=1)
    y_mean = float(np.mean(y_raw))
    y_std = float(np.std(y_raw, ddof=1)) if n > 1 else 1.0
    if not np.isfinite(y_std) or y_std < 1e-8:
        y_std = 1.0
    y = torch.as_tensor((y_raw - y_mean) / y_std, dtype=dtype)

    # Konstanter Prior-Mittelwert: wie im Original (HEBO/AIRBO, RobustGP:
    # gpytorch ConstantMean) per Marginal Likelihood mitgelernt -> c_hat. Bei
    # Prior-Fehler danach auf c_hat + delta eingefroren und die uebrigen
    # Hyperparameter erneut gefittet (wie GP_BO, siehe scenarios/prior_error.py).
    delta = None if prior_offset is None else float(prior_offset)
    mean_c = torch.zeros((), dtype=dtype, requires_grad=True)

    # 1) Gemeinsame Basisstichproben E ~ N(0, I): cloud(x) = x + sigma * E
    E = torch.as_tensor(rng.normal(size=(n_cloud_samples, dim)), dtype=dtype)

    def clouds_of(U):
        """Stichprobenwolken x + sigma * E um die Punkte U."""
        return U[:, None, :] + sigma_u * E[None, :, :]

    train_clouds = clouds_of(U_train)
    h = min(sub_samp_size, n_cloud_samples)

    # Hyperparameter: param = untere Schranke + exp(raw). Priors wie GP_BO fuer
    # Laengenskalen (dimensionsskaliert) und Rauschen, schwach informativ fuer alpha, s
    ls_loc, ls_scale = math.sqrt(2) + 0.5 * math.log(dim), math.sqrt(3)
    init = {
        "lengthscale": torch.full((dim,), math.exp(ls_loc - ls_scale**2), dtype=dtype),
        "alpha": torch.tensor(1.0, dtype=dtype),
        "outputscale": torch.tensor(1.0, dtype=dtype),
        "noise": torch.tensor(math.exp(-4.0 - 1.0), dtype=dtype),
    }
    lower = {"lengthscale": _LENGTHSCALE_MIN, "alpha": 1e-4, "outputscale": 1e-4, "noise": _NOISE_MIN}
    raw = {k: torch.log(v - lower[k]).clone().requires_grad_(True) for k, v in init.items()}

    def params():
        """Aktuelle Hyperparameter (untere Schranke + exp(raw))."""
        return {k: lower[k] + torch.exp(raw[k]) for k in raw}

    def train_kernel(p):
        """MMD-Kernelmatrix der Trainingswolken samt Embeddings."""
        Z, a = _embeddings(train_clouds, h, p["lengthscale"], use_nystrom)
        S = _embedding_inner(Z, a, Z, a, p["lengthscale"])
        diag = torch.diagonal(S)
        mmd2 = (diag[:, None] + diag[None, :] - 2.0 * S).clamp_min(0.0)
        mmd2 = mmd2 * (1.0 - torch.eye(n, dtype=dtype))      # MMD(P,P) = 0 exakt
        return p["outputscale"] * torch.exp(-p["alpha"] * mmd2), Z, a, diag

    def neg_log_posterior():
        """Zielfunktion der MAP-Schaetzung: negative Marginal Likelihood mit Priors."""
        p = params()
        K, _, _, _ = train_kernel(p)
        K = K + (p["noise"] + 1e-8) * torch.eye(n, dtype=dtype)
        L = torch.linalg.cholesky(K)
        yc = y - mean_c                                    # ohne Prior auf dem Mittelwert, wie ConstantMean
        v = torch.cholesky_solve(yc[:, None], L).squeeze(-1)
        mll = -0.5 * yc @ v - torch.log(torch.diagonal(L)).sum() - 0.5 * n * math.log(2 * math.pi)
        log_prior = (_lognormal_log_prob(p["lengthscale"], ls_loc, ls_scale)
                     + _lognormal_log_prob(p["noise"], -4.0, 1.0)
                     + _lognormal_log_prob(p["alpha"], 0.0, 1.0)
                     + _lognormal_log_prob(p["outputscale"], 0.0, 1.0))
        return -(mll + log_prior) / n

    # 3) Hyperparameter per MAP-Marginal-Likelihood (L-BFGS); bei numerischem
    # Fehlschlag werden die Startwerte dieses Fits verwendet
    def fit(tensors):
        """Optimiert die uebergebenen Tensoren per L-BFGS; True bei Erfolg."""
        optimizer = torch.optim.LBFGS(tensors, max_iter=fit_max_iter,
                                      line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = neg_log_posterior()
            loss.backward()
            return loss

        start_state = [t.detach().clone() for t in tensors]
        try:
            optimizer.step(closure)
            if not all(torch.isfinite(t).all() for t in tensors):
                raise RuntimeError("nicht-endliche Hyperparameter")
            return True
        except (RuntimeError, torch.linalg.LinAlgError):
            with torch.no_grad():
                for t, s in zip(tensors, start_state):
                    t.copy_(s)
            return False

    # a) alles frei, inklusive Mittelwert -> c_hat
    fit_ok = fit(list(raw.values()) + [mean_c])
    mean_free = float(mean_c.detach())
    # b) Prior-Fehler: Mittelwert auf c_hat + delta einfrieren, Rest erneut fitten
    if delta is not None:
        with torch.no_grad():
            mean_c.fill_(mean_free + delta)
        mean_c.requires_grad_(False)
        fit_ok = fit(list(raw.values())) and fit_ok
    mean_used = float(mean_c.detach())
    offset = mean_used                    # Prior-Mittelwert, mit dem das Modell rechnet

    with torch.no_grad():
        p = params()
        K, Z_train, a_train, self_train = train_kernel(p)
        K = K + (p["noise"] + 1e-8) * torch.eye(n, dtype=dtype)
        L = torch.linalg.cholesky(K)
        weights = torch.cholesky_solve((y - mean_used)[:, None], L).squeeze(-1)

    def posterior_torch(U):
        """GP-Posterior (Gl. 10/11) an den Wolken um U (b x d, normiert), Modellskala.
        Differenzierbar in U (fuer die Gradientensuche)."""
        Z, a = _embeddings(clouds_of(U), h, p["lengthscale"], use_nystrom)
        cross = _embedding_inner(Z, a, Z_train, a_train, p["lengthscale"])
        self_c = _self_inner(Z, a, p["lengthscale"])
        mmd2 = (self_c[:, None] + self_train[None, :] - 2.0 * cross).clamp_min(0.0)
        k_vec = p["outputscale"] * torch.exp(-p["alpha"] * mmd2)
        v = torch.linalg.solve_triangular(L, k_vec.T, upper=False)
        return k_vec @ weights, (p["outputscale"] - (v**2).sum(0)).clamp_min(0.0)

    def cloud_posterior(U, chunk=256):
        """posterior_torch ohne Gradienten, in Bloecken, als numpy-Arrays."""
        with torch.no_grad():
            parts = [posterior_torch(block) for block in U.split(chunk)]
        return (torch.cat([m for m, _ in parts]).numpy(),
                torch.cat([v for _, v in parts]).numpy())

    # 4) LCB minimieren (im normierten Raum): Startpunkte = raw_samples Zufallspunkte +
    # Trainingspunkte, die num_restarts besten werden in optimize_acqf per L-BFGS-B verfeinert
    neg_lcb = CloudLCB(posterior_torch, beta, offset)
    pool = torch.cat([torch.as_tensor(rng.uniform(size=(raw_samples, dim)), dtype=dtype),
                      U_train]).unsqueeze(1)                                  # N x 1 x d
    with torch.no_grad():
        pool_values = torch.cat([neg_lcb(block) for block in pool.split(256)])
    initial = pool[pool_values.topk(min(num_restarts, len(pool))).indices]

    unit_bounds = torch.stack([torch.zeros(dim, dtype=dtype), torch.ones(dim, dtype=dtype)])
    best_u, best_value = optimize_acqf(
        neg_lcb, bounds=unit_bounds, q=1, num_restarts=len(initial),
        batch_initial_conditions=initial,
    )
    next_x = lower_bound + width * best_u.squeeze(0).detach()
    acq_value = -best_value.detach()

    # Posterior fuer die Rekonstruktion im Runner (Skala y = f); deterministisch,
    # da Basisstichproben und Hyperparameter fest sind
    def _posterior(X_np):
        """Posterior-Mittelwert und -Standardabweichung auf der Originalskala y = f."""
        U = (torch.as_tensor(np.atleast_2d(np.asarray(X_np, dtype=float)), dtype=dtype) - lower_bound) / width
        m, v = cloud_posterior(U)
        return (m + offset) * y_std + y_mean, np.sqrt(v) * y_std

    hyperparameters = {
        "kernel": "MMD_RBF_ARD",
        # Laengenskalen beziehen sich auf den normierten Eingaberaum [0, 1]^d,
        # Outputscale und Rauschen auf standardisierte y-Werte
        "lengthscale": p["lengthscale"].reshape(-1).tolist(),
        "mmd_alpha": float(p["alpha"]),
        "outputscale": float(p["outputscale"]),
        "noise": float(p["noise"]),
        "fit_ok": fit_ok,
        "noise_std": float(noise_std),
        "n_cloud_samples": n_cloud_samples,
        "sub_samp_size": sub_samp_size,
        "use_nystrom": use_nystrom,
        "acq_beta": beta,
        "acq_num_restarts": num_restarts,
        "acq_raw_samples": raw_samples,
        # Skalierung/Prior-Mittelwert: y_modell = (y - y_standardize_mean) / y_standardize_std;
        # mean_free = c_hat (gelernt), mean_constant = verwendet (c_hat + prior_offset)
        "y_standardize_mean": y_mean,
        "y_standardize_std": y_std,
        "mean_free": mean_free,
        "mean_constant": mean_used,
        "prior_offset": 0.0 if delta is None else delta,
    }

    return next_x, acq_value, {
        "posterior_mean": lambda X_np: _posterior(X_np)[0],
        "posterior_std": lambda X_np: _posterior(X_np)[1],
        "hyperparameters": hyperparameters,
    }
