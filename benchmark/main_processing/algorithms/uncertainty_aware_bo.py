"""Modellkern von PROBO: Imprecise Gaussian Process nach Rodemann & Augustin (2024).

Herkunft: angepasste und gekuerzte Fassung des Codes uncertainty_aware_bo.py von
J. Rodemann. Enthalten sind nur die Teile fuer eine BO-Iteration (Kernel und
BayesOptimizer mit UCB- und PROBO-Akquisition); Plots und weitere
Akquisitionsvarianten des Originals wurden entfernt.

Mehrdimensionale Erweiterung (dim>1): Die urspruenglichen Kernel matern/rbf arbeiten
auf skalaren x-Werten und funktionieren nur fuer dim=1. Fuer dim>1 gibt es die
Gegenstuecke matern_nd/rbf_nd, die auf Punkten in R^d mit einer Laengenskala je
Dimension (ARD) arbeiten. BayesOptimizer waehlt anhand von dim die passende Variante.

Herkunft der Erweiterung: Rodemann & Augustin (2024, S. 10) beschraenken PROBO auf
dim=1. Grundlage fuer dim>1 ist das unveroeffentlichte Notebook homo_bo_compare_af.ipynb
von J. Rodemann (persoenlich uebermittelt, liegt nicht bei). Daraus stammen der Abstand
in R^d (dort RBF-Kernel mit einer gemeinsamen Laengenskala) sowie GLCB und Credal-Breite
fuer Punkte in R^d. Eigene Anpassungen: ARD und der Matern-3/2-Kernel fuer dim>1.
Die Erweiterung ist heuristisch. Die Formeln (Gl. 14-22) haengen nur von der
Kernelmatrix ab und lassen sich fuer jeden positiv definiten Kernel auswerten;
fuer dim=1 ist ARD identisch zum isotropen Original.
"""

import numpy as np


def matern(x, y, length_scale=1.0, outputscale=1.0):
    """Matern-3/2-Kernel fuer dim=1 (x, y: 1D-Arrays skalarer Punkte)."""
    dists = np.abs(np.subtract.outer(x, y))
    sqrt3_dists = np.sqrt(3) * dists / length_scale
    return outputscale * (1.0 + sqrt3_dists) * np.exp(-sqrt3_dists)


def rbf(x, y, length_scale=1.0, outputscale=1.0):
    """RBF-Kernel fuer dim=1 (x, y: 1D-Arrays skalarer Punkte)."""
    sqdist = np.subtract.outer(x, y) ** 2
    return outputscale * np.exp(-0.5 * sqdist / length_scale ** 2)


def _scaled_sqdist(X, Y, length_scale):
    """Quadrierter Abstand mit einer Laengenskala je Dimension (ARD):
    sum_i ((x_i - y_i) / l_i)^2. length_scale: Zahl (isotrop) oder Vektor shape (d,).
    ARD = isotroper Kernel auf den umskalierten Eingaben x_i / l_i (Rasmussen &
    Williams 2006, Kap. 5.1) - die PROBO-Formeln brauchen nur die Kernelmatrix."""
    X = np.atleast_2d(X) / length_scale
    Y = np.atleast_2d(Y) / length_scale
    return np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)


def matern_nd(X, Y, length_scale=1.0, outputscale=1.0):
    """Matern-3/2-Kernel fuer dim>1 (X, Y: Arrays von Punkten in R^d), mit ARD.

    X: shape (n, d) oder (d,) fuer einen einzelnen Punkt
    Y: shape (m, d) oder (d,)
    length_scale: Zahl (isotrop) oder Vektor shape (d,) (eine Laengenskala je Dimension)
    Rueckgabe: Kernelmatrix shape (n, m), analog zu matern() fuer dim=1.
    Gleiche Form wie gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=d) bei GP_BO.
    """
    sqrt3_dists = np.sqrt(3) * np.sqrt(_scaled_sqdist(X, Y, length_scale))
    return outputscale * (1.0 + sqrt3_dists) * np.exp(-sqrt3_dists)


def rbf_nd(X, Y, length_scale=1.0, outputscale=1.0):
    """RBF-Kernel fuer dim>1 (X, Y: Arrays von Punkten in R^d), mit ARD, analog zu rbf()."""
    return outputscale * np.exp(-0.5 * _scaled_sqdist(X, Y, length_scale))


# Ordnet jedem 1D-Kernel sein mehrdimensionales Gegenstueck zu, damit
# BayesOptimizer anhand von `dim` automatisch die passende Variante waehlt.
_ND_KERNELS = {matern: matern_nd, rbf: rbf_nd}


class BayesOptimizer:
    """Imprecise-GP-Modell (Rodemann): robuste Akquisition ueber eine Menge
    unsicherer Priori-Mittelwerte M*h statt eines einzelnen Priors.

    Unterstuetzt dim=1 (urspruengliche, skalare Kernel-Distanzen) und dim>1
    (vektorisierte Kernel ueber R^d, siehe matern_nd/rbf_nd oben). Alle
    Methoden nach __init__ (worst-case-/most-likely-Prior, MLL, Posterior,
    UCB/PROBO) sind fuer beide Faelle identisch, da sie ausschliesslich ueber
    self.kernel (dim-abhaengig gewaehlt) auf x_obs zugreifen.
    """

    def __init__(self, x_obs, y_obs, y_obs_vars=None, kernel=matern, c=50.0,
                 length_scale=1.0, outputscale=1.0, dim=1, prior_mean_max=5.0, n_prior_means=250):
        """
        x_obs: array der beobachteten x-Werte (dim=1: shape (n,); dim>1: shape (n, dim))
        y_obs: array der beobachteten y-Werte
        y_obs_vars: array der beobachteten y-Varianz (aleatorische Unsicherheit),
                    None im Fall homoskedastischen Rauschens
        kernel: 1D-Kernel-Funktion (matern/rbf); fuer dim>1 wird automatisch
                das zugehoerige Gegenstueck aus _ND_KERNELS verwendet
        c: Imprecision-Parameter
        length_scale, outputscale: Kernel-Hyperparameter (length_scale fuer dim>1
                     Zahl oder Vektor shape (dim,) = eine Laengenskala je Dimension, ARD)
        dim: Dimension des Suchraums
        prior_mean_max, n_prior_means: Prior-Mittelwert-Kandidaten M in [-prior_mean_max, prior_mean_max]
        """
        self.dim = dim
        self.y_obs = np.array(y_obs)
        self.y_obs_vars = np.array(y_obs_vars) if y_obs_vars is not None else None
        self.c = c

        if self.dim == 1:
            # --- Fall dim == 1: wie im Original (skalare Kernel-Distanzen) ---
            self.x_obs = np.array(x_obs).reshape(-1)
            self.kernel = lambda X, Y: kernel(X, Y, length_scale=length_scale, outputscale=outputscale)
        else:
            # --- Fall dim > 1: vektorisierter Kernel ueber R^d ---
            if kernel not in _ND_KERNELS:
                raise ValueError(f"Kein mehrdimensionaler Kernel fuer {kernel.__name__} hinterlegt.")
            nd_kernel = _ND_KERNELS[kernel]
            self.x_obs = np.atleast_2d(np.array(x_obs))
            self.kernel = lambda X, Y: nd_kernel(X, Y, length_scale=length_scale, outputscale=outputscale)

        # C, C_inv, s_k, S_k vorab berechnen (Rest identisch fuer dim=1 und dim>1)
        self.C = self.kernel(self.x_obs, self.x_obs)
        self.C_inv = self.robust_inverse(self.C, self.x_obs)
        self.s_k = self.C_inv @ np.ones(len(self.x_obs))
        self.S_k = np.ones(len(self.x_obs)) @ self.C_inv @ np.ones(len(self.x_obs))

        # Prior-Mittelwert-Kandidaten
        rng = np.random.default_rng(42)
        self.Ms = np.sort(rng.uniform(0, prior_mean_max, n_prior_means))
        self.Ms_ = np.concatenate([self.Ms, -self.Ms])

        # worst-case Prior
        self.worst_M, self.worst_h = self.compute_worst_case_prior()

        # most-likely Prior (MLL)
        self.mlls = None
        self.most_likely_M, self.most_likely_h = self.compute_most_likely_prior()

    def compute_worst_case_prior(self):
        """M und h, die den Prior am weitesten vom beobachteten Mittel entfernen."""
        worst_dist = -np.inf
        worst_M, worst_h = None, None
        y_mean = np.mean(self.y_obs)

        for M in self.Ms:
            for h in [-1, 1]:
                dist_to_obs = np.abs(M * h - y_mean)
                if dist_to_obs > worst_dist:
                    worst_dist = dist_to_obs
                    worst_M, worst_h = M, h
        return worst_M, worst_h

    def compute_most_likely_prior(self):
        """M und h mit der groessten Marginal-Log-Likelihood (MLL)."""
        mlls = [self.compute_mll_for_prior_mean(M) for M in self.Ms_]
        self.mlls = mlls
        idx = np.argmax(mlls)
        M_ml = float(np.abs(self.Ms_[idx]))
        h_ml = float(np.sign(self.Ms_[idx]))
        return M_ml, h_ml

    def k_vec(self, x):
        """k(x) als Vektor zwischen x und allen beobachteten Punkten."""
        return np.array([self.kernel(np.array([x]), np.array([xi]))[0, 0] for xi in self.x_obs])

    def k_scalar(self, x):
        """k(x,x), skalare Selbst-Kovarianz."""
        return self.kernel(np.array([x]), np.array([x]))[0, 0]

    def _credal_width_factor(self):
        """Breite des Credal-Sets ohne den ortsabhaengigen Faktor |1 - k(x)^T s_k|.

        Fall 1, |s_k^T y / S_k| <= 1 + c/S_k: 2c/S_k (Rodemann & Augustin 2024, Gl. 22)
        Fall 2, sonst: (|s_k^T y| + c)/S_k - |s_k^T y|/(c + S_k)

        Fall 2 entspricht Gl. 21 im Paper, aber mit Betraegen: Gl. 21 gilt nur fuer
        s_k^T y > 0 und 1 - k(x)^T s_k > 0, sonst kann die Breite negativ werden.
        Hier kommt s_k^T y < 0 regelmaessig vor, weil probo.py -y uebergibt.
        """
        s_y = np.abs(self.s_k @ self.y_obs)
        if s_y / self.S_k > 1 + self.c / self.S_k:
            return (s_y + self.c) / self.S_k - s_y / (self.c + self.S_k)
        return 2 * self.c / self.S_k

    def mu_bounds_diff(self, x):
        """Differenz zwischen den mu-Grenzen an x (Breite des Credal-Sets), immer >= 0."""
        kx = self.kernel(np.array([x]), self.x_obs).flatten()
        return np.abs(1 - kx @ self.s_k) * self._credal_width_factor()

    def update(self):
        """C, C_inv, s_k, S_k nach einem Daten-Update neu berechnen."""
        self.C = self.kernel(np.array(self.x_obs), np.array(self.x_obs))
        self.C_inv = self.robust_inverse(self.C, np.array(self.x_obs))
        self.s_k = self.C_inv @ np.ones(len(self.x_obs))
        self.S_k = np.ones(len(self.x_obs)) @ self.C_inv @ np.ones(len(self.x_obs))

    def robust_inverse(self, C, x_obs):
        """Inverse der Kernelmatrix mit Jitter 1e-8 bzw. mit Beobachtungsvarianzen."""
        if self.y_obs_vars is None:
            return np.linalg.inv(C + 1e-8 * np.eye(len(x_obs)))
        else:
            return np.linalg.inv(C + self.y_obs_vars * np.eye(len(x_obs)))

    def predict_posterior(self, x_new, M=0.0, h=1):
        """GP-Posterior-Mittelwert/-Varianz fuer einen neuen Punkt.

        M: Prior-Mittelwert-Parameter
        h: +/- 1
        """
        num_obs = len(self.y_obs)

        k = np.array([self.kernel(np.array([x_new]), np.array([xi]))[0, 0] for xi in self.x_obs])
        K_xx = self.kernel(np.array([x_new]), np.array([x_new]))[0, 0]

        y_hat = ((M + 1) * self.s_k.T @ self.y_obs + self.c * M * h) / (self.c + (M + 1) * self.S_k)

        mu_pred = k @ self.C_inv @ (self.y_obs - y_hat * np.ones(num_obs)) + y_hat

        prior_term = (M + 1) * (1 - k @ self.s_k) * (1 - k.T @ self.s_k) / (self.c + (M + 1) * self.S_k)
        sigma2_pred = K_xx - k @ self.C_inv @ k.T + prior_term

        return mu_pred, sigma2_pred

    def compute_mll_for_prior_mean(self, M):
        """Marginal-Log-Likelihood fuer einen gegebenen konstanten Prior-Mittelwert M."""
        y_centered = self.y_obs - M
        return -0.5 * y_centered.T @ self.C_inv @ y_centered

    def UCB(self, x, tau=1.0):
        """Upper-Confidence-Bound am worst-/most-likely-Prior (=Standardposterior, M=0).

        Rechnet in Maximierungs-Form (+mu). Die Pipeline minimiert; probo.py uebergibt
        deshalb -y und negiert das Ergebnis.
        """
        mu, sigma2 = self.predict_posterior(x)
        return mu + tau * np.sqrt(np.maximum(sigma2, 0.0))

    def PROBO(self, x, tau=1.0, rho=1.0):
        """GLCB nach Rodemann: Standard-UCB-Term + rho * Breite des Credal-Sets.

        Maximierungs-Form wie UCB().

        Unsicherheitsterm wie in Definition 11 im Paper: tau * sqrt(Var).
        Rodemanns Notebook (homo_bo_compare_af.ipynb) nutzt dagegen die Varianz
        ohne Wurzel. Gilt ebenso fuer UCB() und die _batch-Varianten.
        Siehe docs/VERFAHREN.md.
        """
        kx = self.k_vec(x)
        mean_term = kx @ self.C_inv @ np.array(self.y_obs)
        var = self.k_scalar(x) - kx @ self.C_inv @ kx.T
        std_term = tau * np.sqrt(np.maximum(var, 0.0))     # numerisch leicht negative Varianz -> 0
        return mean_term + std_term + rho * self.mu_bounds_diff(x)

    # ------------------------------------------------------------------
    # Vektorisierte Varianten fuer die Akquisitionsoptimierung (Focus Search)
    # ------------------------------------------------------------------
    # Rechnen exakt dieselben Formeln wie UCB/PROBO/mu_bounds_diff oben, aber fuer
    # viele Punkte auf einmal (eine Kernelmatrix statt einer Python-Schleife pro
    # Punkt). Noetig, weil die Focus Search pro BO-Iteration
    # restarts * maxit * points = 5 * 5 * 1000 = 25.000 Punkte auswertet.
    # X: dim=1 -> shape (N,), dim>1 -> shape (N, dim). Rueckgabe: shape (N,).

    def _kernel_terms(self, X):
        """k(X) (N x n), k(x,x) (N,) und Standard-Posteriorvarianz-Anteil."""
        K = self.kernel(X, self.x_obs)                     # (N, n)
        # k(x,x): Matern/RBF sind stationaer -> fuer alle Punkte gleich (= outputscale)
        kxx = np.full(len(X), self.kernel(X[:1], X[:1])[0, 0])
        quad = np.sum((K @ self.C_inv) * K, axis=1)        # k(x)^T C^-1 k(x)
        return K, kxx, quad

    def mu_bounds_diff_batch(self, X):
        """Vektorisiertes mu_bounds_diff (Breite des Credal-Sets)."""
        K = self.kernel(X, self.x_obs)
        return np.abs(1 - K @ self.s_k) * self._credal_width_factor()

    def UCB_batch(self, X, tau=1.0):
        """Vektorisiertes UCB (= predict_posterior mit M=0, h=1)."""
        K, kxx, quad = self._kernel_terms(X)
        y_hat = (self.s_k @ self.y_obs) / (self.c + self.S_k)
        mu = K @ self.C_inv @ (self.y_obs - y_hat) + y_hat
        one_minus = 1 - K @ self.s_k
        sigma2 = kxx - quad + one_minus ** 2 / (self.c + self.S_k)
        return mu + tau * np.sqrt(np.maximum(sigma2, 0.0))

    def PROBO_batch(self, X, tau=1.0, rho=1.0):
        """Vektorisiertes PROBO/GLCB."""
        K, kxx, quad = self._kernel_terms(X)
        mean_term = K @ self.C_inv @ self.y_obs
        std_term = tau * np.sqrt(np.maximum(kxx - quad, 0.0))
        return mean_term + std_term + rho * self.mu_bounds_diff_batch(X)
