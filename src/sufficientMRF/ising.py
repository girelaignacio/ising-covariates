"""
Sparse Ising Model with Covariates
======================================
This module implements a Sparse Ising Model that incorporates covariates using logistic regression with L1 regularization.

License: MIT
Author: Ignacio Girela
Email: ignacio.girela@unc.edu.ar
Version: 1.0.0
Date: 2026-10-01
"""

__author__ = "Ignacio Girela"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Ignacio Girela"
__status__ = "Development"

import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV as LogRegcv
from sklearn.linear_model import LogisticRegression
from multiprocessing import cpu_count
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from .base import BaseMRF

import logging
# Basic logging configuration
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class IsingModel(BaseMRF):
    
    def __init__(self, n_lambda: int = 70, cv: int = 5, max_iter: int = 2000, n_jobs = None, Cs = None):
        """
        Initialize the Sparse Ising model with covariates

        Args:
            n_lambda (int, optional): number of lambda values. Defaults to 70.
            cv (int, optional): number of cross-validation folds. Defaults to 5.
            max_iter (int, optional): maximum number of iterations for the solver. Defaults to 2000.
            n_jobs (optional): number of parallel jobs. Defaults to None.
            Cs (array-like, optional): List of lambda values to try. Defaults to None.
        """
        # Model estimation attributes
        super().__init__()
        self._n_lambda = n_lambda
        self._cv = cv
        self._solver = 'saga'
        self._max_iter = max_iter
        self._n_jobs = n_jobs or cpu_count() - 1
        self._Cs = Cs if Cs is not None else n_lambda
        
        self._coefs = None

    def _create_design_matrix(self, features, y = None) -> np.ndarray:
        """Create design matrix with interactions between features and covariates if any"""
        if y is None:
            return features # Only features, no covariates
        
        # If there are covariates, create interaction terms
        interactions = features * y
        return np.hstack((features, y, interactions))
        
    def _make_symmetric(self, matrix: np.ndarray, criterion: str = 'min') -> np.ndarray:
        """
        Converts a matrix into a symmetric one according to a criterion

        Args:
            matrix (np.ndarray): square matrix to be symmetrized
            criterion (str, optional): symmetric according to a criterion. Defaults to 'min'.

        Returns:
            np.ndarray: symmetric matrix
        """
        m_t = matrix.T
        if criterion == 'min':
            return np.where(np.abs(matrix) <= np.abs(m_t), matrix, m_t)
        else:
            return np.where(np.abs(matrix) >= np.abs(m_t), matrix, m_t)
        
    def _refit_node(self, idx: int, X: np.ndarray, y_vals: np.ndarray,
                graph_J0: np.ndarray, graph_Jy: np.ndarray) -> tuple:
        """
        Refit node idx with unpenalized logistic regression using only
        the neighbors selected by the penalized model.
        """
        target = X[:, idx]
        
        # Active neighbors in J_0 and J_y for this node
        active_J0 = np.where(graph_J0[idx])[0]   # columnas activas en X
        active_Jy = np.where(graph_Jy[idx])[0]   # columnas activas en interacciones X*Y
        
        # Rebuild design matrix with only active features and interactions
        features_active = X[:, active_J0] if len(active_J0) > 0 else np.empty((len(X), 0))
        
        parts = [features_active, y_vals]  # Y siempre entra
        if len(active_Jy) > 0:
            parts.append(X[:, active_Jy] * y_vals)
        
        X_refit = np.hstack(parts)
        
        if X_refit.shape[1] == 0:
            # Isolated node: intercept only
            return 0.0, np.zeros(len(active_J0)), 0.0, np.zeros(len(active_Jy))
        
        model_ols = LogisticRegression(
                        C=np.inf,           # equivalent to no regularization
                        l1_ratio=0,
                        solver='lbfgs', 
                        max_iter=self._max_iter,
                        fit_intercept=True
                    )
        model_ols.fit(X_refit, target)
        
        coef = model_ols.coef_[0]
        intercept = model_ols.intercept_[0]
        
        n_J0 = len(active_J0)
        j0_refit  = coef[:n_J0]
        h_y_refit = coef[n_J0]          # coef Y
        jy_refit  = coef[n_J0 + 1:]    # coefs X*Y 
        
        return intercept, j0_refit, h_y_refit, jy_refit, active_J0, active_Jy
    
    def _fit_node(self, idx, X, y_vals, model, max_retries=5):
        """
        Fit a single node with automatic retry on convergence failure 
        or boundary lambda.
        """
        target = X[:, idx]
        features = np.delete(X, idx, axis=1)
        n_features = features.shape[1]
        X_design = self._create_design_matrix(features, y_vals)
        
        current_model = model
        
        for attempt in range(max_retries):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                fit_ = current_model.fit(X_design, target)
                
                converged = not any(
                    issubclass(warning.category, ConvergenceWarning) for warning in w
                )
            
            best_C = float(fit_.C_) if np.isscalar(fit_.C_) else float(fit_.C_[0])
            C_grid = fit_.Cs_
            at_lower = np.isclose(best_C, C_grid.min())
            at_upper = np.isclose(best_C, C_grid.max())
            
            if converged and not at_lower and not at_upper:
                return fit_, n_features  # éxito
            
            # Log and prepare for retry
            if not converged:
                logger.warning(f"Node {idx} attempt {attempt+1}: did not converge. "
                            f"Increasing max_iter to {current_model.max_iter * 2}.")
                current_model = self._make_model(
                    max_iter=current_model.max_iter * 2,
                    Cs=current_model.Cs_
                )
            elif at_lower:
                new_Cs = np.logspace(
                    np.log10(C_grid.min()) - 2,
                    np.log10(C_grid.max()),
                    len(C_grid)
                )
                logger.warning(f"Node {idx} attempt {attempt+1}: λ in lower bound. "
                            f"Extending grid to [{new_Cs.min():.2e}, {new_Cs.max():.2e}].")
                current_model = self._make_model(Cs=new_Cs)
            elif at_upper:
                new_Cs = np.logspace(
                    np.log10(C_grid.min()),
                    np.log10(C_grid.max()) + 2,
                    len(C_grid)
                )
                logger.warning(f"Node {idx} attempt {attempt+1}: λ in upper bound. "
                            f"Extending grid to [{new_Cs.min():.2e}, {new_Cs.max():.2e}].")
                current_model = self._make_model(Cs=new_Cs)
        
        logger.warning(f"Node {idx}: did not resolve after {max_retries} attempts. "
                    f"Using last available result.")
        return fit_, n_features


    def _make_model(self, max_iter=None, Cs=None):
        """Helper para instanciar LogisticRegressionCV con parámetros modificados."""
        return LogRegcv(
            cv=self._cv_strategy,
            max_iter=max_iter or self._max_iter,
            l1_ratios=(1,),
            solver=self._solver,
            n_jobs=self._n_jobs,
            Cs=Cs if Cs is not None else self._Cs,
            use_legacy_attributes=False,
            scoring='neg_log_loss'
        )
        
    @property
    def coefs(self):
        """Get coefficients as attributes: model.coefs"""
        if self._coefs is None:
            logger.warning("The model has not been fitted yet. Call .fit() first.")
        return self._coefs
    
    def fit(self, X: pd.DataFrame, y: pd.DataFrame = None):
        """
        Fit Ising model with covariates using logistic regression with L1 penalty
        
        Args:
            X (pd.DataFrame): DataFrame with binary variables (0/1)
            y (pd.DataFrame): DataFrame with covariates (preferably binary)
            
        Returns:
            Ising: Fitted Ising model with covariates
        """
        logger.info("Fitting Ising model...")
        # Load logistic regression model
        
        self._cv_strategy = StratifiedKFold(n_splits=self._cv, shuffle=True, random_state=42)    
        
        # Create empty lists to store coefficients
        J_0, h_0 = [], []
        J_y, h_y = ([], []) if y is not None else (None, None)
        
        # Fit a logistic regression for each variable
        X = X.values
        y_vals = y.values.reshape(-1, 1) if y is not None else None

        nvars = X.shape[1]
        
        for idx in tqdm(range(nvars), desc="Training variables"):
            fit_, n_features = self._fit_node(idx, X, y_vals, self._make_model())
            
            h_0.append(fit_.intercept_[0])
            j0 = fit_.coef_[0, :n_features]
            j0 = np.insert(j0, idx, 0)
            J_0.append(j0)
            
            h_y.append(fit_.coef_[0, n_features])
            jy = fit_.coef_[0, n_features + 1:]
            jy = np.insert(jy, idx, 0)
            J_y.append(jy)
                        
        logger.info("Training completed successfully.")

        # Store coefficients and make J_0 and J_y symmetric according to criterion
        J0_conserv  = self._make_symmetric(np.vstack(J_0), criterion='min')
        J0_nconserv = self._make_symmetric(np.vstack(J_0), criterion='max')
        Jy_conserv  = self._make_symmetric(np.vstack(J_y), criterion='min')
        Jy_nconserv = self._make_symmetric(np.vstack(J_y), criterion='max')

        # --- Refit unpenalized model on selected graph ---
        logger.info("Refitting unpenalized model on selected graph...")
        
        for criterion, graph_J0, graph_Jy in [
            ('min',  J0_conserv,  Jy_conserv),
            ('max',  J0_nconserv, Jy_nconserv)
        ]:
            J0_refit = np.zeros_like(graph_J0, dtype=float)
            Jy_refit = np.zeros_like(graph_Jy, dtype=float)
            h0_refit = np.zeros(nvars)
            hy_refit = np.zeros(nvars)

            for idx in range(nvars):
                intercept, j0, hy, jy, active_J0, active_Jy = \
                    self._refit_node(idx, X, y_vals, graph_J0, graph_Jy)
                
                h0_refit[idx] = intercept
                J0_refit[idx, active_J0] = j0
                hy_refit[idx] = hy
                Jy_refit[idx, active_Jy] = jy

            coefs = {
                'J_0': J0_refit,
                'h_0': h0_refit.reshape(-1, 1),
                'J_y': Jy_refit,
                'h_y': hy_refit.reshape(-1, 1)
            }

            if criterion == 'min':
                self._coefs_conserv  = coefs
            else:
                self._coefs_nconserv = coefs

        self._is_fitted = True
        
        return self
    
    def predict(self, X: pd.DataFrame, level: str = 'global',
            criterion: str = 'conserv') -> dict:
        self._check_if_fitted()
        
        if criterion == 'conserv':
            coefs = self._coefs_conserv
            graph = self._graph_conserv
            
        elif criterion == 'nconserv':
            coefs = self._coefs_nconserv
            graph = self._coefs_nconserv
        else:
            raise ValueError("criterion must be either 'conserv' or 'nconserv'")

        # Check if covariate effects parameters are not None
        if 'J_y' not in coefs or 'h_y' not in coefs:
            raise ValueError("SDR computation is only valid for models with covariates.")
        
        X_vals = X.values if hasattr(X, 'values') else np.asarray(X)
        X_centered = X_vals - X_vals.mean(axis=0)
    
        h_y = coefs['h_y'].flatten()   # (p,)
        J_y = coefs['J_y']             # (p, p)
        
        return self._predict_from_params(X_centered, graph, h_y, J_y, level)
        
    def _predict_from_params(self, X: np.ndarray, graph: np.ndarray,
                        h_y: np.ndarray, J_y: np.ndarray,
                        level: str) -> dict:
        n, p = X.shape
        
        # Ri[s, j] = θj* · xj  +  0.5 · Σ_{k ∈ N(j)} θjk · xj · xk
        Ri = np.zeros((n, p))
        for j in range(p):
            neighbors = np.where(graph[j])[0]
            Ri[:, j] = h_y[j] * X[:, j]
            for k in neighbors:
                Ri[:, j] += 0.5 * J_y[j, k] * X[:, j] * X[:, k]
        
        R_global = Ri.sum(axis=1)  # (n,)
        
        if level == 'global':
            return {'R': R_global, 'Ri': Ri}
        
        elif level == 'node':
            return {'Ri': Ri, 'R': R_global}
        
        elif level == 'component':
            components = self._get_connected_components(graph)
            R_comp = np.stack(
                [Ri[:, idx].sum(axis=1) for idx in components],
                axis=1
            )  # (n, K)
            return {'R_components': R_comp, 'R': R_global,
                    'Ri': Ri, 'components': components}
        
        else:
            raise ValueError("level must be 'node', 'component' or 'global'")
        
    def _get_connected_components(self, graph: np.ndarray) -> list:
        
        p = graph.shape[0]
        visited = np.zeros(p, dtype=bool)
        components = []
        
        for i in range(p):
            if not visited[i]:
                stack, comp = [i], []
                visited[i] = True
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for v in np.flatnonzero(graph[u]):
                        if not visited[v]:
                            visited[v] = True
                            stack.append(v)
                components.append(np.array(comp, dtype=int))
        
        return components   
    
    def _linear_component(self, X: pd.DataFrame, y: pd.DataFrame = None) -> np.ndarray:
        """Compute linear components of the model."""
        
        # Check if model is fitted
        self._check_if_fitted()
        
        # Fit a logistic regression for each variable
        X = X.values
        y_vals = y.values.reshape(-1, 1) if y is not None else None
        
        if y is not None:
            return np.einsum('ij,jk-> i', X, self._coefs['h_0']) + np.einsum('ij,jk-> i', X * y_vals, self._coefs['h_y']) + \
                   np.einsum('ij,jk,ik-> i', X, self._coefs['J_0'], X) * 0.5 + \
                   np.einsum('ij,jk,ik-> i', X * y_vals, self._coefs['J_y'], X * y_vals) * 0.5

        else:
            return np.einsum('ij,jk-> i', X, self._coefs['h_0']) + np.einsum('ij,jk,ik-> i', X, self._coefs['J_0'], X) * 0.5

    def probabilities(self, X: pd.DataFrame, y: str = None):
        pass        