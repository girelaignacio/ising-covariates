# src/sufficientMRF/parametric.py
import numpy as np
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import RepeatedKFold
from functools import partial
from tqdm import tqdm
from multiprocessing import cpu_count
import warnings
from sklearn.exceptions import ConvergenceWarning
from .base import BaseMRF

logger = logging.getLogger(__name__)

class IsingModel(BaseMRF):
    def __init__(self, n_lambda: int = 25, cv: int = None, max_iter: int = 2000, n_jobs = None, Ls = None):
        super().__init__()
        self._n_lambda = n_lambda
        self._cv = cv
        self._max_iter = max_iter
        self._n_jobs = n_jobs or max(1, cpu_count() - 1)
        self._Ls = Ls if Ls is not None else n_lambda
        self._coefs = None

    def fit(self, X, y, model_selection='kfold', **kwargs):
        logger.info(f"Fitting Ising model with {model_selection} selection...")
        
        X_vals = X.values if hasattr(X, 'values') else np.asarray(X)
        y_vals = y.values.reshape(-1, 1) if hasattr(y, 'values') else np.asarray(y).reshape(-1, 1)
        
        n, p = X_vals.shape
        q = y_vals.shape[1]
        
        if model_selection == 'kfold':
            self._fit_with_kfold(X_vals, y_vals, p, q, **kwargs)
        elif model_selection == 'stable':
            self._fit_with_stable(X_vals, y_vals, p, q, **kwargs)
        else:
            raise ValueError(f"Unknown model_selection: {model_selection}. Choose 'kfold' or 'stable'.")
        
        self._is_fitted = True
        logger.info("Training completed successfully.")
        return self

    # ========== Helper methods ========== #
    
    def _create_balanced_folds(self, X, y, n_folds, random_state=42):
        S = StratifiedShuffleSplit(n_splits=n_folds, train_size=1/n_folds, random_state=random_state)
        folds_X, folds_y = [], []
        for train_idx, _ in S.split(X, y[:, 0]):
            folds_X.append(X[train_idx])
            folds_y.append(y[train_idx])
        return folds_X, folds_y
    
    def _create_lambda_grid(self, L=25):
        lambda_max = 1.0
        lambda_grid = lambda_max * (0.5 ** np.linspace(0, 7, L))
        return lambda_grid[::-1]
    
    def _expand_lambda_grid(self, lambda_grid, direction='both', factor=2):
        lambda_min = lambda_grid.min()
        lambda_max = lambda_grid.max()
        L_new = len(lambda_grid) + 10
        
        if direction in ['lower', 'both']:
            lambda_min = lambda_min / factor
        if direction in ['upper', 'both']:
            lambda_max = lambda_max * factor
        
        return np.logspace(np.log10(lambda_min), np.log10(lambda_max), L_new)
    
    def _create_design_matrix(self, X, y, exclude_node=None):
        n, p = X.shape
        q = y.shape[1]
        parts = []
        
        # 1. Columnas de X excluyendo exclude_node
        for j in range(p):
            if exclude_node is None or j != exclude_node:
                parts.append(X[:, j:j+1])
        
        # 2. Columnas de y
        parts.append(y)
        
        # 3. Interacciones X*y excluyendo exclude_node
        for j in range(p):
            if exclude_node is None or j != exclude_node:
                for k in range(q):
                    parts.append((X[:, j] * y[:, k]).reshape(-1, 1))
        
        return np.hstack(parts)

    def _fit_solution_path_node(self, X, y, node_j, p, q, C_grid):
        # CORREGIDO: El target es la respuesta del nodo j
        target = X[:, node_j]
        X_design = self._create_design_matrix(X, y, exclude_node=node_j)
        
        L = len(C_grid)
        n_features = X_design.shape[1]
        
        coefs_all = np.zeros((n_features, L))
        intercepts_all = np.zeros(L)
        
        for lambda_idx, C in enumerate(C_grid):
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    
                    model = LogisticRegression(
                        C=C, l1_ratio=1, solver='saga', penalty='l1',
                        max_iter=self._max_iter, fit_intercept=True, 
                        warm_start=(lambda_idx > 0)
                    )
                    
                    if lambda_idx > 0:
                        model.coef_ = coefs_all[:, lambda_idx-1].reshape(1, -1)
                        model.intercept_ = np.array([intercepts_all[lambda_idx-1]])
                    
                    model.fit(X_design, target)
                    
                    coefs_all[:, lambda_idx] = model.coef_[0]
                    intercepts_all[lambda_idx] = model.intercept_[0]
            
            except Exception as e:
                logger.warning(f"Error fitting node {node_j}, lambda {lambda_idx}: {e}")
                if lambda_idx > 0:
                    coefs_all[:, lambda_idx] = coefs_all[:, lambda_idx-1]
                    intercepts_all[lambda_idx] = intercepts_all[lambda_idx-1]
        
        return coefs_all, intercepts_all

    def _compute_loss_all_nodes(self, X, y, gamma_mat, fold_k, lambda_idx, p, q):
        loss_total = 0.0
        
        for node_j in range(p):
            coefs, intercepts = gamma_mat[(fold_k, node_j)]
            
            if lambda_idx >= coefs.shape[1]:
                lambda_idx = coefs.shape[1] - 1
            
            coef_j = coefs[:, lambda_idx]
            intercept_j = intercepts[lambda_idx]
            
            X_design = self._create_design_matrix(X, y, exclude_node=node_j)
            # CORREGIDO: El target debe ser el nodo X_j
            target_j = X[:, node_j]
            
            z = X_design @ coef_j + intercept_j
            proba_1 = 1.0 / (1.0 + np.exp(-z))
            proba_1 = np.clip(proba_1, 1e-15, 1 - 1e-15)
            
            loss = -(target_j * np.log(proba_1) + (1 - target_j) * np.log(1 - proba_1))
            loss_total += loss.mean()
        
        return loss_total / p

    def _extract_from_replica(self, gamma_mat, replica_k, lambda_idx, p, q):
        J_0 = np.zeros((p, p))
        J_y = np.zeros((p, p))
        h_0 = np.zeros(p)
        h_y = np.zeros(p)
        
        for node_j in range(p):
            coefs, intercepts = gamma_mat[(replica_k, node_j)]
            
            if lambda_idx >= coefs.shape[1]:
                lambda_idx = coefs.shape[1] - 1
            
            coef_j = coefs[:, lambda_idx]
            intercept_j = intercepts[lambda_idx]
            
            h_0[node_j] = intercept_j
            
            n_x = p - 1
            n_y = q
            
            # Extract main graph effects J_0
            x_coefs = coef_j[:n_x]
            J_0[node_j, :] = np.insert(x_coefs, node_j, 0)
            
            # Extract covariate main effect h_y
            y_coefs = coef_j[n_x:n_x + n_y]
            h_y[node_j] = y_coefs[0] if len(y_coefs) > 0 else 0
            
            # Extract interactive graph effects J_y
            xy_coefs = coef_j[n_x + n_y:]
            
            if q == 1:
                J_y[node_j, :] = np.insert(xy_coefs, node_j, 0)
            else:
                # Si q > 1, agrupamos por la norma de interacciones para cada vecino
                xy_reshaped = xy_coefs.reshape(p - 1, q)
                xy_norms = np.linalg.norm(xy_reshaped, axis=1)
                J_y[node_j, :] = np.insert(xy_norms, node_j, 0)
        
        return J_0, J_y, h_0, h_y

    def _refit_unpenalized(self, X, y, p, q, graph):
        logger.info("Refitting unpenalized model on selected graph...")
        
        J_0 = np.zeros((p, p))
        J_y = np.zeros((p, p))
        h_0 = np.zeros(p)
        h_y = np.zeros(p)
        
        for node_j in range(p):
            # CORREGIDO: Target correcto
            target = X[:, node_j]
            X_design = self._create_design_matrix(X, y, exclude_node=node_j)
            
            active_neighbors = np.where(graph[node_j])[0]
            
            if len(active_neighbors) == 0:
                model = LogisticRegression(
                    C=1e5, solver='lbfgs', max_iter=self._max_iter, fit_intercept=True
                )
                model.fit(np.ones((len(X), 1)), target)
                h_0[node_j] = model.intercept_[0]
            else:
                cols_to_keep = []
                
                # 1. Vecinos activos en X
                for neighbor in active_neighbors:
                    col_idx = neighbor if neighbor < node_j else neighbor - 1
                    cols_to_keep.append(col_idx)
                
                # 2. Covariable(s) y
                y_col_start = p - 1
                cols_to_keep.extend(range(y_col_start, y_col_start + q))
                
                # 3. Interacciones X*y para vecinos activos
                xy_col_start = p - 1 + q
                for neighbor in active_neighbors:
                    xy_idx = neighbor if neighbor < node_j else neighbor - 1
                    cols_to_keep.extend(range(xy_col_start + xy_idx * q, xy_col_start + (xy_idx + 1) * q))
                
                X_active = X_design[:, cols_to_keep]
                
                model = LogisticRegression(
                    C=1e5, solver='lbfgs', max_iter=self._max_iter, fit_intercept=True
                )
                model.fit(X_active, target)
                
                coef = model.coef_[0]
                h_0[node_j] = model.intercept_[0]
                
                n_neighbors = len(active_neighbors)
                J_0[node_j, active_neighbors] = coef[:n_neighbors]
                h_y[node_j] = coef[n_neighbors] if q > 0 else 0
                
                # Asignación correcta de interacciones
                xy_coefs_raw = coef[n_neighbors + q :]
                if q == 1:
                    J_y[node_j, active_neighbors] = xy_coefs_raw
                else:
                    xy_reshaped = xy_coefs_raw.reshape(n_neighbors, q)
                    J_y[node_j, active_neighbors] = np.linalg.norm(xy_reshaped, axis=1)
        
        return J_0, J_y, h_0, h_y

    # ========== STABILITY SELECTION ========== #

    def _run_subsample_ising(self, b_idx, index_list, X_vals, y_vals, p, q, C_grid):
        sub_idx = index_list[b_idx]
        X_sub = X_vals[sub_idx]
        y_sub = y_vals[sub_idx]
        
        L = len(C_grid)
        gamma_mat_sub = {}
        
        for node_j in range(p):
            coefs, intercepts = self._fit_solution_path_node(
                X=X_sub, y=y_sub, node_j=node_j, p=p, q=q, C_grid=C_grid
            )
            gamma_mat_sub[(b_idx, node_j)] = (coefs, intercepts)
        
        adj_matrices = np.zeros((L, p, p), dtype=bool)
        
        for l_idx in range(L):
            J_0, J_y, _, _ = self._extract_from_replica(
                gamma_mat=gamma_mat_sub, replica_k=b_idx, lambda_idx=l_idx, p=p, q=q
            )
            
            raw_graph = (np.abs(J_0) + np.abs(J_y)) > 1e-5
            np.fill_diagonal(raw_graph, False)
            
            # Regla AND para simetrizar en la submuestra
            sym_graph = raw_graph & raw_graph.T 
            adj_matrices[l_idx] = sym_graph
            
        return adj_matrices

    def _fit_with_stable(self, X_vals, y_vals, p, q,
                        PFER=0.1, n_partitions=100,
                        pi_min=0.5, pi_max=0.9, seed=None):
        n = len(X_vals)
        n_edges = p * (p - 1) / 2
        
        rkf = RepeatedKFold(n_splits=2, n_repeats=int(n_partitions // 2), random_state=seed)
        index_list = [train_idx for train_idx, _ in rkf.split(X_vals)]
        B = len(index_list)
        
        logger.info(f"Stability Selection: B={B} subsambles (n/2={n//2})")

        lambda_grid = self._create_lambda_grid(L=self._n_lambda)
        C_grid = 1.0 / lambda_grid
        L = len(C_grid)

        fun_k = partial(self._run_subsample_ising, index_list=index_list, 
                        X_vals=X_vals, y_vals=y_vals, p=p, q=q, C_grid=C_grid)
        
        if self._n_jobs > 1:
            with ProcessPoolExecutor(max_workers=self._n_jobs) as executor:
                results_subsample = list(tqdm(executor.map(fun_k, range(B)),
                                total=B, desc="Stable Selection"))
        else:
            results_subsample = [fun_k(b_idx) for b_idx in range(B)]

        NE = np.stack(results_subsample, axis=0)  # Shape: (B, L, p, p)

        freq_selected = np.mean(NE, axis=0)      # Shape: (L, p, p)
        
        triu_indices = np.triu_indices(p, k=1)
        edges_per_subsample = np.sum(NE[:, :, triu_indices[0], triu_indices[1]], axis=-1)
        qhat_lambda = np.mean(edges_per_subsample, axis=0)

        q_min_val = np.sqrt(n_edges * PFER * (2 * pi_min - 1))
        q_max_val = np.sqrt(n_edges * PFER * (2 * pi_max - 1))

        accepted_lambda = (qhat_lambda >= q_min_val) & (qhat_lambda <= q_max_val)
        
        if not np.any(accepted_lambda):
            raise ValueError(
                f"No lambda value produced qhat in range [{q_min_val:.2f}, {q_max_val:.2f}]. "
                f"Obtained qhat: {qhat_lambda}. Adjust your lambda grid."
            )

        valid_indices = np.where(accepted_lambda)[0]
        freq_max = np.max(freq_selected[valid_indices, :, :], axis=0)
        
        q_avg = np.mean(qhat_lambda[valid_indices])
        threshold_opt = (1 + (q_avg**2) / (n_edges * PFER)) / 2
        threshold_opt = max(0.51, min(0.99, threshold_opt))

        stable_graph = freq_max > threshold_opt
        np.fill_diagonal(stable_graph, False)

        logger.info(f"Stable selection completed. Threshold: {threshold_opt:.3f}. Edges: {np.sum(stable_graph)//2}")

        J_0_refit, J_y_refit, h_0_refit, h_y_refit = self._refit_unpenalized(X_vals, y_vals, p, q, stable_graph)
        self._store_coefficients(J_0_refit, J_y_refit, h_0_refit, h_y_refit)
        
        return stable_graph

    # ========== KFOLD SELECTION ========== #

    def _fit_all_folds(self, X_folds, y_folds, p, q, C_grid):
        K = len(X_folds)
        gamma_mat = {}
        
        for k in tqdm(range(K), desc="Fitting folds"):
            X_k = X_folds[k]
            y_k = y_folds[k]
            
            for node_j in range(p):
                coefs, intercepts = self._fit_solution_path_node(
                    X_k, y_k, node_j, p, q, C_grid
                )
                gamma_mat[(k, node_j)] = (coefs, intercepts)
        
        return gamma_mat

    def _validtune_select(self, X_folds, y_folds, gamma_mat, p, q):
        K = len(X_folds)
        L = max([gamma_mat[(k, j)][0].shape[1] for k in range(K) for j in range(p)])
        
        likeli = np.zeros((L, K))
        
        for k in range(K):
            test_k = (k + 1) % K
            X_test = X_folds[test_k]
            y_test = y_folds[test_k]
            
            for lambda_idx in range(L):
                loss_l = self._compute_loss_all_nodes(
                    X_test, y_test, gamma_mat, k, lambda_idx, p, q
                )
                likeli[lambda_idx, k] = loss_l
        
        avg_likeli = np.mean(likeli, axis=1)
        lambda_opt_idx = np.argmin(avg_likeli)
        
        return lambda_opt_idx, likeli

    def _fit_with_kfold(self, X_vals, y_vals, p, q, 
                        n_folds=None, lambda_grid=None,
                        auto_expand_lambda=True, max_retries=3):
        n = len(X_vals)
        if n_folds is None:
            n_folds = max(5, min(10, n // 500))
        
        X_folds, y_folds = self._create_balanced_folds(X_vals, y_vals, n_folds)
        
        if lambda_grid is None:
            lambda_grid = self._create_lambda_grid(L=self._n_lambda)
        
        C_grid = 1.0 / lambda_grid
        L = len(C_grid)
        
        gamma_mat = self._fit_all_folds(X_folds, y_folds, p, q, C_grid)
        lambda_opt_idx, likeli = self._validtune_select(X_folds, y_folds, gamma_mat, p, q)
        
        retry_count = 0
        while (lambda_opt_idx == 0 or lambda_opt_idx == L - 1) and auto_expand_lambda and retry_count < max_retries:
            lambda_grid = self._expand_lambda_grid(
                lambda_grid, direction='both' if lambda_opt_idx == 0 else 'upper'
            )
            C_grid = 1.0 / lambda_grid
            L = len(C_grid)
            
            gamma_mat = self._fit_all_folds(X_folds, y_folds, p, q, C_grid)
            lambda_opt_idx, likeli = self._validtune_select(X_folds, y_folds, gamma_mat, p, q)
            retry_count += 1
        
        J_0_pen, J_y_pen, _, _ = self._extract_from_replica(gamma_mat, 0, lambda_opt_idx, p, q)
        graph = (np.abs(J_0_pen) + np.abs(J_y_pen)) > 1e-5
        np.fill_diagonal(graph, False)
        graph = graph & graph.T
        
        J_0_refit, J_y_refit, h_0_refit, h_y_refit = self._refit_unpenalized(X_vals, y_vals, p, q, graph)
        self._store_coefficients(J_0_refit, J_y_refit, h_0_refit, h_y_refit)

    def _make_symmetric(self, J, criterion='min'):
        J_T = J.T
        if criterion == 'min':
            return np.where((J != 0) & (J_T != 0), (J + J_T) / 2, 0)
        else:
            return np.where((J != 0) | (J_T != 0), (J + J_T) / 2, 0)

    def _store_coefficients(self, J_0, J_y, h_0, h_y):
        self._coefs_conserv = {
            'J_0': self._make_symmetric(J_0, criterion='min'),
            'J_y': self._make_symmetric(J_y, criterion='min'),
            'h_0': h_0.reshape(-1, 1),
            'h_y': h_y.reshape(-1, 1)
        }
        
        self._coefs_nconserv = {
            'J_0': self._make_symmetric(J_0, criterion='max'),
            'J_y': self._make_symmetric(J_y, criterion='max'),
            'h_0': h_0.reshape(-1, 1),
            'h_y': h_y.reshape(-1, 1)
        }
        
        self._graph_conserv  = (self._coefs_conserv['J_0']  + self._coefs_conserv['J_y'])  != 0
        self._graph_nconserv = (self._coefs_nconserv['J_0'] + self._coefs_nconserv['J_y']) != 0