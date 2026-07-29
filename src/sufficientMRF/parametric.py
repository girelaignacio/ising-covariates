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
        """
        Initialize the Sparse Ising model with covariates

        Args:
            n_lambda (int, optional): number of lambda values. Defaults to 25.
            cv (int, optional): number of cross-validation folds. Defaults to 5.
            max_iter (int, optional): maximum number of iterations for the solver. Defaults to 2000.
            n_jobs (optional): number of parallel jobs. Defaults to None.
            Ls (array-like, optional): List of lambda values to try. Defaults to None.
        """
        # Model estimation attributes
        super().__init__()
        self._n_lambda = n_lambda
        self._cv = cv
        self._max_iter = max_iter
        self._n_jobs = n_jobs or cpu_count() - 1
        self._Ls = Ls if Ls is not None else n_lambda
        
        self._coefs = None
    
    def fit(self, X, y, model_selection='kfold', **kwargs):
        """
        Fit Ising model using Chen-Levina approach.
        
        Args:
            X: (n, p) DataFrame or array with binary features
            y: (n,) or (n,1) Series or array with binary covariate
            model_selection: 'kfold' or 'stable'
            **kwargs: 
                For 'kfold': n_folds, lambda_grid, auto_expand_lambda, max_retries
                For 'stable': PFER, n_partitions, pi_min, pi_max, seed
        """
        logger.info(f"Fitting Ising model with {model_selection} selection...")
        
        # Convert to numpy
        X_vals = X.values if hasattr(X, 'values') else np.asarray(X)
        y_vals = y.values.reshape(-1, 1) if hasattr(y, 'values') else np.asarray(y).reshape(-1, 1)
        
        n, p = X_vals.shape
        q = y_vals.shape[1]
        
        if model_selection == 'kfold':
            self._fit_with_kfold(X_vals, y_vals, p, q, **kwargs)
        elif model_selection == 'stable':
            self._fit_with_stable(X_vals, y_vals, p, q, **kwargs)
        else:
            raise ValueError(f"Unknown model_selection: {model_selection}. "
                            f"Choose 'kfold' or 'stable'.")
        
        self._is_fitted = True
        logger.info("Training completed successfully.")
        return self
    # ========== Helper methods ========== #
    
    def _create_balanced_folds(self, X, y, n_folds, random_state=42):
        """Create K disjoint stratified folds."""
        S = StratifiedShuffleSplit(
            n_splits=n_folds,
            train_size=1/n_folds,
            random_state=random_state
        )
        
        folds_X, folds_y = [], []
        
        for train_idx, _ in S.split(X, y[:, 0]):
            folds_X.append(X[train_idx])
            folds_y.append(y[train_idx])
        
        return folds_X, folds_y
    
    def _create_lambda_grid(self, L=25):
        """Create exponential lambda grid like MATLAB."""
        lambda_max = 1.0
        # lambda = lambda_max * 0.5^linspace(0, 7, L)
        lambda_grid = lambda_max * (0.5 ** np.linspace(0, 7, L))
        return lambda_grid[::-1]  # Reverse so strongest regularization last
    
    def _expand_lambda_grid(self, lambda_grid, direction='both', factor=2):
        """Expand lambda grid if optimal lambda is at boundary."""
        lambda_min = lambda_grid.min()
        lambda_max = lambda_grid.max()
        L_new = len(lambda_grid) + 10
        
        if direction == 'lower' or direction == 'both':
            lambda_min = lambda_min / factor
        
        if direction == 'upper' or direction == 'both':
            lambda_max = lambda_max * factor
        
        return np.logspace(np.log10(lambda_min), np.log10(lambda_max), L_new)
    
    def _create_design_matrix(self, X, y, exclude_node=None):
        """
        Create design matrix [X, y, X*y] excluding a specific node.
        Structure: [x_1, ..., x_{j-1}, x_{j+1}, ..., x_p, y, x_1*y, ..., x_{j-1}*y, x_{j+1}*y, ..., x_p*y]
        """
        n, p = X.shape
        q = y.shape[1]
        
        parts = []
        
        # Add X columns excluding node
        for j in range(p):
            if exclude_node is None or j != exclude_node:
                parts.append(X[:, j:j+1])
        
        # Add y
        parts.append(y)
        
        # Add X*y interactions excluding node
        for j in range(p):
            if exclude_node is None or j != exclude_node:
                for k in range(q):
                    parts.append((X[:, j] * y[:, k]).reshape(-1, 1))
        
        return np.hstack(parts)
    
    def _fit_all_folds(self, X_folds, y_folds, p, q, C_grid):
        """Fit solution path for all folds and all nodes."""
        K = len(X_folds)
        L = len(C_grid)
        
        # Store coefficients: will be extracted per-node later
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
    
    def _fit_with_kfold(self, X_vals, y_vals, p, q, 
                        n_folds=None, lambda_grid=None,
                        auto_expand_lambda=True, max_retries=3):
        """Helper: Fit using K-fold validtune."""
        
        # --- 1. Adaptive number of folds ---
        n = len(X_vals)
        if n_folds is None:
            n_folds = max(5, min(10, n // 500))
        logger.info(f"Using {n_folds} disjoint data folds (n={n})")
        
        # --- 2. Create disjoint stratified folds ---
        X_folds, y_folds = self._create_balanced_folds(X_vals, y_vals, n_folds)
        
        # --- 3. Lambda grid ---
        if lambda_grid is None:
            if hasattr(self, '_Ls') and isinstance(self._Ls, (list, np.ndarray)):
                lambda_grid = self._Ls
            else:
                lambda_grid = self._create_lambda_grid(L=self._n_lambda)
        
        C_grid = 1.0 / lambda_grid
        L = len(C_grid)
        
        logger.info(f"Lambda grid: {L} values [{lambda_grid.min():.2e}, {lambda_grid.max():.2e}]")
        
        # --- 4. Fit solution path for each fold ---
        gamma_mat = self._fit_all_folds(X_folds, y_folds, p, q, C_grid)
        
        # --- 5. Validtune: choose lambda ---
        lambda_opt_idx, likeli = self._validtune_select(X_folds, y_folds, gamma_mat, p, q)
        
        # --- 6. Auto-expand if at boundary ---
        retry_count = 0
        while (lambda_opt_idx == 0 or lambda_opt_idx == L - 1) and \
            auto_expand_lambda and retry_count < max_retries:
            
            logger.warning(
                f"Lambda at boundary (idx={lambda_opt_idx}/{L-1}). "
                f"Expanding grid (attempt {retry_count + 1}/{max_retries})..."
            )
            
            lambda_grid = self._expand_lambda_grid(
                lambda_grid, direction='both' if lambda_opt_idx == 0 else 'upper'
            )
            C_grid = 1.0 / lambda_grid
            L = len(C_grid)
            
            gamma_mat = self._fit_all_folds(X_folds, y_folds, p, q, C_grid)
            lambda_opt_idx, likeli = self._validtune_select(X_folds, y_folds, gamma_mat, p, q)
            
            retry_count += 1
        
        if lambda_opt_idx == 0 or lambda_opt_idx == L - 1:
            logger.warning(f"Could not find interior optimum. Using boundary lambda.")
        
        logger.info(f"Optimal lambda: {lambda_grid[lambda_opt_idx]:.2e} (idx={lambda_opt_idx})")
        
        # --- 7. Extract coefficients and refit ---
        J_0_pen, J_y_pen, _, _ = self._extract_coefficients_at_lambda(gamma_mat, lambda_opt_idx, p, q)
        graph = (J_0_pen + J_y_pen) != 0
        
        J_0_refit, J_y_refit, h_0_refit, h_y_refit = \
            self._refit_unpenalized(X_vals, y_vals, p, q, graph)
        
        # --- 8. Store coefficients ---
        self._store_coefficients(J_0_refit, J_y_refit, h_0_refit, h_y_refit)
    
    def _fit_solution_path_node(self, X, y, node_j, p, q, C_grid):
        """
        Fit solution path for node j across all lambdas (C values).
        """
        target = X[:, node_j]
        
        # Matriz de diseño excluyendo la columna node_j de X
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
                        C=C, l1_ratio=1, solver='saga',
                        max_iter=1000, fit_intercept=True, 
                        warm_start=(lambda_idx > 0)
                    )
                    
                    if lambda_idx > 0:
                        model.coef_ = coefs_all[:, lambda_idx-1].reshape(1, -1)
                        model.intercept_ = np.array([intercepts_all[lambda_idx-1]])
                    
                    model.fit(X_design, target)
                    
                    coefs_all[:, lambda_idx] = model.coef_[0]
                    intercepts_all[lambda_idx] = model.intercept_[0]
                    
                    if any(issubclass(w_.category, ConvergenceWarning) for w_ in w):
                        logger.debug(f"Node {node_j}, lambda {lambda_idx}: ConvergenceWarning (C={C:.2e})")
            
            except Exception as e:
                logger.warning(f"Error fitting node {node_j}, lambda {lambda_idx}: {e}")
                if lambda_idx > 0:
                    coefs_all[:, lambda_idx] = coefs_all[:, lambda_idx-1]
                    intercepts_all[lambda_idx] = intercepts_all[lambda_idx-1]
        
        return coefs_all, intercepts_all
    
    def _validtune_select(self, X_folds, y_folds, gamma_mat, p, q):
        """
        Select lambda using validtune: fold k validates with fold k+1.
        """
        K = len(X_folds)
        L = max([gamma_mat[(k, j)][0].shape[1] for k in range(K) for j in range(p)])
        
        likeli = np.zeros((L, K))
        
        for k in range(K):
            # Validate fold k with fold k+1 (circular)
            test_k = (k + 1) % K
            X_test = X_folds[test_k]
            y_test = y_folds[test_k]
            
            for lambda_idx in range(L):
                # Compute loss using coefficients from fold k, evaluated on fold test_k
                loss_l = self._compute_loss_all_nodes(
                    X_test, y_test, gamma_mat, k, lambda_idx, p, q
                )
                likeli[lambda_idx, k] = loss_l
        
        # Average loss across folds and select best lambda
        avg_likeli = np.mean(likeli, axis=1)
        lambda_opt_idx = np.argmin(avg_likeli)
        
        return lambda_opt_idx, likeli
    
    def _compute_loss_all_nodes(self, X, y, gamma_mat, fold_k, lambda_idx, p, q):
        """Compute logistic loss for all nodes at a given lambda and fold."""
        loss_total = 0.0
        
        for node_j in range(p):
            coefs, intercepts = gamma_mat[(fold_k, node_j)]
            
            if lambda_idx >= coefs.shape[1]:
                lambda_idx = coefs.shape[1] - 1
            
            coef_j = coefs[:, lambda_idx]
            intercept_j = intercepts[lambda_idx]
            
            # Logistic loss for node j
            X_design = self._create_design_matrix(X, y, exclude_node=node_j)
            target_j = y[:, 0]  # Assuming single y
            
            # Predictions
            z = X_design @ coef_j + intercept_j
            proba_1 = 1.0 / (1.0 + np.exp(-z))
            proba_1 = np.clip(proba_1, 1e-15, 1 - 1e-15)
            
            # Log-loss
            loss = -(target_j * np.log(proba_1) + (1 - target_j) * np.log(1 - proba_1))
            loss_total += loss.mean()
        
        return loss_total / p  # Average over nodes
    
    def _extract_coefficients_at_lambda(self, gamma_mat, lambda_idx, p, q):
        """Extract J_0, J_y, h_0, h_y at optimal lambda."""
        K = max(k for k, _ in gamma_mat.keys()) + 1
        
        J_0 = np.zeros((p, p))
        J_y = np.zeros((p, p))
        h_0 = np.zeros(p)
        h_y = np.zeros(p)
        
        for node_j in range(p):
            coefs, intercepts = gamma_mat[(0, node_j)]
            
            if lambda_idx >= coefs.shape[1]:
                lambda_idx = coefs.shape[1] - 1
            
            coef_j = coefs[:, lambda_idx]
            intercept_j = intercepts[lambda_idx]
            
            h_0[node_j] = intercept_j
            
            # Structure when exclude_node=node_j:
            # [x_1,...,x_{j-1}, x_{j+1},...,x_p (p-1 total), 
            #  y (q), 
            #  x_1*y,...,x_{j-1}*y, x_{j+1}*y,...,x_p*y ((p-1)*q total)]
            
            n_x = p - 1
            n_y = q
            n_xy = (p - 1) * q
            
            # Extract X coefficients and insert 0 for node_j
            x_coefs = coef_j[:n_x]
            J_0[node_j, :] = np.insert(x_coefs, node_j, 0)
            
            # Extract y coefficients
            y_coefs = coef_j[n_x:n_x + n_y]
            h_y[node_j] = y_coefs[0] if len(y_coefs) > 0 else 0
            
            # Extract X*y coefficients and insert 0 for node_j
            xy_coefs = coef_j[n_x + n_y:n_x + n_y + n_xy]
            J_y[node_j, :] = np.insert(xy_coefs, node_j, 0)
        
        return J_0, J_y, h_0, h_y
    
    def _refit_unpenalized(self, X, y, p, q, graph):
        """
        Refit without penalization on the selected graph.
        """
        logger.info("Refitting unpenalized model on selected graph...")
        
        J_0 = np.zeros((p, p))
        J_y = np.zeros((p, p))
        h_0 = np.zeros(p)
        h_y = np.zeros(p)
        
        for node_j in range(p):
            target = y[:, 0]
            
            # Design matrix (exclude node_j)
            X_design = self._create_design_matrix(X, y, exclude_node=node_j)
            
            # Get active neighbors from graph
            active_neighbors = np.where(graph[node_j])[0]
            
            if len(active_neighbors) == 0:
                # Isolated node: just fit intercept
                model = LogisticRegression(
                    C=np.inf, solver='lbfgs',
                    max_iter=1000, fit_intercept=True
                )
                model.fit(np.ones((len(y), 1)), target)
                h_0[node_j] = model.intercept_[0]
            else:
                # Map active neighbors to their positions in the reduced design matrix
                # When exclude_node=node_j:
                # - X columns: 0 to p-2 (p-1 total)
                # - y columns: p-1 to p-1+q-1
                # - X*y columns: p-1+q onwards
                
                cols_to_keep = []
                
                # Map neighbor indices to X columns in reduced matrix
                for neighbor in active_neighbors:
                    if neighbor < node_j:
                        col_idx = neighbor
                    else:
                        col_idx = neighbor - 1  # shift down because node_j is excluded
                    cols_to_keep.append(col_idx)
                
                # Add y column(s)
                y_col_start = p - 1
                cols_to_keep.extend(range(y_col_start, y_col_start + q))
                
                # Add X*y interaction columns for active neighbors
                xy_col_start = p - 1 + q
                for neighbor in active_neighbors:
                    if neighbor < node_j:
                        xy_col_idx = neighbor
                    else:
                        xy_col_idx = neighbor - 1
                    # Each neighbor has q columns of interactions
                    cols_to_keep.extend(range(xy_col_start + xy_col_idx * q, 
                                            xy_col_start + (xy_col_idx + 1) * q))
                
                X_active = X_design[:, cols_to_keep]
                
                model = LogisticRegression(
                    C=np.inf, solver='lbfgs',
                    max_iter=1000, fit_intercept=True
                )
                model.fit(X_active, target)
                
                coef = model.coef_[0]
                h_0[node_j] = model.intercept_[0]
                
                # Extract coefficients in correct order
                n_neighbor_coefs = len(active_neighbors)
                J_0[node_j, active_neighbors] = coef[:n_neighbor_coefs]
                h_y[node_j] = coef[n_neighbor_coefs] if q > 0 else 0
                J_y[node_j, active_neighbors] = coef[n_neighbor_coefs + q:n_neighbor_coefs + q + n_neighbor_coefs]
        
        return J_0, J_y, h_0, h_y
    
    def _make_symmetric(self, J, criterion='min'):
        """Symmetrize matrix preserving coefficient values."""
        J_T = J.T
        
        if criterion == 'min':
            # AND: keep value only if both are nonzero
            result = np.where((J != 0) & (J_T != 0), (J + J_T) / 2, 0)
        else:
            # OR: keep value if any is nonzero
            result = np.where((J != 0) | (J_T != 0), (J + J_T) / 2, 0)
        
        return result
    def _run_subsample_ising(self, b_idx, index_list, X_vals, y_vals, p, q, C_grid):
        """
        Ejecuta el fit del Ising Model nodo a nodo para el subsamble b 
        a lo largo de toda la grilla de lambdas/C_grid.
        
        Retorna:
            adj_matrices: np.ndarray booleano de forma (L, p, p)
        """
        # 1. Extraer los datos del subsamble b
        sub_idx = index_list[b_idx]
        X_sub = X_vals[sub_idx]
        y_sub = y_vals[sub_idx]
        
        L = len(C_grid)
        
        # Dict para almacenar coeficientes e interceptos de cada nodo en este subsamble b
        # Mantiene la estructura que espera tu `_extract_from_replica`
        gamma_mat_sub = {}
        
        # 2. Ajustar el path de solución para CADA nodo en este subsamble
        for node_j in range(p):
            coefs, intercepts = self._fit_solution_path_node(
                X=X_sub, y=y_sub, node_j=node_j, p=p, q=q, C_grid=C_grid
            )
            # Guardamos usando (b_idx, node_j) como clave
            gamma_mat_sub[(b_idx, node_j)] = (coefs, intercepts)
        
        # 3. Construir la matriz de adyacencia simétrica para cada lambda (l_idx)
        adj_matrices = np.zeros((L, p, p), dtype=bool)
        
        for l_idx in range(L):
            # Usamos TU _extract_from_replica pasando el b_idx
            J_0, J_y, _, _ = self._extract_from_replica(
                gamma_mat=gamma_mat_sub, 
                replica_k=b_idx, 
                lambda_idx=l_idx, 
                p=p, 
                q=q
            )
            
            # Unir la matriz de acoplamiento base (J_0) y la modulada por covariables (J_y)
            # Una arista existe si hay efecto directo O interactivo con covariables
            raw_graph = (np.abs(J_0) + np.abs(J_y)) > 1e-5
            
            # Eliminar la diagonal principal
            np.fill_diagonal(raw_graph, False)
            
            # Simetrización mediante Regla AND (ambos nodos deben seleccionarse mutuamente)
            # Si prefieres la regla OR, cambia a: raw_graph | raw_graph.T
            sym_graph = raw_graph & raw_graph.T 
            
            adj_matrices[l_idx] = sym_graph
            
        return adj_matrices

    def _extract_from_replica(self, gamma_mat, replica_k, lambda_idx, p, q):
        """Extract J_0, J_y at a specific replica and lambda."""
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
            
            x_coefs = coef_j[:n_x]
            J_0[node_j, :] = np.insert(x_coefs, node_j, 0)
            
            h_y[node_j] = coef_j[n_x:n_x + n_y][0] if n_y > 0 else 0
            
            xy_coefs = coef_j[n_x + n_y:]
            J_y[node_j, :] = np.insert(xy_coefs, node_j, 0)
        
        return J_0, J_y, h_0, h_y

    def _fit_with_stable(self, X_vals, y_vals, p, q,
                        PFER=0.1, n_partitions=100,
                        pi_min=0.5, pi_max=0.9, seed=None):
        """
        Fit estable usando el framework de Stability Selection (Meinshausen & Bühlmann 2010).
        """
        n = len(X_vals)
        n_edges = p * (p - 1) / 2 # Total de aristas posibles M
        
        # --- 1. Generar n/2 subsamples con RepeatedKFold ---
        # n_splits=2 garantiza submuestras de tamaño aprox n/2
        rkf = RepeatedKFold(n_splits=2, n_repeats=int(n_partitions // 2), random_state=seed)
        index_list = [train_idx for train_idx, _ in rkf.split(X_vals)]
        B = len(index_list)
        
        logger.info(f"Ejecutando Stability Selection con B={B} subsambles de tamaño n/2={n//2}")

        # --- 2. Definir Grilla de C / Lambda ---
        lambda_grid = self._create_lambda_grid(L=25)
        C_grid = 1.0 / lambda_grid
        L = len(C_grid)

        # --- 3. Estimar grafos en paralelo para cada subsamble ---
        fun_k = partial(self._run_subsample_ising, index_list=index_list, 
                        X_vals=X_vals, y_vals=y_vals, p=p, q=q, C_grid=C_grid)
        
        if hasattr(self, 'n_jobs') and self.n_jobs > 1:
            with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
                results_subsample = list(executor.map(fun_k, range(B)))
        else:
            results_subsample = [fun_k(b_idx) for b_idx in range(B)]

        # Shapes: (B, L, p, p)
        # B: Subsamples, L: Lambdas, p: Nodos, p: Nodos
        NE = np.stack(results_subsample, axis=0)

        # --- 4. Frecuencia de Selección (Pi_hat) y q(lambda) ---
        # Pi_hat(lambda_l, i, j): Frecuencia empírica con la que aparece la arista (i,j) en lambda_l
        freq_selected = np.mean(NE, axis=0) # Shape: (L, p, p)
        
        # q_lambda: Número promedio de aristas seleccionadas por el modelo bajo el parámetro lambda
        # Solo tomamos la parte triangular superior para no duplicar conteo de aristas no dirigidas
        triu_indices = np.triu_indices(p, k=1)
        
        # Sumamos sobre las aristas únicas seleccionadas en cada subsamble y promediamos sobre B
        edges_per_subsample = np.sum(NE[:, :, triu_indices[0], triu_indices[1]], axis=-1) # Shape: (B, L)
        qhat_lambda = np.mean(edges_per_subsample, axis=0) # Shape: (L,)

        # --- 5. Filtrado por Cotas PFER ---
        q_min_val = np.sqrt(n_edges * PFER * (2 * pi_min - 1))
        q_max_val = np.sqrt(n_edges * PFER * (2 * pi_max - 1))

        assert q_min_val >= 0, f"q_min={q_min_val:.3f} < 0. Aumenta PFER o pi_min."
        assert q_max_val < n_edges, f"q_max={q_max_val:.3f} > {n_edges}. Reduce PFER o pi_max."

        # Aceptamos valores de lambda cuyo qhat está en el rango permitido
        accepted_lambda = (qhat_lambda >= q_min_val) & (qhat_lambda <= q_max_val)
        
        if not np.any(accepted_lambda):
            raise ValueError(
                f"Ningún lambda generó un qhat en el rango [{q_min_val:.2f}, {q_max_val:.2f}]. "
                f"Valores de qhat obtenidos: {qhat_lambda}. Modifica la grilla de lambdas/C."
            )

        # --- 6. Selección de Lambda óptimo o Máxima Estabilidad ---
        # Filtramos solo los lambdas aceptados
        valid_indices = np.where(accepted_lambda)[0]
        
        # Opción Teórica Estándar: Máxima probabilidad a lo largo de los lambdas aceptables
        # Pi_max(i, j) = max_{lambda aceptado} Pi(lambda, i, j)
        freq_max = np.max(freq_selected[valid_indices, :, :], axis=0) # Shape: (p, p)
        
        # Promedio del q en la zona aceptada para calcular el umbral teórico final
        q_avg = np.mean(qhat_lambda[valid_indices])
        threshold_opt = (1 + (q_avg**2) / (n_edges * PFER)) / 2
        
        # Aseguramos que el umbral esté al menos en 0.5 (teoría M&B)
        threshold_opt = max(0.51, min(0.99, threshold_opt))

        # --- 7. Grafo Final Estable ---
        stable_graph = freq_max > threshold_opt
        np.fill_diagonal(stable_graph, False)

        logger.info(f"Stability selection completada. Umbral usado: {threshold_opt:.3f}. Aristas encontradas: {np.sum(stable_graph)//2}")

        # --- 8. Refit no penalizado sobre la estructura encontrada ---
        J_0_refit, J_y_refit, h_0_refit, h_y_refit = \
            self._refit_unpenalized(X_vals, y_vals, p, q, stable_graph)

        self._store_coefficients(J_0_refit, J_y_refit, h_0_refit, h_y_refit)
        
        return stable_graph
    
    def _store_coefficients(self, J_0, J_y, h_0, h_y):
        """Store symmetrized coefficients."""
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