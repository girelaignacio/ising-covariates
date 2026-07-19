# src/sufficientMRF/parametric.py
import numpy as np
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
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
    
    def fit(self, X, y, n_folds: int = None, lambda_grid=None, 
            auto_expand_lambda=True, max_retries=3):
        """
        Fit Ising model using Chen-Levina approach with replicas and validtune.
        
        Args:
            X: (n, p) DataFrame or array with binary features
            y: (n,) or (n,1) Series or array with binary covariate
            n_folds: number of cross-validation folds.
            lambda_grid: grid of C values (inverse of lambda).
                        If None, uses exponential grid [1e-4, 1e0]
            auto_expand_lambda: if True, automatically expands grid if optimal lambda
                                falls on boundary
            max_retries: max retries if lambda is on boundary
        """
        logger.info("Fitting Ising model")
        
        # Convert to numpy
        X_vals = X.values if hasattr(X, 'values') else np.asarray(X)
        y_vals = y.values.reshape(-1, 1) if hasattr(y, 'values') else np.asarray(y).reshape(-1, 1)
        
        n, p = X_vals.shape
        q = y_vals.shape[1]
        
        # --- 1. Adaptive number of folds ---
        if n_folds is None:
            n_folds = max(5, min(10, n // 500))
        logger.info(f"Using {n_folds} disjoint data folds (n={n})")
        
        # --- 2. Create disjoint stratified folds ---
        X_folds, y_folds = self._create_balanced_folds(
            X_vals, y_vals, n_folds
        )
        
        # --- 3. Lambda grid ---
        lambda_grid = self._Ls if isinstance(self._Ls, (list, np.ndarray)) else None
        if lambda_grid is None:
            lambda_grid = self._create_lambda_grid(L=self._n_lambda)
        C_grid = 1.0 / lambda_grid  # Convert to C (inverse of lambda)
        L = len(C_grid)
        
        logger.info(f"Lambda grid: {len(lambda_grid)} values "
                f"[{lambda_grid.min():.2e}, {lambda_grid.max():.2e}]")
        
        # --- 4. Fit solution path for each fold ---
        # Shape: (n_features_per_node, L, n_folds, p)
        gamma_mat = self._fit_all_folds(
            X_folds, y_folds, p, q, C_grid
        )
        
        # --- 5. Validtune: choose lambda ---
        lambda_opt_idx, likeli = self._validtune_select(
            X_folds, y_folds, gamma_mat, p, q
        )
        
        # Check if lambda is at boundary
        retry_count = 0
        while (lambda_opt_idx == 0 or lambda_opt_idx == L - 1) and \
                auto_expand_lambda and retry_count < max_retries:
            
            logger.warning(
                f"Lambda optimal at boundary (idx={lambda_opt_idx}/{L-1}). "
                f"Expanding grid and retrying (attempt {retry_count + 1}/{max_retries})..."
            )
            
            # Expand grid
            lambda_grid = self._expand_lambda_grid(
                lambda_grid, direction='both' if lambda_opt_idx == 0 else 'upper'
            )
            C_grid = 1.0 / lambda_grid
            L = len(C_grid)
            
            # Refit solution path
            gamma_mat = self._fit_all_folds(
                X_folds, y_folds, p, q, C_grid
            )
            
            # Revalidate
            lambda_opt_idx, likeli = self._validtune_select(
                X_folds, y_folds, gamma_mat, p, q
            )
            
            retry_count += 1
        
        if lambda_opt_idx == 0 or lambda_opt_idx == L - 1:
            logger.warning(
                f"Could not find interior optimum after {max_retries} attempts. "
                f"Using boundary lambda (idx={lambda_opt_idx})."
            )
        
        lambda_opt = lambda_grid[lambda_opt_idx]
        C_opt = C_grid[lambda_opt_idx]
        logger.info(f"Optimal lambda: {lambda_opt:.2e} (C={C_opt:.2e}, idx={lambda_opt_idx})")
        
        # --- 6. Extract penalized coefficients at optimal lambda ---
        J_0_penalized, J_y_penalized, h_0_penalized, h_y_penalized = \
            self._extract_coefficients_at_lambda(
                gamma_mat, lambda_opt_idx, p, q
            )
        
        # --- 7. Determine graph from penalized coefficients ---
        graph_conserv  = (J_0_penalized + J_y_penalized) != 0
        graph_nconserv = (J_0_penalized + J_y_penalized) != 0  # For now, same as conserv
        # (symmetrization happens in refit)
        
        # --- 8. Refit without penalization on selected graph ---
        J_0_refit, J_y_refit, h_0_refit, h_y_refit = \
            self._refit_unpenalized(
                X_vals, y_vals, p, q, graph_conserv
            )
        
        # --- 9. Symmetrize and store coefficients ---
        self._coefs_conserv = {
            'J_0': self._make_symmetric(J_0_refit, criterion='min'),
            'J_y': self._make_symmetric(J_y_refit, criterion='min'),
            'h_0': h_0_refit.reshape(-1, 1),
            'h_y': h_y_refit.reshape(-1, 1)
        }
        
        self._coefs_nconserv = {
            'J_0': self._make_symmetric(J_0_refit, criterion='max'),
            'J_y': self._make_symmetric(J_y_refit, criterion='max'),
            'h_0': h_0_refit.reshape(-1, 1),
            'h_y': h_y_refit.reshape(-1, 1)
        }
        
        self._graph_conserv  = (self._coefs_conserv['J_0']  + self._coefs_conserv['J_y'])  != 0
        self._graph_nconserv = (self._coefs_nconserv['J_0'] + self._coefs_nconserv['J_y']) != 0
        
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
    
    def _fit_solution_path_node(self, X, y, node_j, p, q, C_grid):
        """
        Fit solution path for node j across all lambdas (C values).
        
        Returns:
            coefs: (n_features, L) coefficients for each lambda
            intercepts: (L,) intercepts for each lambda
        """
        target = y[:, 0] if y.shape[1] == 1 else y[:, 0]  # Assuming single y for now
        
        # Create design matrix excluding node j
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
                    
                    # Warm start from previous lambda
                    if lambda_idx > 0:
                        model.coef_ = coefs_all[:, lambda_idx-1].reshape(1, -1)
                        model.intercept_ = np.array([intercepts_all[lambda_idx-1]])
                    
                    model.fit(X_design, target)
                    
                    coefs_all[:, lambda_idx] = model.coef_[0]
                    intercepts_all[lambda_idx] = model.intercept_[0]
                    
                    # Log convergence warnings
                    if any(issubclass(w_.category, ConvergenceWarning) for w_ in w):
                        logger.debug(f"Node {node_j}, lambda {lambda_idx}: "
                                f"ConvergenceWarning (C={C:.2e})")
            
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
