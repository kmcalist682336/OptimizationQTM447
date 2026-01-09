import numpy as np

def softmax(Z):
    """
    Compute softmax values for each row of Z.
    Z: (n, K)
    Returns: (n, K) probability matrix
    """
    # Subtract max for numerical stability
    Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

def one_hot_encode(y, K):
    """
    Convert labels to one-hot encoding.
    y: (n,)
    K: number of classes
    Returns: (n, K)
    """
    n = len(y)
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1
    return Y

def multinomial_loss(W, X, y, lam=0.0):
    """
    Compute multinomial cross-entropy loss.
    W: (d, K) weight matrix
    X: (n, d) design matrix
    y: (n,) labels {0, ..., K-1}
    lam: regularization strength
    
    Returns: scalar loss
    """
    n = X.shape[0]
    Z = X @ W
    P = softmax(Z)
    
    # Select probabilities corresponding to true class
    # P[i, y[i]]
    correct_logprobs = -np.log(P[np.arange(n), y] + 1e-15)
    loss = np.sum(correct_logprobs) / n
    
    reg = 0.5 * lam * np.sum(W**2)
    return loss + reg

def multinomial_gradient(W, X, y, lam=0.0):
    """
    Compute gradient of multinomial cross-entropy loss.
    W: (d, K)
    X: (n, d)
    y: (n,)
    
    Returns: (d, K) gradient matrix
    """
    n, d = X.shape
    K = W.shape[1]
    
    Z = X @ W
    P = softmax(Z)
    Y_onehot = one_hot_encode(y, K)
    
    # Gradient: X.T @ (P - Y) / n + lam * W
    # Shape: (d, n) @ (n, K) -> (d, K)
    grad = X.T @ (P - Y_onehot) / n + lam * W
    return grad

def multinomial_hessian_explicit(W, X, y, lam=0.0):
    """
    Compute full Hessian of multinomial logistic regression.
    WARNING: Returns (d*K, d*K) matrix. Expensive!
    
    W: (d, K)
    X: (n, d)
    y: (n,)
    """
    n, d = X.shape
    K = W.shape[1]
    
    Z = X @ W
    P = softmax(Z) # (n, K)
    
    # The Hessian is a block matrix of K x K blocks, each block is d x d.
    # H_{jk} = (1/n) * X.T @ S_{jk} @ X
    # where S_{jk} is diagonal matrix with entries P_ij * (delta_jk - P_ik)
    
    H = np.zeros((d*K, d*K))
    
    for j in range(K):
        for k in range(K):
            # Diagonal elements for the weighting matrix
            # For each sample i: p_ij * (delta_jk - p_ik)
            delta_jk = 1.0 if j == k else 0.0
            weights = P[:, j] * (delta_jk - P[:, k]) # (n,)
            
            # Compute block (j, k)
            # X.T @ diag(weights) @ X
            block = (X.T * weights) @ X / n
            
            # Place in big matrix
            # Rows j*d to (j+1)*d, Cols k*d to (k+1)*d
            H[j*d:(j+1)*d, k*d:(k+1)*d] = block
            
    if lam > 0:
        H += lam * np.eye(d*K)
        
    return H

def gd_fit(X, y, K, lr=0.1, max_iter=1000, tol=1e-6, lam=0.0, verbose=False):
    """
    Gradient Descent for multinomial logistic regression.
    """
    n, d = X.shape
    W = np.zeros((d, K))
    history = []
    
    for i in range(max_iter):
        loss = multinomial_loss(W, X, y, lam)
        grad = multinomial_gradient(W, X, y, lam)
        
        history.append({'iter': i, 'loss': loss, 'W': W.copy(), 'grad_norm': np.linalg.norm(grad)})
        
        if np.linalg.norm(grad) < tol:
            if verbose: print(f"Converged at iter {i}")
            break
            
        W = W - lr * grad
        
    return W, history

def newton_fit_small(X, y, K, max_iter=100, tol=1e-6, lam=0.0, verbose=False):
    """
    Newton's Method for multinomial logistic regression (small scale only).
    Flattens W to (d*K,) vector for update.
    """
    n, d = X.shape
    W = np.zeros((d, K))
    history = []
    
    for i in range(max_iter):
        loss = multinomial_loss(W, X, y, lam)
        grad = multinomial_gradient(W, X, y, lam) # (d, K)
        
        history.append({'iter': i, 'loss': loss, 'W': W.copy(), 'grad_norm': np.linalg.norm(grad)})
        
        if np.linalg.norm(grad) < tol:
            if verbose: print(f"Converged at iter {i}")
            break
            
        H = multinomial_hessian_explicit(W, X, y, lam) # (d*K, d*K)
        
        # Flatten grad to match H
        grad_flat = grad.reshape(-1, order='C') # Check order consistency!
        # We usually stack columns or rows. Let's stick to row-major (C) for now, 
        # meaning W[0,0], W[0,1]... but wait.
        # The Hessian construction above:
        # Blocks are indexed by class j, k.
        # Block (j, k) corresponds to interaction between w_j and w_k.
        # This implies the vector is [w_0; w_1; ...; w_{K-1}] where w_j is column vector.
        # So we need to flatten column-major (Fortran order) effectively if we view W as columns.
        # Let's re-verify Hessian indexing.
        # H[j*d:(j+1)*d, ...] corresponds to derivative w.r.t w_j (the j-th column of W).
        # So the flat vector should be [w_0^T, w_1^T, ...]^T.
        # W is (d, K). w_j is W[:, j].
        # So we want to flatten by concatenating columns.
        
        grad_flat = grad.flatten(order='F') # Column-major
        
        try:
            delta_flat = np.linalg.solve(H, grad_flat)
        except np.linalg.LinAlgError:
            if verbose: print("Hessian singular")
            delta_flat = grad_flat
            
        # Reshape delta back to (d, K)
        delta = delta_flat.reshape((d, K), order='F')
        
        W = W - delta
        
    return W, history
