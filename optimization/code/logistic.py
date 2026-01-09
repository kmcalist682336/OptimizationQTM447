import numpy as np

def sigmoid(z):
    """
    Compute the sigmoid function.
    z: scalar or array
    Returns: 1 / (1 + exp(-z))
    """
    return 1.0 / (1.0 + np.exp(-z))

def binary_loss(w, X, y, lam=0.0):
    """
    Compute binary cross-entropy loss with L2 regularization.
    w: (d,) weight vector (includes bias if X has bias column)
    X: (n, d) design matrix
    y: (n,) labels {0, 1}
    lam: regularization strength
    
    Returns: scalar loss
    """
    z = X @ w
    p = sigmoid(z)
    # Clip p to avoid log(0)
    epsilon = 1e-15
    p = np.clip(p, epsilon, 1 - epsilon)
    
    n = X.shape[0]
    loss = -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) / n
    reg = 0.5 * lam * np.sum(w**2)
    return loss + reg

def binary_gradient(w, X, y, lam=0.0):
    """
    Compute gradient of binary cross-entropy loss.
    w: (d,)
    X: (n, d)
    y: (n,)
    
    Returns: (d,) gradient vector
    """
    n = X.shape[0]
    z = X @ w
    p = sigmoid(z)
    
    # Gradient: X.T @ (p - y) / n + lam * w
    grad = X.T @ (p - y) / n + lam * w
    return grad

def binary_hessian(w, X, y, lam=0.0):
    """
    Compute Hessian of binary cross-entropy loss.
    w: (d,)
    X: (n, d)
    y: (n,)
    
    Returns: (d, d) Hessian matrix
    """
    n = X.shape[0]
    z = X @ w
    p = sigmoid(z)
    
    # W is diagonal matrix of p(1-p)
    # We can compute X.T @ W @ X efficiently
    # H = (X.T * (p * (1-p))) @ X / n + lam * I
    
    weights = p * (1 - p)
    # Broadcasting weights: multiply each column of X.T by weights
    # equivalent to X.T @ diag(weights)
    XtW = X.T * weights 
    H = XtW @ X / n
    
    if lam > 0:
        H += lam * np.eye(len(w))
        
    return H

def gd_fit(X, y, lr=0.1, max_iter=1000, tol=1e-6, lam=0.0, verbose=False):
    """
    Gradient Descent for binary logistic regression.
    """
    n, d = X.shape
    w = np.zeros(d)
    history = []
    
    for i in range(max_iter):
        loss = binary_loss(w, X, y, lam)
        grad = binary_gradient(w, X, y, lam)
        
        history.append({'iter': i, 'loss': loss, 'w': w.copy(), 'grad_norm': np.linalg.norm(grad)})
        
        if np.linalg.norm(grad) < tol:
            if verbose: print(f"Converged at iter {i}")
            break
            
        w = w - lr * grad
        
    return w, history

def newton_fit(X, y, max_iter=100, tol=1e-6, lam=0.0, verbose=False):
    """
    Newton's Method for binary logistic regression.
    """
    n, d = X.shape
    w = np.zeros(d)
    history = []
    
    for i in range(max_iter):
        loss = binary_loss(w, X, y, lam)
        grad = binary_gradient(w, X, y, lam)
        H = binary_hessian(w, X, y, lam)
        
        history.append({'iter': i, 'loss': loss, 'w': w.copy(), 'grad_norm': np.linalg.norm(grad)})
        
        if np.linalg.norm(grad) < tol:
            if verbose: print(f"Converged at iter {i}")
            break
            
        # Solve H * delta = grad
        # Use solve instead of inv for stability
        try:
            delta = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            # Fallback if H is singular (rare with regularization)
            if verbose: print("Hessian singular, using gradient descent step")
            delta = grad 
            
        w = w - delta
        
    return w, history
