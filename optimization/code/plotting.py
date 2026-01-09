import numpy as np
import matplotlib.pyplot as plt

def plot_contours(X, y, w_history, loss_func, title="Gradient Descent Path"):
    """
    Plot 2D contours of the loss function and the optimization path.
    Only works for d=2 (or d=3 with bias, if we fix bias).
    Assuming X has no bias column for visualization simplicity, or we handle it.
    """
    # Setup grid
    w_hist = np.array([h['w'] for h in w_history])
    
    if w_hist.shape[1] != 2:
        print("Can only plot contours for 2 parameters")
        return

    w0_min, w0_max = w_hist[:, 0].min() - 1, w_hist[:, 0].max() + 1
    w1_min, w1_max = w_hist[:, 1].min() - 1, w_hist[:, 1].max() + 1
    
    w0_vals = np.linspace(w0_min, w0_max, 100)
    w1_vals = np.linspace(w1_min, w1_max, 100)
    W0, W1 = np.meshgrid(w0_vals, w1_vals)
    
    Z = np.zeros_like(W0)
    for i in range(W0.shape[0]):
        for j in range(W0.shape[1]):
            w_curr = np.array([W0[i, j], W1[i, j]])
            Z[i, j] = loss_func(w_curr, X, y)
            
    plt.figure(figsize=(8, 6))
    cp = plt.contour(W0, W1, Z, levels=20, cmap='viridis')
    plt.colorbar(cp)
    
    plt.plot(w_hist[:, 0], w_hist[:, 1], 'r.-', label='Path')
    plt.scatter(w_hist[0, 0], w_hist[0, 1], c='green', marker='o', s=100, label='Start')
    plt.scatter(w_hist[-1, 0], w_hist[-1, 1], c='red', marker='x', s=100, label='End')
    
    plt.title(title)
    plt.xlabel('w0')
    plt.ylabel('w1')
    plt.legend()
    plt.grid(True)
    return plt

def plot_loss_curve(history, title="Loss vs Iteration"):
    iterations = [h['iter'] for h in history]
    losses = [h['loss'] for h in history]
    
    plt.figure(figsize=(8, 4))
    plt.plot(iterations, losses, 'b-')
    plt.title(title)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True)
    return plt
