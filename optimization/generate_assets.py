import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add code directory to path explicitly
code_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'code'))
sys.path.append(code_dir)

print(f"Added {code_dir} to sys.path")

try:
    from logistic import binary_loss, gd_fit, newton_fit
    from plotting import plot_contours, plot_loss_curve
    from graphs import create_logistic_graph
except ImportError as e:
    print(f"Import failed: {e}")
    print(f"sys.path is: {sys.path}")
    sys.exit(1)

def generate_assets():
    np.random.seed(42)
    output_dir = os.path.join(os.path.dirname(__file__), 'assets')
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating assets...")
    
    # 1. Binary Logistic GD Path (d=2)
    # Generate synthetic data
    n = 100
    X = np.random.randn(n, 2)
    true_w = np.array([1.5, -0.5])
    z = X @ true_w
    p = 1 / (1 + np.exp(-z))
    y = (np.random.rand(n) < p).astype(int)
    
    # Run GD
    w_gd, hist_gd = gd_fit(X, y, lr=0.5, max_iter=50)
    
    # Plot
    plt_obj = plot_contours(X, y, hist_gd, binary_loss, title="Gradient Descent Path (LR=0.5)")
    plt_obj.savefig(os.path.join(output_dir, 'binary_gd_path.png'))
    plt_obj.close()
    
    # 2. Newton Path
    w_newton, hist_newton = newton_fit(X, y, max_iter=10)
    plt_obj = plot_contours(X, y, hist_newton, binary_loss, title="Newton's Method Path")
    plt_obj.savefig(os.path.join(output_dir, 'binary_newton_path.png'))
    plt_obj.close()
    
    # 3. Computational Graph
    fig = create_logistic_graph()
    fig.savefig(os.path.join(output_dir, 'logistic_graph.png'))
    plt.close()
    
    # 4. Ill-conditioned example
    # Create correlated features
    X_ill = X.copy()
    X_ill[:, 1] = X_ill[:, 0] + 0.1 * np.random.randn(n)
    w_ill, hist_ill = gd_fit(X_ill, y, lr=0.1, max_iter=100)
    
    plt_obj = plot_contours(X_ill, y, hist_ill, binary_loss, title="GD on Ill-conditioned Data")
    plt_obj.savefig(os.path.join(output_dir, 'ill_conditioned_gd.png'))
    plt_obj.close()
    
    print("Assets generated successfully.")

if __name__ == "__main__":
    generate_assets()
