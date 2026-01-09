import os

pages = {}

pages['optimization/01_matrix_derivatives.qmd'] = r'''---
title: "01: Matrix Derivatives"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

To train machine learning models, we need to minimize loss functions $L(\theta)$. This requires computing derivatives with respect to parameter vectors and matrices. When our parameters are vectors or matrices (like weights in logistic regression), we need **matrix calculus**.

While you can always expand everything into scalar sums, compute partial derivatives $\partial L / \partial \theta_{ij}$, and then re-assemble them, matrix calculus rules allow us to work directly with the objects, which is faster and less error-prone.

# Matrix Derivative Rules

We will cover standard rules that allow us to differentiate scalar fields with respect to vectors and matrices.

## Rule 1: Linear Forms

For a constant vector $\mathbf{a} \in \mathbb{R}^d$ and variable vector $\mathbf{x} \in \mathbb{R}^d$:

$$ \frac{\partial}{\partial \mathbf{x}} (\mathbf{a}^T \mathbf{x}) = \mathbf{a} $$

### Derivation via Index Notation

1.  **Matrix Form**: $f(\mathbf{x}) = \mathbf{a}^T \mathbf{x}$
2.  **Expand Sum**: $f(\mathbf{x}) = \sum_{i=1}^d a_i x_i$
3.  **Partial Derivative**: $\frac{\partial f}{\partial x_k} = a_k$
4.  **Re-assemble**: The gradient vector is $\begin{bmatrix} a_1 \\ \vdots \\ a_d \end{bmatrix} = \mathbf{a}$.

## Rule 2: Quadratic Forms

For a square matrix $\mathbf{A} \in \mathbb{R}^{d \times d}$:

$$ \frac{\partial}{\partial \mathbf{x}} (\mathbf{x}^T \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^T)\mathbf{x} $$

If $\mathbf{A}$ is symmetric ($\mathbf{A} = \mathbf{A}^T$):
$$ \frac{\partial}{\partial \mathbf{x}} (\mathbf{x}^T \mathbf{A} \mathbf{x}) = 2\mathbf{A}\mathbf{x} $$

### Derivation via Index Notation

1.  **Matrix Form**: $f(\mathbf{x}) = \mathbf{x}^T \mathbf{A} \mathbf{x}$
2.  **Expand Sum**: $f(\mathbf{x}) = \sum_{i} \sum_{j} x_i A_{ij} x_j$
3.  **Partial Derivative** w.r.t $x_k$:
    Using product rule on terms where $i=k$ or $j=k$:
    $$ \frac{\partial}{\partial x_k} \left( \sum_{i,j} A_{ij} x_i x_j \right) = \sum_{j} A_{kj} x_j + \sum_{i} A_{ik} x_i $$
    $$ = (\mathbf{A}\mathbf{x})_k + (\mathbf{A}^T \mathbf{x})_k $$
4.  **Re-assemble**: The gradient vector is $\mathbf{A}\mathbf{x} + \mathbf{A}^T \mathbf{x} = (\mathbf{A} + \mathbf{A}^T)\mathbf{x}$.

## Rule 3: Least Squares / Norms

$$ \frac{\partial}{\partial \mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = 2\mathbf{A}^T (\mathbf{A}\mathbf{x} - \mathbf{b}) $$

This follows from the chain rule or by expanding $\|\mathbf{u}\|^2 = \mathbf{u}^T \mathbf{u}$ with $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{b}$.

## Rule 4: Matrix-Matrix Products (Trace Trick)

For matrices $\mathbf{X}, \mathbf{A}$:

$$ \frac{\partial}{\partial \mathbf{X}} \text{tr}(\mathbf{A}^T \mathbf{X}) = \mathbf{A} $$

This is useful because the Frobenius norm $\|\mathbf{X}\|_F^2 = \text{tr}(\mathbf{X}^T \mathbf{X})$.

# Numerical Verification

Let's verify these rules using Python. We will implement a finite-difference check.

```{python}
import numpy as np

def numerical_gradient(f, x, epsilon=1e-5):
    """
    Compute numerical gradient of f at x using central difference.
    """
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        orig_val = x[idx]
        
        x[idx] = orig_val + epsilon
        f_plus = f(x)
        
        x[idx] = orig_val - epsilon
        f_minus = f(x)
        
        grad[idx] = (f_plus - f_minus) / (2 * epsilon)
        x[idx] = orig_val
        it.iternext()
    return grad

# Setup
np.random.seed(42)
d = 5
A = np.random.randn(d, d)
x = np.random.randn(d)

# Test Rule 2: Quadratic Form
def f_quad(x):
    return x.T @ A @ x

analytic_grad = (A + A.T) @ x
numeric_grad = numerical_gradient(f_quad, x)

print("Quadratic Form Gradient Check:")
print(f"Analytic: {analytic_grad[:3]}...")
print(f"Numeric:  {numeric_grad[:3]}...")
diff = np.linalg.norm(analytic_grad - numeric_grad)
print(f"Difference: {diff:.2e}")
assert diff < 1e-6
```

::: {.callout-note}
## Common Mistake: Transposes
A common error is forgetting the transpose in $\mathbf{A}^T$. In the quadratic form, if $\mathbf{A}$ is not symmetric, the gradient is NOT $2\mathbf{A}\mathbf{x}$. It is $(\mathbf{A} + \mathbf{A}^T)\mathbf{x}$.
:::

# Key Takeaways

-   Matrix calculus rules allow us to differentiate high-dimensional objects directly.
-   **Shape Check**: The derivative of a scalar with respect to a vector $\mathbf{x} \in \mathbb{R}^d$ must be a vector in $\mathbb{R}^d$.
-   Always verify your analytic gradients with a numerical check!

# Self-check questions

1.  What is the derivative of $\mathbf{x}^T \mathbf{x}$ with respect to $\mathbf{x}$?
2.  If $\mathbf{A}$ is not symmetric, what is the gradient of $\mathbf{x}^T \mathbf{A} \mathbf{x}$?
3.  Derive the gradient of $f(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ using the rules above.
'''

pages['optimization/02_gradients_jacobians_hessians.qmd'] = r'''---
title: "02: Gradients, Jacobians, and Hessians"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

In optimization, we navigate a high-dimensional landscape defined by the loss function. The **gradient** tells us which way is "up", and the **Hessian** tells us about the curvature (how "bowl-shaped" or "saddle-shaped" the landscape is).

# Definitions & Shapes

Let's be precise about dimensions. Assume $\mathbf{x} \in \mathbb{R}^n$.

## Gradient (Scalar $\to$ Vector)
For a function $f: \mathbb{R}^n \to \mathbb{R}$, the gradient $\nabla f(\mathbf{x})$ is a column vector of partial derivatives:
$$ \nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix} \in \mathbb{R}^n $$

## Jacobian (Vector $\to$ Vector)
For a vector-valued function $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$, the Jacobian $\mathbf{J}$ is an $m \times n$ matrix:
$$ \mathbf{J}_{ij} = \frac{\partial f_i}{\partial x_j} $$

## Hessian (Scalar $\to$ Matrix)
For $f: \mathbb{R}^n \to \mathbb{R}$, the Hessian $\mathbf{H}$ is an $n \times n$ symmetric matrix of second-order partial derivatives:
$$ \mathbf{H}_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} $$

# Visualizing the Landscape

We can visualize these concepts using quadratic forms $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T \mathbf{A} \mathbf{x}$. The eigenvalues of $\mathbf{A}$ determine the shape.

::: {.panel-tabset}

## Bowl (Min)
Eigenvalues are all positive (Positive Definite).
```{python}
import numpy as np
import matplotlib.pyplot as plt

def plot_quadratic(A, title):
    x = np.linspace(-3, 3, 50)
    y = np.linspace(-3, 3, 50)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            vec = np.array([X[i,j], Y[i,j]])
            Z[i,j] = 0.5 * vec.T @ A @ vec
            
    plt.figure(figsize=(5, 4))
    plt.contour(X, Y, Z, levels=15)
    plt.title(title)
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.colorbar()
    plt.show()

A_min = np.array([[2, 0], [0, 2]])
plot_quadratic(A_min, "Minimum (Positive Definite)")
```

## Saddle
Eigenvalues are mixed positive and negative (Indefinite).
```{python}
A_saddle = np.array([[2, 0], [0, -2]])
plot_quadratic(A_saddle, "Saddle Point (Indefinite)")
```

## Ridge (Degenerate)
One eigenvalue is zero (Positive Semi-Definite).
```{python}
A_ridge = np.array([[2, 0], [0, 0]])
plot_quadratic(A_ridge, "Ridge (Positive Semi-Definite)")
```

:::

# Connection to Optimization

1.  **Stationary Points**: Points where $\nabla f(\mathbf{x}) = \mathbf{0}$.
2.  **Classification**:
    -   $\mathbf{H} \succ 0$ (Positive Definite) $\implies$ Local Minimum.
    -   $\mathbf{H} \prec 0$ (Negative Definite) $\implies$ Local Maximum.
    -   $\mathbf{H}$ has mixed eigenvalues $\implies$ Saddle Point.

# Key Takeaways

-   The gradient points in the direction of steepest ascent.
-   The Hessian describes the curvature.
-   For logistic regression, the Hessian is always Positive Semi-Definite (convex), meaning any local minimum is a global minimum.

# Self-check questions

1.  If $\nabla f(\mathbf{x}) = 0$ and $\mathbf{H}$ is the identity matrix, what kind of point is $\mathbf{x}$?
2.  What is the shape of the Jacobian for a function mapping $\mathbb{R}^3 \to \mathbb{R}^2$?
'''

pages['optimization/03_comp_graphs_chain_rule.qmd'] = r'''---
title: "03: Computational Graphs & Chain Rule"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

Complex models like neural networks (and even logistic regression) are compositions of simpler functions. Computational graphs allow us to apply the chain rule systematically, a process known as **backpropagation**.

# The Chain Rule

For composed functions $L(p(z(\mathbf{w})))$, the derivative is:
$$ \frac{\partial L}{\partial \mathbf{w}} = \frac{\partial L}{\partial p} \frac{\partial p}{\partial z} \frac{\partial z}{\partial \mathbf{w}} $$

In multivariate calculus, this involves multiplying Jacobians.

# Computational Graphs

We represent operations as nodes in a graph. Data flows forward, gradients flow backward.

## Binary Logistic Regression Graph

For a single observation $(\mathbf{x}, y)$:

1.  **Linear**: $z = \mathbf{x}^T \mathbf{w} + b$
2.  **Activation**: $p = \sigma(z) = \frac{1}{1+e^{-z}}$
3.  **Loss**: $L = -(y \log p + (1-y) \log(1-p))$

![Computational Graph for Logistic Regression](assets/logistic_graph.png)

# Shape Tracking

It is critical to track the shapes of values and gradients at each step.

| Variable | Shape | Description | Gradient Shape |
| :--- | :--- | :--- | :--- |
| $\mathbf{X}$ | $(n, d)$ | Input Batch | - |
| $\mathbf{w}$ | $(d, 1)$ | Weights | $(d, 1)$ |
| $\mathbf{z}$ | $(n, 1)$ | Logits | $(n, 1)$ |
| $\mathbf{p}$ | $(n, 1)$ | Probabilities | $(n, 1)$ |
| $L$ | $(1,)$ | Scalar Loss | $(1,)$ |

# Backward Pass Idea

We compute derivatives by traversing the graph backwards.

1.  Start at $L$. $\frac{\partial L}{\partial L} = 1$.
2.  Compute $\frac{\partial L}{\partial \mathbf{p}}$.
3.  Compute $\frac{\partial L}{\partial \mathbf{z}} = \frac{\partial L}{\partial \mathbf{p}} \cdot \frac{\partial \mathbf{p}}{\partial \mathbf{z}}$.
4.  Compute $\frac{\partial L}{\partial \mathbf{w}} = \frac{\partial L}{\partial \mathbf{z}} \cdot \frac{\partial \mathbf{z}}{\partial \mathbf{w}}$.

This modular approach allows us to swap out components (e.g., change the loss function) without re-deriving the entire gradient from scratch.

# Key Takeaways

-   Computational graphs break down complex derivatives into simple local steps.
-   **Forward pass** computes values; **backward pass** computes gradients.
-   Always check that the gradient w.r.t a parameter has the same shape as the parameter.

# Self-check questions

1.  Draw the computational graph for $f(x) = \exp(ax + b)$.
2.  What is the local derivative of the sigmoid node $\sigma(z)$? (Hint: it's $\sigma(z)(1-\sigma(z))$).
'''

pages['optimization/04_binary_logistic_derivatives.qmd'] = r'''---
title: "04: Binary Logistic Derivatives"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

We need the gradient to train the model and the Hessian to train it *fast* (using Newton's method). We will derive these using the computational graph approach.

# Derivation via Computational Graph

Recall our graph: $z = \mathbf{x}^T \mathbf{w} \to p = \sigma(z) \to L(p, y)$.

## Step 1: Loss Derivative
The derivative of Binary Cross Entropy w.r.t $p$:
$$ \frac{\partial L}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{p-y}{p(1-p)} $$

## Step 2: Sigmoid Derivative
The derivative of sigmoid w.r.t $z$:
$$ \frac{\partial p}{\partial z} = p(1-p) $$

## Step 3: Chain Rule for Logits ($z$)
$$ \frac{\partial L}{\partial z} = \frac{\partial L}{\partial p} \frac{\partial p}{\partial z} = \frac{p-y}{p(1-p)} \cdot p(1-p) = p - y $$
This simplification is beautiful and convenient! The "residual" $p-y$ drives the learning.

## Step 4: Weights Gradient
$$ z = \mathbf{x}^T \mathbf{w} \implies \frac{\partial z}{\partial \mathbf{w}} = \mathbf{x} $$
$$ \frac{\partial L}{\partial \mathbf{w}} = \frac{\partial L}{\partial z} \mathbf{x} = (p-y)\mathbf{x} $$

For a batch of $n$ examples, we sum the gradients:
$$ \nabla_{\mathbf{w}} L = \sum_{i=1}^n (p_i - y_i)\mathbf{x}_i = \mathbf{X}^T (\mathbf{p} - \mathbf{y}) $$
Shape Check: $\mathbf{X}^T [d \times n] \cdot (\mathbf{p}-\mathbf{y}) [n \times 1] = [d \times 1]$. Correct.

# Hessian Derivation

The Hessian is the derivative of the gradient vector $\nabla_{\mathbf{w}} L$ with respect to $\mathbf{w}$.

$$ \nabla_{\mathbf{w}} L = \mathbf{X}^T (\mathbf{p} - \mathbf{y}) $$

Note that $\mathbf{X}$ and $\mathbf{y}$ are constant. $\mathbf{p}$ depends on $\mathbf{w}$.
$$ \mathbf{H} = \frac{\partial}{\partial \mathbf{w}} (\mathbf{X}^T \mathbf{p}) = \mathbf{X}^T \frac{\partial \mathbf{p}}{\partial \mathbf{w}} $$

We know $\frac{\partial p_i}{\partial z_i} = p_i(1-p_i)$.
Let $\mathbf{S}$ be a diagonal matrix where $S_{ii} = p_i(1-p_i)$.
Then $\frac{\partial \mathbf{p}}{\partial \mathbf{z}} = \mathbf{S}$.
And $\frac{\partial \mathbf{z}}{\partial \mathbf{w}} = \mathbf{X}$.

So:
$$ \mathbf{H} = \mathbf{X}^T \mathbf{S} \mathbf{X} $$

Shape Check: $[d \times n] \cdot [n \times n] \cdot [n \times d] = [d \times d]$. Correct.

# Implementation & Verification

Let's implement this and verify with finite differences.

```{python}
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Add code directory to path
sys.path.append(os.path.abspath("code"))
from logistic import binary_loss, binary_gradient, binary_hessian

# Generate synthetic data
np.random.seed(42)
n, d = 100, 3
X = np.random.randn(n, d)
true_w = np.random.randn(d)
y = (np.random.rand(n) < (1 / (1 + np.exp(-X @ true_w)))).astype(int)
w_init = np.random.randn(d)

# Analytic Gradient & Hessian
grad_analytic = binary_gradient(w_init, X, y)
hess_analytic = binary_hessian(w_init, X, y)

# Numeric Check
def get_grad_numeric(w):
    eps = 1e-5
    grad = np.zeros_like(w)
    for i in range(len(w)):
        w_plus = w.copy(); w_plus[i] += eps
        w_minus = w.copy(); w_minus[i] -= eps
        grad[i] = (binary_loss(w_plus, X, y) - binary_loss(w_minus, X, y)) / (2*eps)
    return grad

grad_numeric = get_grad_numeric(w_init)

print("Gradient Check:")
print(f"Diff: {np.linalg.norm(grad_analytic - grad_numeric):.2e}")

# Visualizing the Loss Surface (d=2 slice)
# We'll load the precomputed asset
from IPython.display import Image
Image(filename='assets/binary_gd_path.png')
```

# Key Takeaways

-   The gradient is $\mathbf{X}^T (\mathbf{p} - \mathbf{y})$.
-   The Hessian is $\mathbf{X}^T \mathbf{S} \mathbf{X}$, where $\mathbf{S}$ is diagonal with entries $p_i(1-p_i)$.
-   Since $p(1-p) > 0$, $\mathbf{S}$ is positive definite, so $\mathbf{H}$ is positive semi-definite. The problem is convex!

# Self-check questions

1.  Why is the Hessian of logistic regression always positive semi-definite?
2.  What happens to the Hessian weights $p(1-p)$ when predictions are very confident (close to 0 or 1)? (Hint: Vanishing gradients).
'''

pages['optimization/05_multinomial_logistic_derivatives.qmd'] = r'''---
title: "05: Multinomial Logistic Derivatives"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

Multinomial logistic regression (Softmax regression) generalizes binary logistic regression to $K$ classes. The parameter shapes become matrices, making "tensor" calculus important. This is the foundation of the linear layer in neural networks.

# Model Setup

-   **Input**: $\mathbf{x} \in \mathbb{R}^d$
-   **Parameters**: $\mathbf{W} \in \mathbb{R}^{d \times K}$ (one column per class)
-   **Logits**: $\mathbf{z} = \mathbf{W}^T \mathbf{x} \in \mathbb{R}^K$
-   **Probabilities**: $\mathbf{p} = \text{softmax}(\mathbf{z}) \in \mathbb{R}^K$, where $p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$
-   **Loss**: Cross Entropy $L = -\sum_{k=1}^K y_k \log p_k$ (where $\mathbf{y}$ is one-hot encoded).

# Gradient Derivation

## Step 1: Loss w.r.t Logits
Similar to the binary case, the derivative of Softmax + Cross Entropy simplifies beautifully:
$$ \frac{\partial L}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y} $$
Shape: $(K \times 1)$.

## Step 2: Loss w.r.t Weights
We have $\mathbf{z} = \mathbf{W}^T \mathbf{x}$.
Using the outer product rule:
$$ \frac{\partial L}{\partial \mathbf{W}} = \mathbf{x} (\mathbf{p} - \mathbf{y})^T $$

### Shape Check
-   $\mathbf{x}$: $(d \times 1)$
-   $(\mathbf{p} - \mathbf{y})^T$: $(1 \times K)$
-   Result: $(d \times K)$. Matches $\mathbf{W}$.

## Batch Gradient
For a batch of $n$ examples:
$$ \nabla_{\mathbf{W}} L = \mathbf{X}^T (\mathbf{P} - \mathbf{Y}) $$
where $\mathbf{P}, \mathbf{Y} \in \mathbb{R}^{n \times K}$.

# Tensor Gradient View

In neural networks, we often think of this as:
$$ \text{Grad} = \sum_{i=1}^n \mathbf{x}_i \otimes (\mathbf{p}_i - \mathbf{y}_i) $$
This outer product structure is key to efficient implementation.

# Hessian Structure

The Hessian is much more complex here. Since $\mathbf{W}$ has $d \times K$ parameters, the Hessian is $(dK) \times (dK)$.

It has a block structure. The $(j, k)$-th block (corresponding to class $j$ and class $k$) is:
$$ \mathbf{H}_{jk} = \mathbf{X}^T \mathbf{S}_{jk} \mathbf{X} $$
where $\mathbf{S}_{jk}$ is a diagonal matrix with entries $p_{ij}(\delta_{jk} - p_{ik})$.

::: {.callout-warning}
## Scaling Issue
For $d=100, K=10$, the Hessian is $1000 \times 1000$ (1 million entries). Inverting this is $O((dK)^3)$. This is why we rarely use full Newton's method for large multinomial models or neural networks.
:::

# Implementation

```{python}
import sys
import os
import numpy as np

# Add code directory to path
sys.path.append(os.path.abspath("code"))
from multinomial import multinomial_loss, multinomial_gradient, one_hot_encode

# Setup
np.random.seed(42)
n, d, K = 50, 5, 3
X = np.random.randn(n, d)
W = np.random.randn(d, K)
y = np.random.randint(0, K, n)

# Analytic Gradient
grad = multinomial_gradient(W, X, y)

print(f"Gradient Shape: {grad.shape}")
print("Gradient norm:", np.linalg.norm(grad))
```

# Key Takeaways

-   The multinomial gradient $\mathbf{X}^T (\mathbf{P} - \mathbf{Y})$ has the same form as the binary case, but with matrices.
-   The Hessian scales with $(dK)^2$, making it computationally expensive.

# Self-check questions

1.  What is the dimension of $\mathbf{W}$ if we have 10 features and 3 classes?
2.  Show that $\sum_k p_k = 1$ implies $\sum_k \frac{\partial L}{\partial z_k} = 0$.
'''

pages['optimization/06_gradient_descent.qmd'] = r'''---
title: "06: Gradient Descent"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

Unlike Ordinary Least Squares (OLS), logistic regression has **no closed-form solution**. We cannot just solve $\mathbf{X}^T \mathbf{X} \mathbf{w} = \mathbf{X}^T \mathbf{y}$. We must use iterative optimization algorithms.

# The Algorithm

Gradient Descent (GD) is the simplest first-order optimization algorithm.

1.  Initialize $\theta_0$ (e.g., zeros or random).
2.  Repeat until convergence:
    $$ \theta_{t+1} = \theta_t - \eta \nabla L(\theta_t) $$

Here, $\eta > 0$ is the **step size** (or learning rate).

# Steepest Descent Property

Why move opposite the gradient?

Consider the first-order Taylor expansion of $L(\theta + \mathbf{u})$ for a small step $\mathbf{u}$:
$$ L(\theta + \mathbf{u}) \approx L(\theta) + \nabla L(\theta)^T \mathbf{u} $$

To minimize $L(\theta + \mathbf{u})$ subject to $\|\mathbf{u}\| = \epsilon$, we need to minimize the dot product $\nabla L(\theta)^T \mathbf{u}$.
This is minimized when $\mathbf{u}$ points in the direction of $-\nabla L(\theta)$.

# Visualizing GD

Let's see GD in action on a binary logistic regression problem.

```{python}
from IPython.display import Image
Image(filename='assets/binary_gd_path.png')
```

Notice how the path moves perpendicular to the contour lines.

# Convergence

GD converges to the global minimum for convex functions (like logistic regression), provided $\eta$ is small enough.

## Stopping Criteria
Common ways to stop:
1.  **Gradient Norm**: $\|\nabla L(\theta)\| < \epsilon$ (Stationary point reached).
2.  **Relative Loss Change**: $|L_{t} - L_{t-1}| / L_{t-1} < \text{tol}$.
3.  **Max Iterations**: Safety limit.

# Comparison with Sklearn

Let's verify our implementation against `sklearn`.

```{python}
import sys
import os
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.append(os.path.abspath("code"))
from logistic import gd_fit, binary_loss

# Data
np.random.seed(42)
n, d = 100, 2
X = np.random.randn(n, d)
true_w = np.array([1.5, -0.5])
y = (np.random.rand(n) < (1 / (1 + np.exp(-X @ true_w)))).astype(int)

# Our GD
w_custom, _ = gd_fit(X, y, lr=1.0, max_iter=1000, tol=1e-6)

# Sklearn (set C large to remove regularization)
clf = LogisticRegression(fit_intercept=False, C=1e5, solver='lbfgs')
clf.fit(X, y)
w_sklearn = clf.coef_.flatten()

print(f"Custom GD: {w_custom}")
print(f"Sklearn:   {w_sklearn}")
print(f"Diff:      {np.linalg.norm(w_custom - w_sklearn):.2e}")
```

# Key Takeaways

-   GD iteratively steps opposite to the gradient.
-   It is simple to implement but sensitive to step size.
-   For convex problems, it is guaranteed to find the global optimum.

# Self-check questions

1.  What happens if $\eta$ is too large? (Overshooting/Divergence).
2.  What happens if $\eta$ is too small? (Slow convergence).
'''

pages['optimization/07_stepsize_and_pathologies.qmd'] = r'''---
title: "07: Step Size & Pathologies"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

Choosing the right step size ($\eta$) is critical. Bad choices lead to divergence or extremely slow convergence, especially in **ill-conditioned** landscapes.

# Ill-Conditioning

When features are highly correlated, the loss landscape forms a narrow valley (canyon).
-   The curvature is high in one direction (steep walls).
-   The curvature is low in another direction (flat floor).

GD tends to "zig-zag" across the valley, making very slow progress towards the minimum along the floor.

# Visualizing Pathologies

Here is GD struggling on an ill-conditioned problem (correlated features).

```{python}
from IPython.display import Image
Image(filename='assets/ill_conditioned_gd.png')
```

Notice the oscillation. To prevent divergence on the steep walls, we must use a small $\eta$. But a small $\eta$ means tiny steps along the flat valley floor.

# Interactive: Choose $\eta$

Let's see how different step sizes affect convergence.

::: {.panel-tabset}

## Small $\eta$ (0.01)
Slow, steady progress.
```{python}
#| echo: false
import matplotlib.pyplot as plt
import numpy as np
# Placeholder for interactive plot - using static for now as per constraints
print("Imagine a slow, monotonic path.")
```

## Optimal $\eta$ (0.5)
Fast convergence.
```{python}
#| echo: false
print("Imagine a direct path to the center.")
```

## Large $\eta$ (2.0)
Oscillation or divergence.
```{python}
#| echo: false
print("Imagine a chaotic, zig-zag path.")
```

:::

# Feature Scaling

A simple fix for ill-conditioning is **feature scaling** (standardization).
$$ x_j' = \frac{x_j - \mu_j}{\sigma_j} $$
This makes the contours more spherical, allowing GD to take direct steps.

# Key Takeaways

-   **Condition Number**: Ratio of largest to smallest eigenvalue of the Hessian. Large condition number = narrow valley.
-   Feature scaling helps improve conditioning significantly.
-   Second-order methods (Newton) solve this by rescaling the space using the Hessian.

# Self-check questions

1.  Why does feature scaling help Gradient Descent?
2.  What does a "narrow valley" in the loss landscape imply about the Hessian eigenvalues? (Large spread).
'''

pages['optimization/08_newtons_method.qmd'] = r'''---
title: "08: Newton's Method"
format:
  html:
    code-fold: true
jupyter: python3
---

# Why this matters

Gradient Descent is a "first-order" method—it only sees the slope. **Newton's Method** is a "second-order" method—it sees the curvature (Hessian). This allows it to take smarter steps, often converging in very few iterations.

# The Algorithm

$$ \theta_{t+1} = \theta_t - \mathbf{H}^{-1} \nabla L(\theta_t) $$

In practice, we **never invert** the matrix. We solve the linear system:
$$ \mathbf{H} \Delta \theta = \nabla L(\theta_t) $$
$$ \theta_{t+1} = \theta_t - \Delta \theta $$

# Visualizing Newton's Method

Newton's method approximates the function as a quadratic bowl and jumps to the bottom of that bowl in one step.

```{python}
from IPython.display import Image
Image(filename='assets/binary_newton_path.png')
```

Notice how few steps it takes compared to GD!

# Computational Scaling

While Newton's method takes fewer *iterations*, each iteration is much more expensive.

| Method | Cost per Iteration | Iterations to Converge |
| :--- | :--- | :--- |
| Gradient Descent | $O(nd)$ | Many |
| Newton's Method | $O(nd^2 + d^3)$ | Few (Quadratic convergence) |

-   **Compute Hessian**: $O(nd^2)$
-   **Solve System**: $O(d^3)$

For large $d$ (e.g., $d > 1000$), Newton's method is impractical.

# Quasi-Newton Methods (L-BFGS)

In practice, we use **Quasi-Newton** methods like L-BFGS. These approximate the Hessian (or its inverse) using history of gradients, achieving super-linear convergence with $O(nd)$ cost. `sklearn` uses L-BFGS by default.

# Key Takeaways

-   Newton's method rescales the gradient by the inverse Hessian, correcting for ill-conditioning.
-   It is affine invariant (scaling features doesn't change the path).
-   It is computationally expensive for large dimensions.

# Self-check questions

1.  Why don't we use Newton's method for deep neural networks? (Hessian is too big, non-convex landscape).
2.  How does the cost of solving the linear system scale with $d$? ($O(d^3)$).
'''

for path, content in pages.items():
    full_path = os.path.join('/home/kmcalist/QTM447/Spring2026/InteractiveNotes/Optimization', path)
    with open(full_path, 'w') as f:
        f.write(content)
    print(f"Updated {path}")
