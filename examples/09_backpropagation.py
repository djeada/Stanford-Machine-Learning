import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def cost_and_gradient(theta, X, y, lam, hidden):
    """J and all its derivatives for one hidden layer and one sigmoid output."""
    m, n = X.shape
    Theta1 = theta[: hidden * (n + 1)].reshape(hidden, n + 1)
    Theta2 = theta[hidden * (n + 1) :]
    # Forward: activations, layer by layer.
    a1 = np.column_stack([np.ones(m), X])
    a2 = np.column_stack([np.ones(m), expit(a1 @ Theta1.T)])
    z3 = a2 @ Theta2
    # Backward: errors, layer by layer.
    delta3 = expit(z3) - y
    delta2 = np.outer(delta3, Theta2[1:]) * a2[:, 1:] * (1 - a2[:, 1:])
    # The penalty skips the bias weights in column 0.
    W1 = Theta1 * (np.arange(n + 1) > 0)
    W2 = Theta2 * (np.arange(hidden + 1) > 0)
    J = np.mean(np.logaddexp(0, z3) - y * z3)
    J += lam / (2 * m) * (np.sum(W1**2) + np.sum(W2**2))
    gradient1 = (delta2.T @ a1 + lam * W1) / m
    gradient2 = (delta3 @ a2 + lam * W2) / m
    return J, np.concatenate([gradient1.ravel(), gradient2])


# The network worked out by hand in the note: x = (1, 2), target 1.
weights = np.array([0, 1, -1, 1, -1, 0.5, 0, 2, -1])
J, gradient = cost_and_gradient(weights, np.array([[1.0, 2.0]]), np.array([1.0]), 0, 2)
print(f"by hand: J = {J:.4f}, gradient =\n{gradient.round(4)}")

# XOR with three hidden units: check the gradient first, then learn the weights.
X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0.0, 1.0, 1.0, 0.0])
problem = (X, y, 0.004, 3)
start = np.random.default_rng(2).normal(size=13)


def slope(shift):
    up, down = (cost_and_gradient(start + s, *problem)[0] for s in (shift, -shift))
    return (up - down) / (2 * shift.max())


numerical = np.array([slope(1e-5 * unit) for unit in np.eye(13)])
exact = cost_and_gradient(start, *problem)[1]
print(f"largest gradient error: {np.abs(exact - numerical).max():.0e}")
np.testing.assert_allclose(exact, numerical, atol=1e-8)

fit = minimize(cost_and_gradient, start, args=problem, jac=True, method="BFGS")
Theta1, Theta2 = fit.x[:9].reshape(3, 3), fit.x[9:]
hidden = expit(np.column_stack([np.ones(4), X]) @ Theta1.T)
h = expit(Theta2[0] + hidden @ Theta2[1:])
print(f"cost {cost_and_gradient(start, *problem)[0]:.3f} -> {fit.fun:.3f}")
print("learned XOR:", h.round(3))
np.testing.assert_array_equal(h > 0.5, y)
