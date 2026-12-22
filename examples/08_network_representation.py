import numpy as np
from scipy.special import expit


def layer(a, Theta):
    """Put a 1 in front of every row of a, multiply by the weights, apply the sigmoid."""
    a = np.column_stack([np.ones(len(a)), a])
    return expit(a @ Theta.T)


X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Theta1 = np.array(
    [
        [-30.0, 20.0, 20.0],  # unit 1: x1 AND x2
        [10.0, -20.0, -20.0],
    ]
)  # unit 2: neither x1 nor x2
Theta2 = np.array([[-10.0, 20.0, 20.0]])  # output: unit 1 OR unit 2

hidden = layer(X, Theta1)
h = layer(hidden, Theta2)[:, 0]

print("x1 x2 |    AND      NOR   |   h(x)")
for x, a, out in zip(X, hidden, h):
    print(f" {x[0]:.0f}  {x[1]:.0f} | {a[0]:.6f} {a[1]:.6f} | {out:.6f}")
np.testing.assert_array_equal(h > 0.5, X[:, 0] == X[:, 1])

# Swapping the hidden units, together with their output weights, changes nothing.
swapped = layer(layer(X, Theta1[::-1]), Theta2[:, [0, 2, 1]])[:, 0]
np.testing.assert_allclose(swapped, h)

# Without the sigmoid in the middle, two layers are only one straight-line score.
score = np.column_stack([np.ones(4), X @ Theta1[:, 1:].T + Theta1[:, 0]]) @ Theta2[0]
np.testing.assert_allclose(score[0] + score[3], score[1] + score[2])
