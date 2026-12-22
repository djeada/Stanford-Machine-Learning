import numpy as np
from scipy.stats import multivariate_normal

# CPU load and memory use of six healthy machines (made-up numbers).
healthy = np.array(
    [[0.5, 1.2], [0.6, 1.4], [0.8, 1.3], [0.7, 1.5], [0.9, 1.7], [0.6, 1.3]]
)
mu = healthy.mean(axis=0)
centered = healthy - mu
Sigma = centered.T @ centered / len(healthy)  # divide by m, as in the course
diagonal = np.diag(np.diag(Sigma))  # the simpler model: ignore the covariance
print("mu =", mu.round(4), "\nSigma =\n", Sigma.round(5))


def distance2(x, cov):  # squared distance in units of the spread
    return (x - mu) @ np.linalg.solve(cov, x - mu)


def log_density(x, cov):  # logarithms, because a product of densities underflows
    log_det = np.linalg.slogdet(cov)[1]
    return -(len(mu) * np.log(2 * np.pi) + log_det + distance2(x, cov)) / 2


machines = {
    "typical": np.array([0.7, 1.4]),
    "busy CPU, little memory": np.array([0.85, 1.2]),
    "far out in both": np.array([1.5, 0.4]),
}
print(f"{'machine':24s} {'D2 diagonal':>12s} {'D2 full':>9s} {'log p':>9s}")
for name, x in machines.items():
    simple, full = distance2(x, diagonal), distance2(x, Sigma)
    print(f"{name:24s} {simple:12.2f} {full:9.2f} {log_density(x, Sigma):9.2f}")
    expected = multivariate_normal.logpdf(x, mu, Sigma)
    np.testing.assert_allclose(log_density(x, Sigma), expected)

# Flag what lies further out than 99% of a two-dimensional Gaussian would.
limit = -2 * np.log(0.01)
odd = machines["busy CPU, little memory"]
print("limit for D2:", round(limit, 2))
assert distance2(odd, diagonal) < limit < distance2(odd, Sigma)
assert all(distance2(x, Sigma) < limit for x in healthy)
