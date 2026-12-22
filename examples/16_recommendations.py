import numpy as np

movies = "Love at last", "Romance forever", "Cute puppies of love"
movies += "Nonstop car chases", "Swords vs. karate"
no = np.nan  # not rated, which is something else than a rating of 0
Y = np.array(  # columns: Alice, Bob, Carol, Dave, and Eve, who has just signed up
    [[5, 5, 0, 0, no], [5, no, no, 0, no], [no, 4, 0, no, no], [0, 0, 5, 4, no], [0, 0, 5, 0, no]]
)  # fmt: skip
rated = ~np.isnan(Y)
mu = np.nanmean(Y, axis=1, keepdims=True)  # mean of the ratings that exist
k, lam = 2, 0.1


def errors(X, Theta):
    return np.where(rated, X @ Theta.T + mu - Y, 0)  # only observed ratings count


def J(X, Theta):
    return (np.sum(errors(X, Theta) ** 2) + lam * (np.sum(X**2) + np.sum(Theta**2))) / 2


def ridge(A, b):  # the best parameters when the other side is held fixed
    return np.linalg.solve(A.T @ A + lam * np.eye(k), A.T @ b)


X = np.random.default_rng(0).normal(size=(5, k))  # random features to start
Theta = np.zeros((5, k))
costs = []
for _ in range(300):
    for j in range(5):  # every user: learn the taste from the movies
        Theta[j] = ridge(X[rated[:, j]], (Y - mu)[rated[:, j], j])
    for i in range(5):  # every movie: learn the features from the users
        X[i] = ridge(Theta[rated[i]], (Y - mu)[i, rated[i]])
    costs.append(J(X, Theta))

print(f"cost: {costs[0]:.2f}, {costs[1]:.2f}, {costs[2]:.2f} ... {costs[-1]:.3f}")
print(f"{'':22}{'Alice':>6}{'Bob':>6}{'Carol':>6}{'Dave':>6}{'Eve':>6}")
for movie, row in zip(movies, X @ Theta.T + mu + 0.0):
    print(f"{movie:22}" + "".join(f"{value:6.1f}" for value in row))

assert np.all(np.diff(costs) < 1e-12)  # neither half-step can raise the cost
slope = errors(X, Theta) @ Theta + lam * X  # the gradient for X, zero at the end
assert np.abs(slope).max() < 1e-3
np.testing.assert_allclose((X @ Theta.T + mu)[:, 4], mu[:, 0])  # Eve gets the means
