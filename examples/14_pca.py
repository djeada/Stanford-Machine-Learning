import numpy as np
from sklearn.decomposition import PCA

# The four points of the note: two measurements that rise and fall together.
X = np.array([[5.0, 5.0], [4.0, 6.0], [1.0, 3.0], [2.0, 2.0]])

mu = X.mean(axis=0)  # 1. move the center of the data to the origin
centered = X - mu
Sigma = centered.T @ centered / len(X)  # 2. covariance matrix
U, S, _ = np.linalg.svd(Sigma)  # 3. directions, and the variance along each
U_reduce = U[:, :1]  # 4. keep the first k = 1 directions
z = centered @ U_reduce  # 5. one number per point instead of two
X_approx = mu + z @ U_reduce.T  # and back again

print("covariance matrix:", Sigma.tolist())
print("first direction (up to its sign):", np.abs(U_reduce[:, 0]).round(4))
print("variance along the directions:", S, "-> retained", S[0] / S.sum())
print("rebuilt points:\n", X_approx)

error = np.mean(np.sum((X - X_approx) ** 2, axis=1))
print("mean squared error:", round(error, 6), "= the variance we threw away")
np.testing.assert_allclose(S, [4.5, 0.5])
np.testing.assert_allclose(error, S[1])

# scikit-learn centers the data too, but divides by m - 1 instead of m.
library = PCA(n_components=1).fit(X)
print("scikit-learn's variance:", library.explained_variance_, "= 4.5 * 4 / 3")
np.testing.assert_allclose(library.explained_variance_, S[:1] * 4 / 3)
np.testing.assert_allclose(library.explained_variance_ratio_, [0.9])
np.testing.assert_allclose(library.inverse_transform(library.transform(X)), X_approx)
