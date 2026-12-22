import numpy as np
from sklearn.cluster import KMeans


def k_means(X, centroids):
    """Repeat the two steps until nothing moves; return the cost after each step."""
    costs = []
    while True:
        squares = ((X[:, None] - centroids) ** 2).sum(axis=2)  # point i, centroid k
        c = squares.argmin(axis=1)  # step 1: every point joins its nearest centroid
        costs.append(squares.min(axis=1).mean())
        moved = centroids.copy()
        for k in np.unique(c):  # step 2: every centroid moves to the mean of its points
            moved[k] = X[c == k].mean(axis=0)  # (a centroid without points stays put)
        costs.append(((X - moved[c]) ** 2).sum(axis=1).mean())
        if np.array_equal(moved, centroids):
            return c, centroids, costs
        centroids = moved


# Four numbers on a line, and both centroids start among the small ones.
line = np.array([[0.0], [2.0], [8.0], [10.0]])
c, centroids, costs = k_means(line, line[:2])
print("groups", c, "centroids", centroids.ravel())
print("cost after each step:", np.round(costs, 3))
np.testing.assert_allclose(centroids.ravel(), [1, 9])
assert all(np.diff(costs) <= 0)  # neither step can make the cost larger

# The corners of a wide rectangle: a bad start is never repaired.
corners = np.array([[0.0, 0.0], [0.0, 1.0], [4.0, 0.0], [4.0, 1.0]])
good = k_means(corners, corners[[0, 2]])  # a left corner and a right corner
bad = k_means(corners, corners[[0, 1]])  # both corners on the left
print("good start", good[0], good[2][-1], "  bad start", bad[0], bad[2][-1])
assert (good[2][-1], bad[2][-1]) == (0.25, 4.0)

# scikit-learn tries several starts and reports the sum of squares, not the mean.
library = KMeans(n_clusters=2, n_init=10, random_state=0).fit(corners)
print("scikit-learn:", library.inertia_, "/ 4 =", library.inertia_ / 4)
np.testing.assert_allclose(library.inertia_ / 4, good[2][-1])
