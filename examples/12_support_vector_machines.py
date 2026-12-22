import numpy as np
from sklearn.svm import SVC

# Part 1: the widest street between two negative examples and one positive one.
X = np.array([[1, 0], [0, 1], [2, 2]])
y = np.array([-1, -1, 1])
svm = SVC(kernel="linear", C=1e6, tol=1e-10).fit(X, y)
theta, theta0 = svm.coef_[0], svm.intercept_[0]
alpha = np.abs(svm.dual_coef_[0])
print("theta =", theta.round(4), " theta0 =", round(theta0, 4))
print("width of the street:", round(2 / np.linalg.norm(theta), 4))
print("alpha of the support vectors:", alpha.round(4))
np.testing.assert_allclose(theta, [2 / 3, 2 / 3], atol=1e-6)
np.testing.assert_allclose(theta0, -5 / 3, atol=1e-6)
np.testing.assert_allclose(y * svm.decision_function(X), 1, atol=1e-6)
np.testing.assert_allclose(np.sort(alpha), [2 / 9, 2 / 9, 4 / 9], atol=1e-6)

# Part 2: XOR, which no straight line can separate, with a Gaussian kernel.
corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
xor = np.array([-1, 1, 1, -1])
sigma = 0.5
gamma = 1 / (2 * sigma**2)  # scikit-learn's name for the width of the kernel
rbf = SVC(kernel="rbf", gamma=gamma, C=10, tol=1e-10).fit(corners, xor)


def score(x):  # a weighted vote of the support vectors
    distance2 = np.sum((rbf.support_vectors_ - x) ** 2, axis=1)
    return rbf.dual_coef_[0] @ np.exp(-gamma * distance2) + rbf.intercept_[0]


by_hand = 1 / (1 - np.exp(-2)) ** 2
print("XOR: every alpha is", round(by_hand, 4))
for corner in corners:
    print(corner, "score", round(score(corner), 4))
np.testing.assert_allclose(np.abs(rbf.dual_coef_[0]), by_hand, atol=1e-6)
np.testing.assert_allclose([score(c) for c in corners], xor, atol=1e-6)
new = np.array([0.2, 0.9])
np.testing.assert_allclose(score(new), rbf.decision_function([new])[0], atol=1e-8)
