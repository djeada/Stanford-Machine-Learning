import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Change of the water level behind a dam, and the water that flows out.
# These are the points of programming exercise 5, rounded to one decimal.
x = [-15.9, -29.2, 36.2, 37.5, -48.1, -8.9, 15.3, -34.7, 1.4, -44.4, 7.0, 22.8]
y = [2.1, 1.2, 34.4, 36.8, 2.8, 2.1, 14.7, 2.6, 3.7, 3.7, 7.6, 22.8]
x_cv = [-16.7, -14.6, 34.5, -47.0, 37.0, -40.7, -4.5, 26.5, -42.8, 25.4, -31.1]
x_cv += [27.3, -3.3, -1.8, -40.7, -50.0, -17.4, 3.6, 7.1, 46.3, 14.6]
y_cv = [4.2, 4.1, 31.9, 10.6, 31.8, 5.0, 4.5, 22.3, 0.0, 20.5, 3.9]
y_cv += [19.4, 4.9, 11.1, 7.5, 1.5, 2.7, 10.9, 8.3, 52.8, 13.4]
x_test = [-33.3, -37.9, -51.2, -6.1, 21.3, -40.3, -14.5, 32.6, 13.4, 44.2, -1.1]
x_test += [-12.8, 34.1, 39.2, 2.0, 29.6, -23.7, -9.0, -55.9, -35.7, 9.5]
y_test = [3.3, 5.4, 0.1, 6.2, 17.1, 0.8, 2.8, 28.6, 17.0, 55.4, 4.1]
y_test += [8.3, 31.3, 39.2, 8.1, 24.1, 2.5, 6.6, 6.0, 4.7, 10.8]


def J(model, x, y):  # the plain error: the penalty is for training only
    return np.mean((model.predict(np.c_[x]) - y) ** 2) / 2


def train(degree, lam):  # scaling is learned from the training points alone
    powers = PolynomialFeatures(degree, include_bias=False)
    return make_pipeline(powers, StandardScaler(), Ridge(alpha=lam)).fit(np.c_[x], y)


line = train(1, 0)
print(
    f"straight line    J_train {J(line, x, y):6.2f}   J_cv {J(line, x_cv, y_cv):6.2f}"
)
models = {lam: train(8, lam) for lam in (0.01, 0.1, 1, 3, 10, 100)}
for lam, model in models.items():
    print(f"lambda = {lam:<6}  J_train {J(model, x, y):6.2f}   ", end="")
    print(f"J_cv {J(model, x_cv, y_cv):6.2f}")
best = min(models, key=lambda lam: J(models[lam], x_cv, y_cv))
print(f"chosen: {best}, and only now J_test = {J(models[best], x_test, y_test):.2f}")

assert best == 3
errors = [J(model, x, y) for model in models.values()]
assert errors == sorted(errors)  # a larger penalty never fits the training set better
assert J(models[best], x_test, y_test) < J(line, x_test, y_test) / 5
