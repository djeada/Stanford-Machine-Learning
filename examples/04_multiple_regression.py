import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Bedrooms, size in 100 square feet, and price in $10 000 of four made-up flats.
flats = np.array([[1.0, 10.0], [2.0, 10.0], [1.0, 20.0], [2.0, 20.0]])
price = np.array([10.0, 12.0, 15.0, 17.0])


def descend(X, alpha, steps):
    theta = np.zeros(X.shape[1])
    for _ in range(steps):
        theta = theta - alpha * X.T @ (X @ theta - price) / len(price)
    return theta


def with_ones(x):
    return np.column_stack([np.ones(len(x)), x])


mean, scale = flats.mean(axis=0), flats.std(axis=0)
raw = descend(with_ones(flats), alpha=0.007, steps=1000)
theta = descend(with_ones((flats - mean) / scale), alpha=1.0, steps=1)
print("raw features,    1000 steps:", raw.round(3))
print("scaled features,    1 step: ", theta.round(3))

# Back to bedrooms and square feet: divide the slopes, then correct the constant.
slopes = theta[1:] / scale
constant = theta[0] - slopes @ mean
print(f"price = {constant:.1f} + {slopes[0]:.1f} * bedrooms + {slopes[1]:.1f} * size")

# A new flat is scaled with the old mean and scale, which is what a pipeline does.
new = np.array([[3.0, 30.0]])
by_hand = theta[0] + (new - mean) / scale @ theta[1:]
pipeline = make_pipeline(StandardScaler(), LinearRegression()).fit(flats, price)
print("new flat:", by_hand, "pipeline:", pipeline.predict(new))

np.testing.assert_allclose(theta, [13.5, 1.0, 2.5])
np.testing.assert_allclose([constant, *slopes], [3.0, 2.0, 0.5])
np.testing.assert_allclose(by_hand, [24.0])
np.testing.assert_allclose(pipeline.predict(new), by_hand)
assert abs(raw - [3.0, 2.0, 0.5]).max() > 0.1  # 1000 raw steps are not enough
