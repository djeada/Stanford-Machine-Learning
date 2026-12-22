import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Experience: four sold houses (made up). Size in 1000 square feet, price in $1000.
size_train = np.array([[1.0], [1.5], [2.0], [2.5]])
price_train = np.array([200.0, 260.0, 350.0, 390.0])

# Two more houses that neither model may look at while it learns.
size_test = np.array([[1.2], [2.2]])
price_test = np.array([215.0, 370.0])

line = LinearRegression().fit(size_train, price_train)
baseline = DummyRegressor(strategy="mean").fit(size_train, price_train)

print(f"learned rule: price = {line.intercept_:.0f} + {line.coef_[0]:.0f} * size")
for name, model in {"line": line, "always the mean": baseline}.items():
    guess = model.predict(size_test)
    error = mean_absolute_error(price_test, guess)
    print(f"{name:>15}: guesses {np.round(guess, 1)}, mean absolute error {error:.1f}")

np.testing.assert_allclose([line.intercept_, line.coef_[0]], [69.0, 132.0])
np.testing.assert_allclose(line.predict(size_test), [227.4, 359.4])
np.testing.assert_allclose(baseline.predict(size_test), [300.0, 300.0])
assert np.isclose(mean_absolute_error(price_test, line.predict(size_test)), 11.5)
assert np.isclose(mean_absolute_error(price_test, baseline.predict(size_test)), 77.5)
