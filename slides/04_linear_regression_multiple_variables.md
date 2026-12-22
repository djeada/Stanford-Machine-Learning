# Linear Regression with Multiple Variables

What is a bedroom worth? In the 47 houses of the first programming exercise, each additional bedroom goes with a price that is higher by 73 thousand dollars. But houses with many bedrooms are also large, and a model that sees only the bedrooms cannot tell the two apart. Put the size into the model as well, and the same data say that a further bedroom *lowers* the price by 9 thousand dollars.

Both numbers are correct, and they answer different questions. To see how, we need regression with several variables. The mathematics is that of one variable, written with matrices. What is new are the practical matters: features measured in very different units, features that overlap, and more freedom than the data can fill.

## The Model

Each example now has $n$ features. The value of feature $j$ in example $i$ is $x_j^{(i)}$, with the example on top and the feature below. The hypothesis is

$$
h_\theta(x)=\theta_0+\theta_1x_1+\theta_2x_2+\cdots+\theta_nx_n.
$$

The constant $\theta_0$ spoils the pattern, so we invent a feature $x_0$ that is always 1. Then $x$ and $\theta$ both have $n+1$ entries and

$$
h_\theta(x)=\theta^\top x.
$$

Write the examples as the rows of a matrix $X$ with $m$ rows and $n+1$ columns, the first of them all ones. This is the *design matrix*. The vector of all predictions is $X\theta$, as in the [review of linear algebra](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/03_review_of_linear_algebra.md).

We will use four made-up flats to compute by hand:

| bedrooms $x_1$ | size $x_2$ (100 square feet) | price $y$ (10 thousand dollars) |
| --: | --: | --: |
| 1 | 10 | 10 |
| 2 | 10 | 12 |
| 1 | 20 | 15 |
| 2 | 20 | 17 |

The prices follow $y=3+2x_1+0.5x_2$ exactly, so we know what the answer should be.

## The Gradient

The cost is the same as before,

$$
J(\theta)=\frac1{2m}\sum_{i=1}^m\left(h_\theta(x^{(i)})-y^{(i)}\right)^2=\frac1{2m}\Vert X\theta-y\Vert^2.
$$

If $\theta_j$ grows by a little, the prediction for example $i$ grows by $x_j^{(i)}$ times as much. The chain rule gives

$$
\frac{\partial J}{\partial\theta_j}=\frac1m\sum_{i=1}^m\left(h_\theta(x^{(i)})-y^{(i)}\right)x_j^{(i)}.
$$

For $j=0$ the last factor is 1 and we recover the old formula for the intercept. The sum is the inner product of column $j$ of $X$ with the vector of errors. Doing this for all columns at once is a multiplication by $X^\top$:

$$
\nabla J(\theta)=\frac1mX^\top(X\theta-y).
$$

Gradient descent is then one line, $\theta:=\theta-\frac\alpha mX^\top(X\theta-y)$. Because the whole vector $\theta$ is replaced at once, all parameters are updated together, as they should be.

For the flats at $\theta=(0,0,0)$ the errors are $-10,-12,-15,-17$. Their mean is $-13.5$. Weighted with the bedrooms, the mean is $-(10+24+15+34)/4=-20.75$. Weighted with the size, it is $-(100+120+300+340)/4=-215$. The gradient is $(-13.5,-20.75,-215)$. Look at the last entry. The size gets a ten times larger push than the bedrooms, although the parameter we are looking for is smaller. The cause is the unit of the size, and it makes gradient descent miserable.

## Feature Scaling

How miserable? For these data gradient descent diverges if $\alpha$ is above $0.0079$. With $\alpha=0.007$ it takes 16 034 steps until all three parameters are correct to $0.01$. After 1000 steps it stands at $(1.52,2.44,0.55)$ instead of $(3,2,0.5)$.

The left panel below shows why. (To draw in two dimensions, the mean was subtracted from every column, which removes the constant.) The cost is a hundred times more curved in the direction of $\theta_2$ than in the direction of $\theta_1$. A step that is short enough for the steep direction is hopelessly short for the flat one.

![Gradient descent zigzags in a narrow valley with raw features and goes straight to the minimum with standardized ones](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/04_feature_scaling.svg)

The cure is to measure every feature in its own natural unit. Subtract the mean $\mu_j$ of the feature and divide by its standard deviation $s_j$:

$$
z_j=\frac{x_j-\mu_j}{s_j}.
$$

This is called *standardizing*. For the flats the means are $1.5$ and $15$ and the standard deviations $0.5$ and $5$. The four rows become $(-1,-1),(1,-1),(-1,1),(1,1)$. The valley turns into a round bowl. In fact $\frac1mZ^\top Z$, where $Z$ now has the column of ones and the two scaled features, is the identity matrix. With $\alpha=1$ the first step from zero lands at

$$
\theta=\frac14Z^\top y=(13.5,1,2.5),
$$

which is the exact minimum. Instead of 16 000 steps we need one. Real data are never this obliging, because real features are correlated, but the gain is usually large.

### Back to the Original Units

The new parameters belong to the new features. To translate, put the definition of $z$ into the model:

$$
13.5+1\cdot\frac{x_1-1.5}{0.5}+2.5\cdot\frac{x_2-15}{5}=3+2x_1+0.5x_2.
$$

In general, a slope is divided by $s_j$, and the constant is reduced by the sum of these slopes times the means. Scaling changes the walk and not the destination. Least squares gives the same predictions with or without it. (This is no longer true once we add a penalty on the size of the parameters, as in the note on [regularization](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/07_regularization.md).)

```python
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
```

### Mistakes That Are Easy to Make

A new flat has to be scaled with the mean and standard deviation *of the training set*. For three bedrooms and 3000 square feet, $z=(3,3)$ and the price is $13.5+3+7.5=24$. The numbers $\mu_j$ and $s_j$ are part of the model and must be stored with it. The pipeline of scikit-learn does this. It also makes sure, when the model is judged on held-out data, that those data have no influence on the scaling.

The column of ones must not be scaled. Its standard deviation is zero, and so is that of any feature that happens to be constant.

The course divides by the range, largest minus smallest value, or by the standard deviation. Either will do, since we only want the features to be of similar size. For sizes of $2000,1600,2400$ and $3000$ the mean is $2250$ and the range $1400$, and the first version gives $-0.18,-0.46,0.11,0.54$. If you write these numbers into an integer NumPy array, they are cut to whole numbers and all four become zero. Convert to floating point first.

## Choosing the Learning Rate

Now the real houses, with size and bedrooms standardized. The features have a correlation of $0.56$, so the bowl is not round, but nearly.

![Cost against iterations for six learning rates](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/04_learning_rate.svg)

This plot of $J$ against the number of iterations is the best diagnostic tool we have. The cost must fall in every step. If it falls slowly and steadily, as for $0.01$, the learning rate is too small. If it grows, $\alpha$ is too large, or there is a mistake in the gradient. The usual advice is to try values that grow roughly threefold, $0.01,0.03,0.1,0.3,1$, and to take one a little below the first that fails.

Watch the red curve for a moment. With $\alpha=1.35$ the cost drops from $65\thinspace592$ to $14\thinspace433$ and then to $9127$, faster than for $\alpha=0.1$. From the next step on it rises, and after ten steps it stands at $32\thinspace974$. One direction of the bowl is a little too steep for this step, and the error in it, small at first, grows by a constant factor each time.

For two standardized features with correlation $\rho$ the curvatures are $1$, $1+\rho$ and $1-\rho$. The largest is $1.56$, so the limit is $\alpha=2/1.56=1.28$. Without scaling, the limit for these houses would be $4\cdot10^{-7}$.

An automatic test may stop the walk when the cost falls by less than, say, a thousandth of a percent in a step. The right threshold is hard to guess. In a flat valley the cost changes little long before the parameters have settled, so look at the curve as well.

## The Normal Equation

As with one variable, we can also go straight to the minimum. There the gradient is zero, $X^\top(X\theta-y)=0$. Therefore

$$
X^\top X\theta=X^\top y,
\qquad\text{or}\qquad
\theta=(X^\top X)^{-1}X^\top y
$$

if the inverse exists. A zero gradient could also mean a maximum or a saddle, but not here. The second derivatives form the matrix $H=\frac1mX^\top X$, and for any vector $v$ we have $v^\top Hv=\frac1m\Vert Xv\Vert^2\ge0$. The cost curves upwards, or is level, in every direction.

For the flats the system is

```math
\begin{bmatrix}4&6&60\\6&10&90\\60&90&1000\end{bmatrix}\theta
=\begin{bmatrix}54\\83\\860\end{bmatrix},
```

and $\theta=(3,2,0.5)$ solves it. The first row reads $12+12+30=54$. No learning rate, no iterations and no scaling were needed.

### Which One to Use

The price of the normal equation is the matrix. To form $X^\top X$ takes about $mn^2$ operations and to solve the system about $n^3$. For a hundred features this is nothing. For $n=10\thinspace000$ the matrix alone fills 800 megabytes, and ten times as many features cost a thousand times as much work in the solution. A step of gradient descent costs only about $mn$. The course puts the changeover at roughly ten thousand features, and that is still a fair guide.

For small and medium tables, then, use a direct method. In practice this means a library, and the library does not form $X^\top X$, for reasons given in the [linear algebra note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/03_review_of_linear_algebra.md). `LinearRegression` in scikit-learn works on $X$ itself, so it needs no scaling, and it treats the intercept separately, so do not add a column of ones. For very many examples or features there is `SGDRegressor`, a relative of our gradient descent that looks at one example at a time and does need scaled features. And for models without such a formula, which is most of them, gradient descent is what remains.

## What a Bedroom Is Worth

Fitting the 47 houses with size and bedrooms gives, in dollars,

$$
h_\theta(x)=89\thinspace598+139.21\cdot\text{size}-8738\cdot\text{bedrooms}.
$$

A house of 1650 square feet with 3 bedrooms should cost $293\thinspace081$ dollars. Now to the odd minus sign.

![Price against bedrooms alone, and with the influence of size removed from both](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/04_bedrooms.svg)

The left panel ignores the size. More bedrooms go with higher prices, by 73 thousand dollars each, mostly because houses with more bedrooms are larger. For the right panel, the size was used to predict the bedrooms and also to predict the price, and what was left of both is plotted. A point on the right side has more bedrooms than usual *for its size*. The slope in this plot is exactly the $-8.7$ thousand dollars of the full model.

So a parameter in multiple regression is the effect of one feature while the others stay fixed. Another bedroom in the same space means smaller rooms, and buyers may not like that. Whenever a feature is added or removed, the meaning of all the other parameters changes.

And do not make too much of the 9 thousand. The points on the right scatter widely. The usual estimate of the uncertainty of this slope, its *standard error*, is 15 thousand dollars, larger than the slope. The data are compatible with a bedroom that is worth nothing, or something, at a given size. A fitted number always comes with a sign, even if the data cannot decide it.

## More Parameters Than Houses

The course introduces the normal equation with this table:

| size | bedrooms | floors | age | price (1000 dollars) |
| --: | --: | --: | --: | --: |
| 2104 | 5 | 1 | 45 | 460 |
| 1416 | 3 | 2 | 40 | 232 |
| 1534 | 3 | 2 | 30 | 315 |
| 852 | 2 | 1 | 36 | 178 |

It shows nicely how to set up $X$, but the formula cannot be applied to it. There are four houses and, with the constant, five parameters. The rank of $X$ is at most 4, so the $5\times5$ matrix $X^\top X$ is singular. Many parameter vectors fit the four prices perfectly. The shortest of them, which `lstsq` returns, is

$$
\theta=(188.4,0.39,-56.1,-93.0,-3.7).
$$

It claims that an extra floor lowers the price by 93 thousand dollars. The errors are zero and the model is worthless. There are two common reasons for a singular $X^\top X$. Either there are too few examples for the number of features, or some features repeat each other, like the size in square feet and in square metres. Remove features, find more examples, or add the penalty of [note 7](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/07_regularization.md), which makes the solution unique.

## Curves from a Linear Model

"Linear" refers to the parameters. Nothing stops us from inventing features. With $x_1=x$, $x_2=x^2$ and $x_3=x^3$, the same formulas fit

$$
h_\theta(x)=\theta_0+\theta_1x+\theta_2x^2+\theta_3x^3,
$$

which is *polynomial regression*. Other functions work as well, for example $\sqrt x$, or the product of the width and the depth of a plot. Scaling now becomes a necessity. For a size of 1000, the cube is a billion.

New features cost nothing to invent, and so it is easy to add too many.

![Polynomials of degree 1, 2 and 8 for the houses, and their errors on fitted and on left-out houses](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/04_polynomials.svg)

The degree 8 curve on the left bends down between 3500 and 4200 square feet, where there are two houses, and then shoots up to catch the last one. On the right, the gray line is the root mean square error on the houses used for the fit. It can only go down, from $64.2$ to $58.2$ thousand dollars, since each polynomial contains all the lower ones. For the red line each house was predicted from the other 46. The straight line scores $67.1$, the degree 8 polynomial $518$. Almost all of that comes from the largest house, which the curve misses wildly as soon as it is not allowed to see it.

The red line does not rise smoothly. Degree 6 even has the lowest value, $63.9$. With 47 houses such a small difference is mostly luck, and nobody should prefer a sixth-degree polynomial on this evidence. The simplest model that does about as well as the best is the sensible choice, and here that is the straight line. How to make this decision with care is the topic of [note 10](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/10_applying_machine_learning_advice.md).

## Questions

**1.** A colleague standardizes the training data with their means, and new data with the means of the new data. What price does the model of the four flats give to a new flat with 3 bedrooms and 3000 square feet if it comes alone?

<details>
<summary>Answer</summary>

The mean of a single flat is the flat itself, so $z=(0,0)$ and the prediction is $13.5$, the average training price, instead of $24$. (The standard deviation is zero as well, so a careless program would divide by zero.) Every flat that comes alone gets this price. With larger batches the mistake is harder to see: the price of a flat then depends on which other flats happen to be in the same batch.

</details>

**2.** With standardized features the 47 houses give $\theta=(340.413,109.448,-6.578)$ in thousands of dollars. The means are $2000.68$ square feet and $3.1702$ bedrooms, the standard deviations $786.20$ and $0.75284$. Predict the price of 1650 square feet with 3 bedrooms. What does the first parameter mean?

<details>
<summary>Answer</summary>

The features are $z_1=(1650-2000.68)/786.20=-0.4460$ and $z_2=(3-3.1702)/0.75284=-0.2261$. The price is $340.413-109.448\cdot0.4460+6.578\cdot0.2261=293.08$, the same as in the original units.

The first parameter is the prediction for $z=0$, a house of average size and with an average number of bedrooms. This is the mean price. The intercept in the original units, 90 thousand dollars, is the price of a house without size and without bedrooms and means nothing.

</details>

**3.** Two standardized features have the correlation $0.99$. What is the largest learning rate, and how many steps with $\alpha=1$ reduce the error in the flattest direction by a factor of 100? Would further scaling help?

<details>
<summary>Answer</summary>

The curvatures are $1.99$, $1$ and $0.01$. The limit is $2/1.99=1.005$. With $\alpha=1$ the error in the flat direction is multiplied by $0.99$ in each step, and $0.99^k=0.01$ gives $k=458.2$, so 459 steps.

Scaling does not help. It makes the features equally long but does not change the angle between them. The flat direction is $\theta_1-\theta_2$: raise one parameter, lower the other, and the predictions hardly change. Replacing the features by their sum and difference, scaled again, would help. So would dropping one of them.

</details>

**4.** You add a feature and the training cost falls. Is the feature useful? What if the feature is the last digit of the house number?

<details>
<summary>Answer</summary>

You cannot tell. The old model is a special case of the new one, with the new parameter set to zero, so the minimum cannot rise. It falls even for the last digit of the house number, because in a finite sample no column is exactly uncorrelated with the errors. Judge the feature by predictions for houses that were not used in the fit.

</details>

## Reference

These notes follow the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford University and on Coursera. The table of four houses is from the lectures, and the 47 houses are from the first programming exercise.
