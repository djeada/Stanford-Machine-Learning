# Regularization

A factory puts every microchip through two tests, and an inspector decides whether it passes. We have the results for 118 chips and want a rule that decides for new ones. The good chips sit in the middle of the picture and the bad ones around them, so a straight boundary is useless. We give logistic regression more freedom: all products of powers of the two test results up to degree 6, which makes 28 columns including the constant. Now it can draw almost any closed curve, and it does.

![Decision boundaries for the microchips with no penalty, a moderate penalty and a very strong one](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/07_boundaries.svg)

On the left the boundary bends around single chips. It gets 89% of them right, but the dents and the narrow bays only follow single chips that happened to fail, and the next batch would put them elsewhere. On the right the model hardly reacts to the data. In the middle is a boundary one could explain to the inspector. All three pictures use the same 28 columns. What differs is a single number, $\lambda$, which sets the price for large parameters. Charging that price is called *regularization*.

## Why large parameters are a bad sign

Without a price the largest parameter is about $4300$. The test results lie between $-1$ and $1.1$, so how can anything be multiplied by 4300? Only if several huge terms cancel almost exactly at the training points. Between the points the cancellation fails, and the boundary swings wildly. If one chip is replaced, all these parameters change.

This is *overfitting*, or high variance: the model has enough freedom to describe the accidents of the sample. The opposite, *underfitting* or high bias, is what we see on the right.

One remedy is to remove features by hand. But which ones? Regularization keeps all of them and makes each one pay for its size. A parameter is then large only if the data support it strongly.

## The penalized cost

For linear regression the cost becomes

$$
J(\theta)=\frac{1}{2m}\left[\sum_{i=1}^m\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)^2+\lambda\sum_{j=1}^n\theta_j^2\right].
$$

The first sum wants to be close to the data. The second wants small parameters. The *regularization parameter* $\lambda\geq0$ sets the rate of exchange between them.

The second sum starts at $j=1$. The constant $\theta_0$ is not penalized, because it only sets the general level. House prices are far from zero, and there is no reason to pull them down.

The lectures introduce the idea with the curve $\theta_0+\theta_1x+\theta_2x^2+\theta_3x^3+\theta_4x^4$. Add $1000\theta_3^2+1000\theta_4^2$ to the cost, and the best $\theta_3$ and $\theta_4$ are nearly zero. What remains is close to a parabola. The general form does the same without knowing in advance which terms are superfluous.

### Three points, by hand

Take $x=-1,0,1$ and $y=1,3,5$. The points lie exactly on $y=3+2x$, so without a penalty the slope is 2 and nothing is left over.

The mean of $x$ is zero, and therefore the best intercept is the mean of $y$, which is 3, whatever the slope is. The remaining errors are $\theta_1x-2x$, and their squares add up to $2(\theta_1-2)^2$. The cost is

$$
J=\frac{2(\theta_1-2)^2+\lambda\theta_1^2}{6}.
$$

Setting the derivative $\frac16\bigl(4(\theta_1-2)+2\lambda\theta_1\bigr)$ to zero gives

$$
\theta_1=\frac{4}{2+\lambda}.
$$

![Data term, penalty and their sum for the three points, and the best slope as a function of lambda](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/07_hand_example.svg)

For $\lambda=2$ the slope is 1. The predictions are $2,3,4$ instead of $1,3,5$, and the squared errors add up to 2. The cost is $(2+2)/6=2/3$. The perfect line would cost $(0+8)/6=4/3$, twice as much. So the penalty makes the fit to the training data *worse* on purpose.

In this example that is foolish, since the data have no noise. Regularization is a bet that the data are noisy and that moderate parameters are more likely than extreme ones. The bet pays when there are many features and few examples.

## Gradient descent with a penalty

The derivative of $\frac{\lambda}{2m}\theta_j^2$ is $\frac\lambda m\theta_j$. Hence

$$
\frac{\partial J}{\partial\theta_0}=\frac1m\sum_{i=1}^m\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)x_0^{(i)},
$$

$$
\frac{\partial J}{\partial\theta_j}=\frac1m\sum_{i=1}^m\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)x_j^{(i)}+\frac\lambda m\theta_j\qquad(j\geq1).
$$

Put this into the update rule and collect the terms with $\theta_j$:

$$
\theta_j:=\theta_j\left(1-\alpha\frac\lambda m\right)-\frac\alpha m\sum_{i=1}^m\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)x_j^{(i)} .
$$

Each step first shrinks the parameter a little and then does what gradient descent always did. With $\alpha=0.01$, $\lambda=10$ and $m=50$ the factor is $0.998$. This is why the method is called *weight decay* in the literature on neural networks.

*Logistic* regression uses the same two formulas, with the sigmoid inside $h_\theta$. Its cost is the log loss from the [previous note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/06_logistic_regression.md) plus the same term $\frac{\lambda}{2m}\sum_{j\geq1}\theta_j^2$.

## The normal equation with a penalty

For linear regression we can solve for the minimum directly. In matrix form the gradient is

$$
\nabla J=\frac1m\bigl(X^T(X\theta-y)+\lambda L\theta\bigr),
$$

where $L$ is the identity matrix with its first diagonal entry replaced by zero, so that $\theta_0$ is left alone. With $n=2$ features,

```math
L=\begin{bmatrix}0&0&0\\0&1&0\\0&0&1\end{bmatrix}.
```

Setting the gradient to zero gives

$$
(X^TX+\lambda L)\theta=X^Ty .
$$

For the three points and $\lambda=2$ this reads

```math
\begin{bmatrix}3&0\\0&2+2\end{bmatrix}\begin{bmatrix}\theta_0\\\theta_1\end{bmatrix}=\begin{bmatrix}9\\4\end{bmatrix},
```

so $\theta=(3,1)$, as before. The method is known as *ridge regression*.

There is a bonus. If two features are copies of each other, or if there are more features than examples, $X^TX$ has no inverse, and infinitely many $\theta$ fit equally well. For any $\lambda>0$ the matrix $X^TX+\lambda L$ can be inverted. To see this, suppose it sends some $v$ to zero. Then

$$
0=v^T(X^TX+\lambda L)v=\Vert Xv\Vert^2+\lambda\sum_{j\geq1}v_j^2 .
$$

Both terms must vanish. So $v_j=0$ for $j\geq1$, and what is left of $Xv$ is the constant $v_0$, which must be zero too.

```python
import numpy as np
from sklearn.linear_model import Ridge

x = np.array([-1.0, 0.0, 1.0])
y = np.array([1.0, 3.0, 5.0])  # exactly y = 3 + 2x
X = np.column_stack([np.ones(3), x])
m = len(y)
L = np.diag([0.0, 1.0])  # the zero leaves the intercept alone


def cost(theta, lam):
    residual = X @ theta - y
    return (residual @ residual + lam * theta @ L @ theta) / (2 * m)


print("lambda  intercept  slope  squared residuals")
for lam in (0.0, 2.0, 8.0, 100.0):
    theta = np.linalg.solve(X.T @ X + lam * L, X.T @ y)
    residual = X @ theta - y
    print(f"{lam:6.0f}  {theta[0]:9.3f}  {theta[1]:5.3f}  {residual @ residual:17.3f}")

    np.testing.assert_allclose(theta, [3.0, 4.0 / (2.0 + lam)])  # the formula by hand
    gradient = (X.T @ residual + lam * L @ theta) / m
    np.testing.assert_allclose(gradient, 0.0, atol=1e-12)
    library = Ridge(alpha=lam).fit(x[:, None], y)  # same objective, times 2m
    np.testing.assert_allclose(library.predict(x[:, None]), X @ theta)

# With lambda = 2 the flatter line wins, although it misses two of the three points.
exact, ridge = np.array([3.0, 2.0]), np.array([3.0, 1.0])
print(f"J(slope 2) = {cost(exact, 2.0):.3f}, J(slope 1) = {cost(ridge, 2.0):.3f}")
np.testing.assert_allclose([cost(exact, 2.0), cost(ridge, 2.0)], [4 / 3, 2 / 3])
```

The table it prints shows the slope going from 2 to 1, $0.4$ and $0.039$ as $\lambda$ grows from 0 to 2, 8 and 100, while the intercept stays at 3. In the limit only the mean of $y$ remains.

## Choosing λ

The training data cannot choose $\lambda$. Any increase makes the fit to them worse, so they always vote for zero. We have to ask chips that were not used for fitting. In *cross-validation* the 118 chips are split into ten groups, and each group is predicted by a model fitted to the other nine. We repeat this with ten different splits and average the log loss.

![Training and held-out loss against lambda, and the shrinking of the 27 parameters](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/07_lambda.svg)

| $\lambda$ | largest parameter | loss on training chips | loss on held-out chips |
| --: | --: | --: | --: |
| $0.0001$ | $72$ | $0.279$ | $0.66$ |
| $0.01$ | $6.7$ | $0.317$ | $0.44$ |
| $0.1$ | $4.2$ | $0.352$ | $0.42$ |
| $1$ | $2.0$ | $0.462$ | $0.50$ |
| $100$ | $0.06$ | $0.680$ | $0.68$ |

The gray curve only rises. The red one has its minimum near $\lambda=0.1$. With no penalty at all the held-out loss is in the hundreds, far off the scale, because the model is certain about some chips and wrong. At the other end the loss approaches $\log2=0.693$, that of a model that always answers $0.5$.

The held-out loss is measured *without* the penalty. The penalty is a tool for finding $\theta$. What we care about afterwards is the quality of the predictions.

The minimum is broad. Between $0.03$ and $0.3$ the loss changes by less than $0.03$, so there is no point in giving $\lambda$ to three digits. Search on a logarithmic scale, in steps of about a factor of 3. If accuracy is all you look at, the choice is even less clear: every $\lambda$ from $0.0001$ to 1 gets between 78% and 81% of the held-out chips right. The [note on applying these methods](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/10_applying_machine_learning_advice.md) says more about validation sets.

## Units matter

The penalty adds up squares of parameters, and a parameter carries the units of its feature. Suppose $x$ in the three-point example was in metres, and we change to centimetres. For the same line the slope is 100 times smaller and its square 10 000 times smaller. With $\lambda=2$ the best slope is now $400/20\ 002=0.019998$ per centimetre, or $1.9998$ per metre. The penalty that halved the slope has become ineffective, just because of a change of units.

So bring the features to a common scale before penalizing, usually by subtracting the mean and dividing by the standard deviation. Compute both from the training data only, and use the same two numbers for new data. The microchip tests already share a scale, which is why we could skip this step.

## Squares or absolute values

One can also charge for $\lvert\theta_j\rvert$ instead of $\theta_j^2$. This is the *lasso*. For the three points the cost is $\frac16\bigl(2(\theta_1-2)^2+\lambda\lvert\theta_1\rvert\bigr)$. As long as $\theta_1>0$ the derivative vanishes at $\theta_1=2-\lambda/4$. At $\lambda=8$ the slope reaches zero, and there it stays.

The violet line in the figure above shows the difference. A square is very cheap near zero, so ridge regression makes parameters small but never exactly zero. An absolute value costs the same per unit all the way down, and a weak feature is dropped altogether.

![Coefficients of the diabetes data against lambda for ridge regression and for the lasso](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/07_ridge_and_lasso.svg)

The data here are 442 diabetes patients with ten measurements each, all standardized. The target is a score for the progress of the disease one year later. Look at the blood values s1 and s2, which have a correlation of $0.90$. Without a penalty they get the parameters $-37.7$ and $22.7$, two large numbers that mostly cancel. Ridge regression with $\lambda=10$ reduces them to $-11.3$ and $1.8$. The lasso drops s2 completely, and with stronger penalties only the body mass index and s5 are left.

If you believe that only a few features matter, or want a short formula, try the lasso. If many features matter a little, ridge is usually the better guess. When two features are nearly copies, do not read much into which one the lasso keeps. A slightly different sample may keep the other.

## Matching λ to a library

Programs write the same idea with different constants, and a $\lambda$ copied from one to another can mean something else. To compare, multiply the cost by a constant until the data terms agree.

| method in scikit-learn | what it minimizes | setting that matches our $\lambda$ |
| --- | --- | --- |
| `Ridge` | sum of squares plus $\alpha\sum\theta_j^2$ | $\alpha=\lambda$ |
| `Lasso` | sum of squares over $2m$, plus $\alpha\sum\lvert\theta_j\rvert$ | $\alpha=\lambda/(2m)$ |
| `LogisticRegression` | $C$ times the sum of log losses, plus $\frac12\sum\theta_j^2$ | $C=1/\lambda$ |

In the last line a *large* $C$ means *little* regularization. From version 1.10 on, scikit-learn deprecates $C$ in favour of $\alpha=1/C$, which then equals our $\lambda$. These three leave the intercept unpenalized, except for `LogisticRegression` with the solver `liblinear`.

Our $\lambda$ is divided by $m$ together with the data term. For a fixed $\lambda$ the penalty therefore counts less and less as data accumulate, which is reasonable: with plenty of data there is less to be protected from. Texts that write average loss plus $\lambda\sum\theta_j^2$ keep the balance fixed instead.

## What it cannot do

Regularization reduces variance and pays with bias. If a model underfits, more of it makes matters worse. It does not repair a wrong model, an unrepresentative sample or labels that are wrong. And the shrunken parameters are biased by design, so the usual formulas for their standard errors no longer hold, and their size does not tell how strongly a feature *causes* anything.

## Questions

**1.** In the three-point example every point is recorded twice, so that $m=6$. What is the slope for $\lambda=2$, and why is it not 1?

<details>
<summary>Answer</summary>

The data term doubles: $4(\theta_1-2)^2+2\theta_1^2$ is smallest at $\theta_1=8/6=1.33$. The penalty stays the same while the evidence has doubled, so the data win more of the argument. As $m$ grows, the slope approaches 2.

</details>

**2.** Instead, the feature is recorded twice: $x_2=x_1$, still three points and $\lambda=2$. Find $\theta_1$ and $\theta_2$. Compare the total slope with the single-feature result.

<details>
<summary>Answer</summary>

Only the sum $s=\theta_1+\theta_2$ matters for the predictions, and for a given sum the squares are smallest when both are equal. So $\theta_1=\theta_2=s/2$, and the penalty is $\lambda s^2/2$. Minimizing $2(s-2)^2+s^2$ gives $s=4/3$, thus $\theta_1=\theta_2=2/3$. The load is shared, and the total slope is shrunk less than before, to $1.33$ instead of 1.

</details>

**3.** By mistake $\theta_0$ is penalized too. Which line do we get for the three points with $\lambda=2$? What would happen if all $y$ were larger by 1000?

<details>
<summary>Answer</summary>

The first equation becomes $(3+2)\theta_0=9$, so $\theta_0=1.8$ instead of 3, and all predictions are too low by $1.2$. With 1000 added, $\theta_0=3009/5=601.8$ instead of 1003. The predictions miss by about 400 although only the zero point of the scale has moved. A sensible method should not depend on that.

</details>

**4.** A colleague reports a training loss of $0.46$ and a held-out loss of $0.50$ for $\lambda=1$ and wants to reduce overfitting by trying $\lambda=10$. What do you say?

<details>
<summary>Answer</summary>

The gap between the two losses is small, and both are high compared with what smaller values of $\lambda$ reach. That is underfitting. On the microchips $\lambda=10$ raises the held-out loss to $0.63$. The direction to try is down.

</details>

## Reference

The outline follows the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The microchip data belong to its [exercise 2](https://github.com/djeada/Stanford-Machine-Learning/tree/main/src/exercise_2). The diabetes data come with scikit-learn, and the objectives of its estimators are given in the [guide to linear models](https://scikit-learn.org/1.8/modules/linear_model.html).
