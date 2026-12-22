# Linear Regression with One Variable

Three houses have been sold. The first has 1000 square feet and went for 100 thousand dollars, the second has 2000 and went for 200, and the third has 3000 and also went for 200. Which straight line describes them best, and what does "best" mean?

No line passes through all three points, so every line is wrong somewhere. We need a way to turn the wrongness of a line into a single number, and then a way to find the line for which this number is smallest. These two steps, a *cost function* and its *minimization*, are the pattern of almost everything in this course. Here they are simple enough to do by hand.

## The Hypothesis

In convenient units our training set is

| $i$ | size $x^{(i)}$ (1000 square feet) | price $y^{(i)}$ (100 thousand dollars) |
| --: | --: | --: |
| 1 | 1 | 1 |
| 2 | 2 | 2 |
| 3 | 3 | 2 |

There are $m=3$ examples. The rule that turns a size into a price is the hypothesis

$$
h_\theta(x)=\theta_0+\theta_1x.
$$

The two numbers $\theta_0$ and $\theta_1$ are the *parameters*. The *slope* $\theta_1$ is the extra price per unit of size, and the *intercept* $\theta_0$ is the height of the line at $x=0$. Choosing a line means choosing these two numbers.

## The Cost of a Line

The error of the line at the $i$-th house is $h_\theta(x^{(i)})-y^{(i)}$. We square the errors, so that positive and negative ones cannot cancel, and average them:

$$
J(\theta_0,\theta_1)=\frac1{2m}\sum_{i=1}^m\left(h_\theta(x^{(i)})-y^{(i)}\right)^2.
$$

This is half the *mean squared error*. The factor $\frac12$ is there only to cancel a 2 later, when we differentiate. It moves the values of $J$ but not the position of the minimum. If you compare with a library, remember it: `mean_squared_error` in scikit-learn returns $2J$.

To see $J$ at work, fix $\theta_0=0$ for a moment and vary only the slope. The predictions are $\theta_1,2\theta_1,3\theta_1$. With $\theta_1=0.5$ they are $0.5,1,1.5$, the errors are $-0.5,-1,-0.5$, and

$$
J(0,0.5)=\frac{0.25+1+0.25}{6}=0.25.
$$

A flat line, $\theta_1=0$, has the cost $(1+4+4)/6=1.5$. The slope $\theta_1=1$ hits two houses and misses the third by 1, which costs $1/6\approx0.167$.

![Three lines through the origin and the parabola of their costs](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/02_cost_of_a_slope.svg)

The left panel lives in the world of houses and the right one in the world of parameters. A whole line on the left is one point on the right. Written out, the curve is

$$
J(0,\theta_1)=\frac{(\theta_1-1)^2+(2\theta_1-2)^2+(3\theta_1-2)^2}{6}=\frac{14\theta_1^2-22\theta_1+9}{6},
$$

a parabola with its lowest point at $\theta_1=22/28=11/14\approx0.786$. The cost there is $0.0595$, less than for any of the three lines we tried, although this line passes through none of the points.

### Why Squares

Squares give a smooth curve with a single lowest point, which makes the minimization easy. There is also a statistical reason. If the true prices scatter around a line with normally distributed errors, all of the same variance $\sigma^2$, then the logarithm of the probability of the data is a constant minus $\sum(h_\theta(x^{(i)})-y^{(i)})^2/(2\sigma^2)$. The line with the smallest sum of squares is then the one that makes the data most probable.

The price is sensitivity to outliers. If a typing error turns the third price from 2 into 8, the best line changes from $0.67+0.5x$ to $-3.33+3.5x$. A single wrong number has made the slope seven times as steep.

## The Shape of the Cost

With both parameters free, $J$ is a surface over the plane of $\theta_0$ and $\theta_1$. The left panel below shows it for our three houses. It is a bowl, stretched into a long valley. The right panel shows the same bowl from above. Each curve is a *contour*, a set of lines that are equally bad.

![The cost surface and its contours with the path of gradient descent](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/02_descent.svg)

The valley runs from the upper left to the lower right because the parameters can stand in for each other. A line that is too steep but starts lower still passes near the houses. The two mistakes partly cancel, and the cost hardly notices.

A surface like this has no false bottoms. The course illustrates gradient descent with a hilly landscape that has several valleys, but the cost of linear regression never looks like that. It is *convex*. Any point where the ground is flat is a lowest point.

## Walking Downhill

*Gradient descent* finds the lowest point without seeing the surface. Stand somewhere, measure the slope of the ground in each direction, take a step downhill, repeat. In symbols, for $j=0$ and $j=1$,

$$
\theta_j:=\theta_j-\alpha\frac{\partial}{\partial\theta_j}J(\theta_0,\theta_1).
$$

The partial derivative tells how $J$ changes if $\theta_j$ alone is increased a little. If it is positive, an increase makes things worse, and the minus sign makes $\theta_j$ smaller. If it is negative, $\theta_j$ grows. The number $\alpha>0$ is the *learning rate* and sets the length of the step.

### The Two Derivatives

Write $e^{(i)}=\theta_0+\theta_1x^{(i)}-y^{(i)}$ for the error at house $i$. The chain rule gives

$$
\frac{\partial}{\partial\theta_j}\frac1{2m}\sum_{i=1}^m\left(e^{(i)}\right)^2=\frac1m\sum_{i=1}^me^{(i)}\frac{\partial e^{(i)}}{\partial\theta_j},
$$

and here the 2 from the square has cancelled the $\frac12$. The error grows at the rate 1 with $\theta_0$ and at the rate $x^{(i)}$ with $\theta_1$. So

$$
\frac{\partial J}{\partial\theta_0}=\frac1m\sum_{i=1}^m\left(h_\theta(x^{(i)})-y^{(i)}\right),
\qquad
\frac{\partial J}{\partial\theta_1}=\frac1m\sum_{i=1}^m\left(h_\theta(x^{(i)})-y^{(i)}\right)x^{(i)}.
$$

The first is the average error. The second is the average of error times size, so that large houses have more say about the slope.

### Two Steps by Hand

Start at $\theta=(0,0)$ with $\alpha=0.1$. All predictions are zero and the errors are $-1,-2,-2$. The derivatives are

$$
\frac{-1-2-2}{3}=-\frac53,
\qquad
\frac{-1\cdot1-2\cdot2-2\cdot3}{3}=-\frac{11}3.
$$

Both are negative, so both parameters grow: $\theta_0=0+0.1\cdot\frac53=0.1667$ and $\theta_1=0+0.1\cdot\frac{11}3=0.3667$. The cost falls from $1.5$ to $0.3276$.

The predictions are now $0.5333,0.9,1.2667$ and the errors $-0.4667,-1.1,-0.7333$. The derivatives are $-0.7667$ and $-1.6222$. The second step leads to $\theta=(0.2433,0.5289)$, where the cost is $0.0949$.

Note the order of the work. Both derivatives are computed from the same errors, and only then are both parameters changed. If we changed $\theta_0$ first and used the new value to compute the second derivative, $\theta_1$ would become $0.3333$ instead of $0.3667$. That is a different method. It may work too, but what is said here about steps and learning rates does not apply to it as it stands.

### The Long Valley

Now let it run.

| step | $\theta_0$ | $\theta_1$ | $J$ |
| --: | --: | --: | --: |
| 0 | 0.0000 | 0.0000 | 1.500000 |
| 1 | 0.1667 | 0.3667 | 0.327593 |
| 2 | 0.2433 | 0.5289 | 0.094871 |
| 10 | 0.3349 | 0.6457 | 0.035668 |
| 100 | 0.5550 | 0.5491 | 0.028673 |
| 1000 | 0.6667 | 0.5000 | 0.027778 |

A few steps bring us to the floor of the valley, and hundreds are needed to walk along it. On the floor the derivatives are small, and so are the steps. After 100 steps the cost is within 4% of its final value, while $\theta_0$ is still wrong by a sixth. If you stop as soon as the cost changes by less than some small amount, you may stop here. That can be good enough for predictions, but the parameters are not yet right.

## The Exact Answer

For one variable we can also solve for the minimum. At the lowest point both derivatives are zero. The first one says that the errors average to zero, which means $\theta_0=\bar y-\theta_1\bar x$, where $\bar x$ and $\bar y$ are the means. The best line passes through the point of the means. Put this into the second condition and solve for the slope:

$$
\theta_1=\frac{\sum_i(x^{(i)}-\bar x)(y^{(i)}-\bar y)}{\sum_i(x^{(i)}-\bar x)^2}.
$$

For our houses $\bar x=2$ and $\bar y=\frac53$. The numerator is $(-1)(-\frac23)+0\cdot\frac13+1\cdot\frac13=1$ and the denominator is $1+0+1=2$. So $\theta_1=\frac12$ and $\theta_0=\frac53-1=\frac23$. The predictions are $\frac76,\frac53,\frac{13}6$, the squared errors add up to $\frac16$, and $J=\frac1{36}=0.027778$, as in the table.

Then why walk at all? Because the walk works for every cost function with a derivative, and formulas like this one are rare. Logistic regression has none, nor do neural networks. Linear regression is the place to learn the walk because we can check where it ends.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

size = np.array([1.0, 2.0, 3.0])  # 1000 square feet
price = np.array([1.0, 2.0, 2.0])  # $100 000


def cost(t0, t1):
    return np.mean((t0 + t1 * size - price) ** 2) / 2


def gradient(t0, t1):
    error = t0 + t1 * size - price
    return np.mean(error), np.mean(error * size)


alpha = 0.1
t0 = t1 = 0.0
print("step  theta0  theta1  cost")
for step in range(2001):
    if step in (0, 1, 2, 10, 100, 1000, 2000):
        print(f"{step:4d}  {t0:.4f}  {t1:.4f}  {cost(t0, t1):.6f}")
    slope0, slope1 = gradient(t0, t1)  # both slopes before either update
    t0, t1 = t0 - alpha * slope0, t1 - alpha * slope1

# The same answer without a single step: slope = covariance / variance.
dx, dy = size - size.mean(), price - price.mean()
exact1 = (dx @ dy) / (dx @ dx)
exact0 = price.mean() - exact1 * size.mean()
library = LinearRegression().fit(size[:, None], price)
print(
    f"exact: theta0 = {exact0:.4f}, theta1 = {exact1:.4f}, cost = {cost(exact0, exact1):.6f}"
)

np.testing.assert_allclose(gradient(0.0, 0.0), [-5 / 3, -11 / 3])
np.testing.assert_allclose([exact0, exact1], [2 / 3, 1 / 2])
np.testing.assert_allclose([t0, t1], [exact0, exact1], atol=1e-8)
np.testing.assert_allclose([library.intercept_, library.coef_[0]], [exact0, exact1])
np.testing.assert_allclose(cost(exact0, exact1), 1 / 36)
```

The program compares three independent answers: the walk, the formula and scikit-learn. It also compares the first gradient with the one found by hand. If you write your own version, keep such checks. A wrong gradient often still goes downhill, only to the wrong place.

## The Learning Rate

Go back to the lines through the origin, where everything can be seen. The derivative of the parabola is $(14\theta_1-11)/3$, which is $\frac{14}3$ times the distance from the minimum. One step therefore multiplies the distance by

$$
1-\frac{14}3\alpha.
$$

![Gradient descent on the parabola with a small, a large and a too large learning rate](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/02_step_size.svg)

With $\alpha=0.05$ the factor is $0.77$, and we creep towards the minimum from one side. With $\alpha=0.35$ it is $-0.63$. Each step jumps across the valley, but lands closer than before. With $\alpha=0.45$ it is $-1.1$, and each jump lands higher on the opposite slope. The border is at $\alpha=\frac37\approx0.43$, where the factor is $-1$. The minimum attracts us only below it, although the parabola is as convex as can be.

There is no need to reduce $\alpha$ on the way down. The steps get shorter by themselves, because the slope gets smaller.

With two parameters the bowl has a steep direction and a flat one. The second derivatives of $J$ form the matrix

```math
H=\begin{bmatrix}1&\bar x\\ \bar x&\overline{x^2}\end{bmatrix}
=\begin{bmatrix}1&2\\2&\frac{14}3\end{bmatrix},
```

where $\overline{x^2}$ is the mean of the squared sizes. Its eigenvalues, $5.55$ and $0.12$, are the curvatures across and along the valley. In each direction the distance is multiplied by one minus $\alpha$ times the curvature. The steep direction limits the learning rate to $2/5.55=0.36$. With $\alpha=0.1$ the distance along the valley shrinks by the factor $0.988$ per step, and a hundredfold reduction takes 381 steps. This is the reason for the crawl in the table. [Note 4](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/04_linear_regression_multiple_variables.md) shows how to make the bowl rounder.

The same matrix explains the convexity. Its determinant is $\overline{x^2}-\bar x^2$, the variance of the sizes. As long as the houses do not all have the same size, both curvatures are positive and there is exactly one best line.

## Real Data: Food Trucks

The first programming exercise has data from 97 cities: the population and the profit of a food truck there. Losses count as negative profits. As in the exercise, we run 1500 steps with $\alpha=0.01$ from $\theta=(0,0)$.

![Profit of food trucks against population with fitted lines, and the residuals](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/02_food_trucks.svg)

The cost falls from $32.07$ to $4.483$ and we arrive at $\theta=(-3.63,1.17)$. The exact minimum is at $(-3.90,1.19)$ with the cost $4.477$. The walk has not quite arrived, and in the figure it hardly matters. For a city of 70 000 people both lines predict a profit of about 45 thousand dollars.

For a city of 35 000 people the walk predicts $4520$ dollars and the exact line $2798$. Now it matters, and both numbers deserve distrust, because the smallest city in the data has 50 000 people. The exact line even claims that a truck loses money in any city below 33 000. That is the line being continued into a region where nobody has sold a sandwich.

The right panel shows the *residuals* $y^{(i)}-h_\theta(x^{(i)})$, what the line leaves unexplained. They have no obvious bend, so a straight line is a reasonable choice. But they are not small. Their typical size is 30 thousand dollars, and one city of 61 000 people earns 142 thousand more than the line says. The line accounts for 70% of the variance of the profits. Something other than population matters as well, and with more than one feature we might capture it. This needs a more compact notation, and the [review of linear algebra](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/03_review_of_linear_algebra.md) provides it.

Finally, the line describes how profit and population go together in these cities. It does not promise that a city will bring $1.19$ dollars more for each new inhabitant.

## Questions

**1.** In the [introduction](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/01_introduction_to_machine_learning.md) four houses with the sizes $1,1.5,2,2.5$ and the prices $200,260,350,390$ gave the line $69+132x$. Verify it.

<details>
<summary>Answer</summary>

The means are $\bar x=1.75$ and $\bar y=300$. The deviations of the sizes are $-0.75,-0.25,0.25,0.75$ and those of the prices $-100,-40,50,90$. Their products add up to $75+10+12.5+67.5=165$, and the squared deviations of the sizes to $1.25$. So $\theta_1=165/1.25=132$ and $\theta_0=300-132\cdot1.75=69$.

</details>

**2.** For lines through the origin, which learning rate finds the minimum in a single step from anywhere? Why does this trick not carry over to two parameters?

<details>
<summary>Answer</summary>

The factor $1-\frac{14}3\alpha$ is zero for $\alpha=\frac3{14}\approx0.214$. From $\theta_1=0$ the derivative is $-\frac{11}3$ and the step leads to $\frac{11}{14}$, the minimum.

With two parameters there are two curvatures, $5.55$ and $0.12$. A single $\alpha$ can make only one of the two factors zero. The value for the steep direction is $0.18$, which leaves the distance along the valley almost unchanged. The value for the flat direction is more than 8 and diverges at once.

</details>

**3.** You express the prices in dollars instead of 100 thousand dollars. What happens to $\theta$, to $J$ and to the largest usable learning rate?

<details>
<summary>Answer</summary>

All targets are multiplied by $c=10^5$. Both parameters are multiplied by $c$ and the cost by $c^2=10^{10}$. The matrix $H$ contains only the sizes, so the largest learning rate is still $0.36$. A stopping rule such as "stop when $J$ falls by less than $10^{-3}$" does change its meaning, and this is a reason to use a relative change.

</details>

**4.** Three houses all have the size 2 and the prices $1,2,2$. What are the best lines and what do they cost? What will gradient descent do?

<details>
<summary>Answer</summary>

The variance of the sizes is zero and the formula for the slope is $0/0$. Every line gives the same prediction $p=\theta_0+2\theta_1$ to all three houses, and the best prediction is the mean $\frac53$. So all lines with $\theta_0+2\theta_1=\frac53$ are equally good. Their cost is half the variance of the prices, $\frac12\cdot\frac29=\frac19$.

The bowl has become a trough with a level floor. Gradient descent walks to a point of the floor and stays there. Which point it reaches depends on where it started, not on the data.

</details>

## Reference

These notes follow the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford University and on Coursera.
