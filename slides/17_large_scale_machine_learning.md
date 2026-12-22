# Large Scale Machine Learning

You have records of $m=100$ million visits to a website, each with $n=100$ features, and you want to predict by logistic regression who will click. Gradient descent takes the step

$$
\theta_j:=\theta_j-\alpha\frac1m\sum_{i=1}^m\left(h_\theta(x^{(i)})-y^{(i)}\right)x_j^{(i)} .
$$

The sum runs over all examples. To move $\theta$ once, by a little, the computer has to read everything. Stored as 8-byte numbers the features take $10^8\cdot100\cdot8=8\cdot10^{10}$ bytes, about 75 GiB, more than fits into the memory of most computers. And we need hundreds of steps.

This note is about two ways out. The first is to realize that a rough idea of the slope is enough to take a step, and that a handful of examples gives a rough idea. The second is to share the sum among many computers. Before either, ask whether you need all the data.

## Do you need them all?

Train on 1000 examples, on 10 000 and on 100 000, and draw the [learning curve](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/10_applying_machine_learning_advice.md). If the training and the validation error have already met, the model has high bias, and the other 99.9 million examples will not improve it. Give it more features first. If there is still a gap, more data help, and it is worth reading on.

## Do not wait for the others

Take three examples, $(x,y)=(1,2)$, $(2,3)$ and $(3,7)$, and the model $h_\theta(x)=\theta x$ with a single parameter. The best value is $\theta=\sum xy/\sum x^2=29/14=2.07$. We start at $\theta=0$ with $\alpha=0.1$.

*Batch gradient descent* looks at all three. At $\theta=0$ the terms $(\theta x-y)x$ are $-2$, $-6$ and $-21$, with the mean $-9.67$, so the step leads to $\theta=0.967$. One pass through the data, one step.

*Stochastic gradient descent* (SGD) moves after every single example, using only that example's term:

- $(1,2)$: the error is $0-2=-2$, and $\theta=0+0.1\cdot2\cdot1=0.2$,
- $(2,3)$: the error is $0.4-3=-2.6$, and $\theta=0.2+0.1\cdot2.6\cdot2=0.72$,
- $(3,7)$: the error is $2.16-7=-4.84$, and $\theta=0.72+0.1\cdot4.84\cdot3=2.172$.

The same pass through the same data has brought us close to the goal. The second example already profited from what the first one taught.

There is a price. A second pass gives $2.155$, $1.893$ and $2.289$. The parameter does not settle at $2.07$. Each example pulls towards its own favorite value, $y/x=2$, $1.5$ and $2.33$, and $\theta$ jumps about between them for ever.

## Why it works

Pick one of the $m$ examples at random, each with probability $1/m$. The expected value of its gradient is

$$
\sum_{i=1}^m\frac1m\left(h_\theta(x^{(i)})-y^{(i)}\right)x^{(i)},
$$

which is exactly the full gradient. A single example points in the right direction *on average*. Far from the minimum nearly all examples agree about the direction, and asking all of them is a waste. Close to the minimum they disagree, the single gradients do not vanish although their mean does, and the noise takes over.

The random choice matters. If the file lists all clicks first and then all the others, SGD sees thousands of steps in one direction followed by thousands in the other. So shuffle the examples before you start. In practice one goes through a shuffled list and shuffles it again for the next pass.

*Mini-batch gradient descent* is the compromise. It averages the gradient over $b$ examples, typically 10 to 1000. With independently drawn examples this divides the variance of the noise by $b$. It also suits the hardware. A matrix product with 100 rows takes much less time than 100 products with one row.

![Paths of gradient descent with 97, 10 and 1 example per step](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/17_paths.svg)

The figure uses the 97 food trucks of the [second note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/02_linear_regression.md), with the feature standardized and $\alpha=0.1$. On the left, 20 passes give 20 calm steps. In the middle, the same number of steps takes 2 passes. On the right, 2 passes give 194 steps, which rush towards the minimum and then buzz around it like flies.

## Comparing the work

A fair comparison counts the examples that were read, not the steps. We simulated 100 000 visits with 20 features and trained a logistic regression in three ways.

![Cost above the minimum against the work done, and the effect of the step size](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/17_convergence.svg)

In the left panel, 100 examples per step ($\alpha=0.3$) come within $0.005$ of the lowest cost after reading a tenth of the data. With all examples per step ($\alpha=4$) this takes about five passes, 50 times the work. In the long run the picture turns around. The batch method keeps improving, while the others hit a floor.

Does the floor matter? The cost is only an estimate from a finite sample. If the validation error can no longer see the difference, being closer to the minimum is worth nothing. With small data sets and an exact answer in reach, however, SGD is the wrong tool. A method such as L-BFGS, or the normal equation for linear regression, finishes the job.

The right panel shows how to lower the floor for steps with one example. With $\alpha=0.1$ the cost stays about $0.08$ too high. With $\alpha=0.003$ the floor is some forty times lower. Best is a step that shrinks,

$$
\alpha=\frac{c_1}{t+c_2},
$$

where $t$ counts the steps. It starts large and gets finer as it approaches the goal. The two constants have to be found by trial, which is why many people simply use a small constant step.

## Is it converging?

For batch gradient descent we plotted $J$ after every step. Now a single evaluation of $J$ would cost a pass through the data. The course suggests a free substitute. Just *before* each update, compute the cost of the current example. Every 1000 examples, plot the average of the last 1000 of these costs.

The curve will be noisy. If you cannot see a trend, average over 5000 instead. If it stays flat even then, the step is too small, the features are poor, or there is a bug. If it rises, make $\alpha$ smaller. Since each cost was computed before the example was used, this average also is an honest estimate for new examples, at least during the first pass.

## Data that never end

A web shop for phones need not store its visits at all. Someone searches for "Android phone 1080p camera". The shop describes every phone by features that depend on the query: how many of the words match its name, its description, and so on. Logistic regression estimates $p(y=1\mid x;\theta)$, the probability of a click, and the ten phones with the highest values are shown. This is called predicting the *click-through rate*. The user clicks on some of them, and we have ten new labeled examples. We take a step for each and throw them away.

This is *online learning*. It is SGD with a stream in place of a list, and it has a second advantage: it adapts when people change. In the next figure, which is simulated, visitors first care about the price and later about the camera.

![Log loss of three learners on a stream of visitors whose preferences change](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/17_online.svg)

A model that stopped learning after 10 000 visitors is badly wrong afterwards. So is, for a long time, one with a steadily shrinking step. By the time the tastes change, its steps have become too small to follow. A constant $\alpha$ keeps up. Here the buzzing that annoyed us before is the price for staying alert.

Two warnings. Predict first and update afterwards, or the measured loss will be too good. And remember that the data are shaped by the system itself. We learn only about phones that we have shown, and the one at the top is clicked more often because it is at the top. The clicks tell us what happened with *this* list. They do not say directly how a different list would have done.

## Many computers, one sum

The second way out keeps the full gradient and splits the work. The gradient is a sum, and a sum can be calculated in pieces.

Take six examples with $x=-1,-0.6,-0.2,0.2,0.6,1$ and $y=1+2x$, the model $h_\theta(x)=\theta_0+\theta_1x$ and $\theta=(0,0)$. One worker holds the first two examples, another the other four. Each adds up $(h_\theta(x)-y)(1,x)$ over its own examples.

![Two workers add up their parts of the gradient and a master combines them](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/17_map_reduce.svg)

This scheme is called *map-reduce*. The workers map their data to partial sums, and the master reduces these to one. The sum is $(-6,-5.6)$, and divided by 6 it gives the gradient $(-1,-0.933)$, exactly as if one computer had done everything.

Send sums, not averages. The two workers' own averages are $(0.6,-0.56)$ and $(-1.8,-1.12)$. The mean of these is $(-0.6,-0.84)$, which is wrong, since it gives the two examples of the first worker as much weight as the four of the second. And add the gradient of the penalty once, at the master, not once per worker.

The scheme fits every algorithm whose main work is a sum over the examples. It applies to the cost $J$ and to the means and variances for feature scaling. For linear regression, the workers can add up $X^TX$ and $X^Ty$. With 100 features these have only 10 000 and 100 entries, no matter how many examples there are, and the master solves the normal equation once. No iteration is needed.

The workers may also be the cores of a single processor. That needs no network, and good linear algebra libraries do it for you when you write the gradient as a matrix product.

In iterative methods the network is the bottleneck, as each step has to collect the gradients and send out the new $\theta$. Frameworks of the kind of Hadoop, which made map-reduce popular, also write their intermediate results to disk, and that is slow if it happens at every step. Today large neural networks are trained by combining both ideas of this note: every processor computes the gradient of its share of a mini-batch, and the shares are added up at every step.

## Try it

The script repeats both hand calculations. Then it learns from a million simulated visitors, of which only 1000 are in memory at a time.

```python
import numpy as np
from scipy.special import expit

# Three points and the model h(x) = theta * x: one pass through the data, two ways.
x, y, alpha = np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 7.0]), 0.1
batch = 0 - alpha * np.mean((0 * x - y) * x)
theta, path = 0.0, []
for xi, yi in zip(x, y):  # do not wait for the others, step at once
    theta -= alpha * (theta * xi - yi) * xi
    path.append(round(float(theta), 3))
best = (x @ y) / (x @ x)
print(f"batch step: {batch:.3f}   three single steps: {path}   best: {best:.3f}")
np.testing.assert_allclose(path, [0.2, 0.72, 2.172])
assert abs(theta - best) < abs(batch - best)

# Map-reduce: two workers with 2 and 4 examples send sums, and the master divides.
X = np.column_stack([np.ones(6), np.linspace(-1, 1, 6)])
y = X @ [1, 2]
parts = [slice(0, 2), slice(2, 6)]
sums = [X[p].T @ (X[p] @ np.zeros(2) - y[p]) for p in parts]  # map
gradient = sum(sums) / 6  # reduce
wrong = np.mean([s / n for s, n in zip(sums, (2, 4))], axis=0)
print("gradient from the workers:", gradient.round(4))
print("mean of the workers' means:", wrong.round(4), "(not the same)")
np.testing.assert_allclose(gradient, X.T @ (0 - y) / 6)
assert not np.allclose(wrong, gradient)

# A stream of a million examples. Only 1000 of them are in memory at any time.
truth, theta = np.array([-1.0, 2.0, 0.5]), np.zeros(3)
rng = np.random.default_rng(0)
for t in range(1000):
    X = np.column_stack([np.ones(1000), rng.normal(size=(1000, 2))])
    y = rng.random(1000) < expit(X @ truth)  # clicked or not
    theta -= 20 / (t + 20) * X.T @ (expit(X @ theta) - y) / 1000
print("learned from the stream:", theta.round(2), "  truth:", truth)
np.testing.assert_allclose(theta, truth, atol=0.05)
```

In scikit-learn, `SGDClassifier` and `SGDRegressor` offer the same through the method `partial_fit`. Their parameter `alpha` is not the step size but the strength of the penalty, our $\lambda/m$. The step size is called `eta0`. Scale the features first, because one $\alpha$ has to suit all of them.

## Questions

**1.** One pass of batch gradient descent takes 100 seconds on one computer. Collecting and distributing the results takes 5 seconds, however many workers there are. How much faster are 4 workers? And 100? What is the limit?

<details>
<summary>Answer</summary>

Four workers need $100/4+5=30$ seconds, which is $3.3$ times faster. A hundred need $1+5=6$ seconds, $16.7$ times faster. The limit is $100/5=20$. Beyond some number of workers, the only thing that helps is to communicate less often.

</details>

**2.** In the example with three points, compute the three single gradients at the minimum $\theta=29/14$. What do you notice?

<details>
<summary>Answer</summary>

They are $0.07$, $2.29$ and $-2.36$. Their sum is zero, as it must be at the minimum, but none of them is zero. So SGD leaves the minimum even if it starts there. If the points lay exactly on a line through the origin, all three would vanish and SGD would settle even with a constant step.

</details>

**3.** Someone lets each of ten workers train its own model to the end on a tenth of the data and averages the ten vectors $\theta$. Is this the same as training on all the data?

<details>
<summary>Answer</summary>

No, not in general. Split the three points into the first two and the last. The first worker finds $\theta=(2+6)/(1+4)=1.6$, the second $7/3=2.33$, and the average is $1.97$, not $2.07$. With many examples per worker, distributed at random, the difference is small, and the method saves a lot of communication. For a neural network it can fail completely, since two good networks may number their hidden units differently.

</details>

**4.** Two workers standardize a feature. One holds the values 0 and 2, the other 4 and 6. Both report a variance of 1. What is the variance of all four values, and what should the workers have sent?

<details>
<summary>Answer</summary>

The mean is 3 and the variance is $(9+1+1+9)/4=5$. The variance *within* the groups says nothing about the distance *between* them. The workers should send the number of values, their sum and the sum of their squares: $2,2,4$ and $2,10,52$. Then the mean is $12/4=3$ and the variance $56/4-3^2=5$.

</details>

## Reference

The outline and the phone shop follow the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The food trucks belong to programming exercise 1, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_1/src/main.ipynb).
