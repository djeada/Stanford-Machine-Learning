# Advice for Applying Machine Learning

You have trained a model to predict how much water flows out of a dam from the change of its water level. On new days it is far off. What do you do next? You could collect more data. You could add features, or remove some. You could raise the regularization parameter $\lambda$, or lower it. Each of these can take weeks, and half of them would make this particular model no better.

The central idea of this note is that a model can fail in two opposite ways, and that a cheap measurement tells you which one you have. Either it is too rigid to follow the pattern, or it is so flexible that it follows the accidents of the training set as well. The remedies for one are useless or harmful for the other. So measure first, and spend the weeks afterwards.

## Three sets of data

The data come from programming exercise 5 of the course. There are 12 training examples, 21 validation examples and 21 test examples. Each has one feature $x$, the change of the water level, and a target $y$, the outflow.

The parameters $\theta$ are chosen to make the training examples fit well, so the error on those examples is a flattering measure of quality. We need examples that $\theta$ has never seen. One such set is still not enough. If we try ten models and keep the one with the smallest error on the held-out set, we have used that set to make a choice, and its error has become flattering too. Hence three sets, each with one job:

- the *training* set determines $\theta$,
- the *validation* set (the course calls it the cross-validation set, hence the index "cv") determines everything we choose by comparing models, such as the degree of a polynomial or $\lambda$,
- the *test* set is used once, at the end, to report how good the chosen model is.

A common split is 60, 20 and 20 percent. With millions of examples a much smaller share is enough for the last two, because what matters is their absolute size.

The error is measured the same way on every set. For the training set,

$$
J_{train}(\theta)=\frac{1}{2m}\sum_{i=1}^{m}\left(h_\theta(x^{(i)})-y^{(i)}\right)^2,
$$

and $J_{cv}$ and $J_{test}$ are the same formula with the examples and the number $m_{cv}$ or $m_{test}$ of the other sets. There is no $\lambda$ here. The penalty belongs to the cost we minimize during training, where it steers $\theta$ towards small values. It says nothing about how far the predictions are from the truth.

For a classifier the natural error is often simply the fraction of wrong answers. What to do when one class is rare is the subject of the [next note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/11_machine_learning_system_design.md).

## Two ways to fail

Here are three models for the dam: a straight line, a polynomial of degree 8, and the same polynomial with regularization.

![A straight line, a polynomial of degree 8, and a regularized polynomial of degree 8 fitted to twelve points](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/10_fits.svg)

The outflow is flat for low levels and rises steeply for high ones. A line cannot do that. It misses even the points it was trained on, with $J_{train}=22.37$, and it does about as badly on the validation points, with $J_{cv}=29.43$. This is *underfitting*, or high *bias*.

The polynomial of degree 8 passes almost through every training point: $J_{train}=0.03$. On the validation points it reaches $J_{cv}=53.88$, worse than the line. Most of that comes from the one point on the far right, where the curve shoots up beyond the last training example. This is *overfitting*, or high *variance*.

The pair of numbers is the diagnosis. If the training error is already unacceptable, the model is too rigid. If the training error is fine and the validation error is much larger, it is too flexible. A model can have both problems at once, with a high training error and a large gap on top.

"High" needs a yardstick. Always predicting the training mean gives $J_{cv}=82.25$ here, so the line has learned something. At the other end, ask how well a person or an existing system does the same task. If experts misread 5 percent of the X-ray images, a training error of 6 percent is not a bias problem.

### A case we can do by hand

Take the five training points $x=-2,-1,0,1,2$ with $y=x^2$, that is $y=4,1,0,1,4$. The best line has slope zero by symmetry, and its height is the mean of the targets, $10/5=2$. The errors are $-2,1,2,1,-2$, so the squares add up to $14$ and $J_{train}=14/10=1.4$.

At the new points $x=-1.5,-0.5,0.5,1.5$ the targets are $2.25,0.25,0.25,2.25$. The line still says 2. The squared errors are $0.0625,3.0625,3.0625,0.0625$, so $J_{cv}=6.25/8=0.78$. Both numbers are far from zero, although the data contain no noise at all. That is pure bias. Adding a million more points of the same parabola would leave the line just as wrong.

### Where the names come from

Now suppose that each measured $y$ also carries random noise with variance $\sigma^2$. Imagine collecting the training set many times over. Each time the noise is different, and so is the prediction $h(x)$ at a fixed $x$. Call its average over all these repetitions $\bar h(x)$, and let $f(x)$ be the true value. For a new measurement $y=f(x)+e$ the prediction error splits into three parts,

$$
y-h(x)=e+\left(f(x)-\bar h(x)\right)+\left(\bar h(x)-h(x)\right).
$$

Square this and take the average. The first and the last part are zero on average and independent of each other, and the middle part is a constant, so all products of two different parts average to zero. What remains is

```math
\text{expected squared error}=\underbrace{\sigma^2}_{\text{noise}}+\underbrace{\left(f(x)-\bar h(x)\right)^2}_{\text{bias squared}}+\underbrace{\text{average of }\left(h(x)-\bar h(x)\right)^2}_{\text{variance}}.
```

Try it at $x=0$ in the example above, with noise of variance 1. The line predicts the mean of the five targets there. On average that is $2$, while the truth is $0$, so the squared bias is $4$. The mean of five noisy numbers has variance $1/5$. The expected squared error is $1+4+0.2=5.2$.

With ten measurements at each of the five positions the variance falls to $1/50$, and the error only to $5.02$. More data attack the smallest term. A quadratic has no bias, and with five points its variance at $x=0$ is $17/35=0.49$, more than twice that of the line. Its error is $1.49$. We paid a little variance and got rid of a lot of bias.

In practice we have one training set and see only the sum of the three terms. The names are a way of thinking, and $J_{train}$ and $J_{cv}$ are the evidence.

## Choosing the degree and lambda

To choose a degree, train one polynomial per degree on the training set, compute $J_{cv}$ for each, and take the smallest. The left panel shows the result for the dam.

![Training and validation error against the degree of the polynomial and against the regularization parameter](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/10_selection.svg)

The training error can only fall as the degree grows, because a polynomial of degree 3 is also one of degree 4 with $\theta_4=0$. The validation error falls and then rises. Its smallest value is $5.77$ at degree 3.

The second way is to keep the flexible model and restrain it. We minimize

$$
\frac{1}{2m}\left[\sum_{i=1}^{m}\left(h_\theta(x^{(i)})-y^{(i)}\right)^2+\lambda\sum_{j=1}^{n}\theta_j^2\right]
$$

for a range of values such as $\lambda=0.01,0.03,0.1,0.3,1,3,10$, each about three times the one before. The powers of $x$ must first be brought to a common scale, since $x^8$ is around $10^{13}$ and $x$ around $40$. The mean and the standard deviation for this scaling are computed from the training set only.

| $\lambda$ | $J_{train}$ | $J_{cv}$ |
| --: | --: | --: |
| $0.01$ | $0.22$ | $17.15$ |
| $0.1$ | $0.44$ | $7.93$ |
| $1$ | $1.96$ | $4.26$ |
| $3$ | $4.53$ | $3.83$ |
| $10$ | $14.83$ | $8.89$ |
| $100$ | $56.73$ | $56.29$ |

In the right panel everything runs the other way round. A small $\lambda$ leaves the model flexible and gives high variance. A huge $\lambda$ presses all $\theta_j$ except $\theta_0$ towards zero, and the prediction approaches the training mean, which is high bias. The validation set picks $\lambda=3$, with a smaller error than any of the plain polynomials.

Now, and only now, we open the test set: $J_{test}=3.57$. The line would have had $32.51$.

Do not take the value 3 too seriously. We pooled the 33 training and validation points and split them at random 500 times into 12 and 21. The best $\lambda$ on our grid was $0.3$ most often, and it ranged from $0$ to $30$. With so few points the validation error is itself a noisy measurement. When data are this scarce, use *k-fold cross-validation*: cut the data into, say, ten parts, hold out each part in turn, and average the ten errors. In scikit-learn this is `GridSearchCV`. Give it a `Pipeline` that contains the scaling, so that the scaling is learned anew in every fold.

## Learning curves

Before you collect more data, find out whether they would help. Train on 5 examples, on 6, on 7, and so on, and plot both errors against $m$. For the figure we pooled the 33 points again, held out 11 at random, trained on $m$ of the rest, and repeated this 400 times. The lines are medians. The bands contain the middle half of the repetitions.

![Learning curves of a straight line and of a polynomial of degree 8](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/10_learning_curves.svg)

The training error rises with $m$ in both panels, which looks odd at first. It is easy to pass a line close to five points and harder to pass it close to twenty.

For the line, the two curves meet at a high level. There is nothing left to gain, because the training error is a kind of floor and the floor is too high. This is what high bias looks like, and more data are wasted on it. For the polynomial of degree 8, with $\lambda=0.01$, the training error stays low and the held-out error keeps coming down towards it. There is a gap, and data close it. This is high variance.

The bands carry a second message. A learning curve from a single random subset wanders up and down, and a small dip in it means nothing. Repeat with different subsets before you read anything into the shape.

## What to try next

| Remedy | helps against |
| --- | --- |
| more training examples | high variance |
| fewer features | high variance |
| larger $\lambda$ | high variance |
| additional features, or powers and products of the old ones | high bias |
| smaller $\lambda$ | high bias |

For neural networks the same table holds, with the number of units and layers in the role of the features. A small network is cheap to train and prone to underfitting. A large one is prone to overfitting, and in the course's experience a large network with regularization usually does better than a small one without. Increase the size until the training error is low enough, then deal with the gap.

A high training error may also have a duller cause. Perhaps gradient descent has not converged, the gradient is wrong, or the labels are. Plot the cost against the iterations and check the gradient [numerically](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/09_neural_networks_learning.md). As a further test, train on five examples. A flexible model should be able to learn them by heart. If it cannot, look for a bug.

## Try it

The script below repeats the choice of $\lambda$. The numbers are rounded to one decimal, so the errors differ slightly from the table. `Ridge` in scikit-learn minimizes the sum of the squared errors plus `alpha` times the sum of the squared weights. The course divides both terms by $2m$, which does not move the minimum, so `alpha` is our $\lambda$. Neither penalizes $\theta_0$.

```python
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
```

## Where this advice stops

Everything above assumes that the three sets are drawn from the same source as the data the model will meet. If the validation days come from a wet spring and the training days from a dry summer, the gap between $J_{train}$ and $J_{cv}$ is not variance, and a larger $\lambda$ will not close it. Collect examples of the kind you will be asked about.

A random split is also wrong when examples are related. Ten X-ray images of the same patient must all go into the same set, or the model is tested on people it knows. For a forecast, train on the past and validate on what came later.

Finally, the picture of a validation error that falls and then rises is not a law. Very large neural networks can reach zero training error and still predict well, and their test error may fall a second time as they grow. This was described as *double descent* by Belkin and others in 2019. The two measurements remain useful there. The belief that a perfect fit to the training set is always a bad sign does not.

## Questions

**1.** A classifier is wrong on 1 percent of the training examples and on 11 percent of the validation examples. People are wrong on about 1 percent. A colleague proposes to add 20 new features. What do you answer?

<details>
<summary>Answer</summary>

The training error is as low as it can be expected to get, so there is no sign of bias. The gap of 10 points is variance, or a difference between the two sets. New features make the model more flexible and are more likely to widen the gap. Check first that both sets come from the same source. Then try a larger $\lambda$, fewer features or more examples, and draw a learning curve before paying for the examples.

</details>

**2.** Someone chooses $\lambda$ by taking the value that gives the smallest $J_{train}$. Which value will always win?

<details>
<summary>Answer</summary>

The smallest one on the list. With $\lambda=0$ the training procedure minimizes exactly $J_{train}$, so no other $\theta$ can beat it. The table shows the training error rising steadily with $\lambda$. The training set cannot tell you how much freedom to take away.

</details>

**3.** You compare 100 classifiers on 21 validation examples. Unknown to you, all of them just toss a fair coin. What accuracy do you expect from the best one, and what will it do on the test set?

<details>
<summary>Answer</summary>

The number of correct answers of one classifier follows a binomial distribution with mean $10.5$. The probability that all 100 stay at or below $k$ is the hundredth power of the probability that one does. Summing this up gives an expected maximum of $16.1$ correct answers, or 77 percent. On the test set the winner is back at 50 percent on average. This is why the validation error of a chosen model must not be reported as its quality, and why the effect is worst with many candidates and a small validation set.

</details>

**4.** In the hand example, what is the expected squared error of the line at $x=0$ if the noise has variance 100 instead of 1? Is the quadratic still the better choice?

<details>
<summary>Answer</summary>

For the line it is $100+4+100/5=124$. The quadratic has no bias, but its variance is $100\cdot17/35=48.6$, so its error is $148.6$. The line wins, although it has the wrong shape. The right flexibility depends on the noise and on the amount of data, and not only on the truth we want to describe.

</details>

## Reference

These notes follow Andrew Ng's course [Machine Learning](https://www.coursera.org/learn/machine-learning), offered by Stanford University on Coursera. The data are those of programming exercise 5, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_5/src/main.ipynb). Double descent is described in M. Belkin, D. Hsu, S. Ma and S. Mandal, "Reconciling modern machine-learning practice and the classical bias–variance trade-off", *Proceedings of the National Academy of Sciences* 116, 2019.
