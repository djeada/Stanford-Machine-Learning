# Logistic Regression

A university has the results of 100 earlier applicants: their scores in two entrance exams, and whether they were admitted. A new applicant scored 45 in the first exam and 85 in the second. Will she get in?

The answer we want is not a number on a scale, as the price of a house was. It is yes or no, which we write as $y=1$ or $y=0$. The same kind of question decides whether an email is spam, whether a payment is fraudulent, and whether a tumour is malignant. This is *classification*. Logistic regression answers it in two steps. It first computes a *probability* that $y=1$, and then a separate rule turns the probability into a decision. For our applicant the probability will come out as $0.776$.

## Why not a straight line?

We already know how to fit a line to numbers, and 0 and 1 are numbers. So one could fit $h_\theta(x)=\theta^Tx$ to the labels and predict $y=1$ wherever the line is above $0.5$. The left panel below tries this on tumour sizes that we have made up.

![A line fitted to labels 0 and 1 moves when three large tumours are added, while a sigmoid curve stays where it is](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/06_line_and_sigmoid.svg)

The dashed line crosses $0.5$ at size $3.52$, a sensible place. Now three more patients arrive with very large tumours, all malignant. They tell us nothing new, since large tumours were already predicted to be malignant. But the line has to come close to these points too, so it tilts, and the crossing moves to $4.17$. The malignant tumour of size 4 is now called benign. The line also predicts $1.22$ at size 16, and that cannot be a probability.

The trouble is the shape. We need a curve that levels off at 0 and at 1, so that a point far out on the correct side has no pull. The right panel shows such a curve. Its crossing stays at $3.56$ with and without the three patients.

## The sigmoid

Keep the weighted sum of the features, but call it a *score*,

$$
z=\theta^Tx=\theta_0+\theta_1x_1+\cdots+\theta_nx_n,
$$

where $x_0=1$ as before. Then squeeze it into the interval between 0 and 1 with the *sigmoid* or logistic function $g$:

$$
h_\theta(x)=g(\theta^Tx),\qquad g(z)=\frac{1}{1+e^{-z}} .
$$

A score of 0 gives $g(0)=0.5$. A score of 2 gives $0.881$, and $-2$ gives $0.119$. The two add up to 1, because $g(-z)=1-g(z)$. We read $h_\theta(x)$ as the probability that $y=1$ for an example with features $x$, and $1-h_\theta(x)$ as the probability that $y=0$.

Why this curve and not another one that rises from 0 to 1? Solve $h=g(z)$ for the score:

$$
z=\log\frac{h}{1-h}.
$$

The fraction $h/(1-h)$ is the *odds*. A probability of $0.8$ means odds of 4 to 1. So logistic regression assumes that the logarithm of the odds is a linear function of the features. This gives each parameter a meaning: raising $x_j$ by one unit multiplies the odds by $e^{\theta_j}$. For the applicants we shall find $\theta_1=0.206$, so each additional point in the first exam multiplies the odds of admission by $e^{0.206}=1.23$.

It is an assumption, and data can violate it. Whether a predicted $0.7$ really comes true in about 70 of 100 cases is a question about *calibration*, and it has to be checked on data that were not used for fitting.

## The decision boundary

Suppose we predict $y=1$ whenever $h_\theta(x)\geq0.5$. That happens exactly when the score is not negative. The points with $\theta^Tx=0$ form the *decision boundary*.

Take $\theta=(-3,1,1)$. The boundary is $-3+x_1+x_2=0$, the straight line $x_2=3-x_1$. The point $(1,1)$ has the score $-1$ and $h=0.269$, so we predict 0. The point $(3,2)$ has the score $2$ and $h=0.881$, so we predict 1.

The boundary is a line because the score is linear in $x_1$ and $x_2$. If we add squares as features and take

$$
h_\theta(x)=g(-1+x_1^2+x_2^2),
$$

the boundary becomes the circle $x_1^2+x_2^2=1$, with $y=1$ predicted outside. The model is still linear in $\theta$, so nothing about the fitting changes. With more powers one gets almost any shape, and with it the danger of overfitting, which is the subject of the [note on regularization](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/07_regularization.md).

The boundary belongs to $\theta$. The training data are only used to find $\theta$.

## What a wrong probability should cost

To choose $\theta$ we need a cost. Our first candidate is the squared error of linear regression, but there is a more natural one. Ask how probable the observed labels are according to the model. For one example that is $h$ if $y=1$ and $1-h$ if $y=0$. Both cases fit into one expression,

$$
h^y(1-h)^{1-y},
$$

since one of the exponents is always zero. For independent examples the probabilities multiply. We want the product to be large. Taking the logarithm turns the product into a sum, and a minus sign turns "large" into "small":

$$
J(\theta)=-\frac1m\sum_{i=1}^m\Bigl[y^{(i)}\log h_\theta(x^{(i)})+(1-y^{(i)})\log\bigl(1-h_\theta(x^{(i)})\bigr)\Bigr].
$$

This is the *log loss* or cross-entropy, and minimizing it is called maximum likelihood estimation. If the truth is $y=1$, an example costs $-\log h$: nothing for $h=1$, $0.69$ for $h=0.5$, $4.6$ for $h=0.01$, and without limit as $h$ goes to 0. Being confident and wrong is what the log loss punishes.

![Log loss and squared error for one example, and the cost of four students as a function of the slope](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/06_losses.svg)

The left panel compares it with the squared error, for $y=1$. When the score is very wrong, far to the left, the squared error is flat. Its slope there is almost zero, so gradient descent gets no hint in which direction to go. The log loss keeps falling at a rate of nearly 1 per unit of score.

The right panel shows the consequence for the cost of four examples that we will meet in a moment. With squared error the cost has a small dip and two long plateaus. With log loss it is bowl-shaped, or *convex*: wherever we start, downhill leads to the minimum. The proof comes with the second derivative below.

## The gradient

First we need the slope of the sigmoid. Differentiating $(1+e^{-z})^{-1}$ gives

$$
g'(z)=\frac{e^{-z}}{(1+e^{-z})^2}=\frac{1}{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}}=g(z)\bigl(1-g(z)\bigr).
$$

It is largest at $z=0$, where it equals $1/4$. Now take the loss of one example, $\ell=-y\log h-(1-y)\log(1-h)$ with $h=g(z)$, and use the chain rule:

$$
\frac{d\ell}{dz}=\left(-\frac yh+\frac{1-y}{1-h}\right)h(1-h)=-y(1-h)+(1-y)h=h-y .
$$

The factor $h(1-h)$ from the sigmoid has cancelled, and only the error is left. This is why log loss and sigmoid belong together. Finally $z=\theta^Tx$ changes with $\theta_j$ at the rate $x_j$, so

$$
\frac{\partial J}{\partial\theta_j}=\frac1m\sum_{i=1}^m\bigl(h_\theta(x^{(i)})-y^{(i)}\bigr)x_j^{(i)},
\qquad
\nabla J=\frac1mX^T(h-y).
$$

It looks exactly like the gradient of linear regression. The difference is hidden in $h$, which now contains the sigmoid. Gradient descent repeats $\theta:=\theta-\alpha\nabla J$, changing all parameters at the same time.

One more derivative gives the matrix of second derivatives,

$$
H=\frac1mX^TDX,
$$

where $D$ is diagonal with the entries $h^{(i)}(1-h^{(i)})$. For any vector $v$ the number $v^THv$ is an average of terms $h(1-h)(v^Tx)^2$, none of them negative. Therefore the cost curves upward in every direction, and it is convex.

## Four students, by hand

Four students studied $-2,-1,1$ and $2$ hours more than the average, and the outcomes were $0,1,0,1$. One student passed with little work and one failed in spite of more, so no threshold on the hours gets all four right.

Start at $\theta=(0,0)$. Every probability is $0.5$ and the cost is $\log2=0.6931$. The errors $h-y$ are $0.5,-0.5,0.5,-0.5$. They add up to zero, so $\partial J/\partial\theta_0=0$. For the slope,

$$
\frac{\partial J}{\partial\theta_1}=\frac{(0.5)(-2)+(-0.5)(-1)+(0.5)(1)+(-0.5)(2)}{4}=-\frac14 .
$$

A step with $\alpha=1$ leads to $\theta_1=0.25$, and the cost falls to $0.6500$. There the slope of the cost is $-0.0965$, and we go on. The minimum is at $\theta_1=0.4196$ with $J=0.6420$. The four probabilities are then $0.302,0.397,0.603,0.698$. The model has learned that studying helps, and it is honest about being unsure.

The second derivative gives a shortcut. At the start $h(1-h)=1/4$ everywhere, so

$$
\frac{\partial^2J}{\partial\theta_1^2}=\frac14\cdot\frac{4+1+1+4}{4}=0.625 .
$$

Dividing the slope of the cost by its curvature suggests the step $0.25/0.625=0.4$, which nearly hits the minimum at once. This is *Newton's method*. Library solvers such as BFGS or L-BFGS build up an estimate of the curvature on the way, and they need no learning rate.

The script below does this example, and compares the result with scikit-learn.

```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # the sigmoid 1 / (1 + exp(-z)), safe for large |z|
from sklearn.linear_model import LogisticRegression

# Four students: hours of study compared with the average, and whether they passed.
hours = np.array([-2.0, -1.0, 1.0, 2.0])
y = np.array([0.0, 1.0, 0.0, 1.0])
X = np.column_stack([np.ones(4), hours])


def cost(theta):
    z = X @ theta
    return np.mean(np.logaddexp(0.0, z) - y * z)  # log(1 + e^z) - y z


def gradient(theta):
    return X.T @ (expit(X @ theta) - y) / len(y)


theta = np.zeros(2)
np.testing.assert_allclose(cost(theta), np.log(2))
np.testing.assert_allclose(gradient(theta), [0.0, -0.25])
print(f"at theta = (0, 0): J = {cost(theta):.4f}, gradient = {gradient(theta)}")

theta = theta - 1.0 * gradient(theta)
print(f"after one step, alpha = 1: theta = {theta}, J = {cost(theta):.4f}")

best = minimize(cost, theta, jac=gradient, method="BFGS", options={"gtol": 1e-9})
print(f"minimum: slope = {best.x[1]:.4f}, J = {best.fun:.4f}")
for h, p in zip(hours, expit(X @ best.x)):
    print(f"  {h:+.0f} h: probability of passing {p:.3f}")

# scikit-learn penalizes large slopes by default. A huge C switches that off.
library = LogisticRegression(C=1e8, tol=1e-10).fit(hours[:, None], y)
np.testing.assert_allclose(library.coef_[0, 0], best.x[1], atol=1e-4)
np.testing.assert_allclose(library.intercept_[0], best.x[0], atol=1e-4)
```

The cost is not computed literally. For a score above about 37, $h$ is rounded to exactly 1, and $\log(1-h)$ fails. Substituting $h=e^z/(1+e^z)$ turns the loss into $\log(1+e^z)-yz$, and NumPy's `logaddexp` evaluates that safely for any score.

## The 100 applicants

These data come with [exercise 2](https://github.com/djeada/Stanford-Machine-Learning/tree/main/src/exercise_2) of the course. The minimum of the cost is $J=0.2035$ at

$$
\theta=(-25.161,\ 0.2062,\ 0.2015).
$$

![The applicants with lines of equal probability, and the progress of gradient descent on raw and standardized scores](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/06_exams.svg)

For the applicant with 45 and 85 the score is $-25.161+0.2062\cdot45+0.2015\cdot85=1.24$, and $g(1.24)=0.776$. The lines $h=0.1$ and $h=0.9$ are parallel to the boundary and show how quickly the model makes up its mind. Of the 100 applicants, 89 are on the correct side. They are the data used for fitting, so expect a little less for new ones.

The right panel is a warning about scaling. On the raw scores, which lie between 30 and 100, $\alpha=0.001$ is about as large as gradient descent tolerates. After 10 000 steps the cost is still $0.585$. If each score is first standardized by subtracting its mean and dividing by its standard deviation, $\alpha=1$ works, and 400 steps reach $0.2036$. Newton's method needs 7 steps on the raw scores.

## A probability is not yet a decision

The threshold $0.5$ is a habit, not a law. Suppose a false alarm costs $c_{FP}$ and a missed case costs $c_{FN}$. If the probability of $y=1$ is $h$, then predicting 1 costs $c_{FP}(1-h)$ on average, and predicting 0 costs $c_{FN}h$. Predicting 1 is the cheaper choice when

$$
h\geq\frac{c_{FP}}{c_{FP}+c_{FN}} .
$$

With equal costs this is $0.5$. If a miss is four times as bad as a false alarm, it is $0.2$. On the applicants the counts are

| threshold | false alarms | misses | cost if a miss counts 4 |
| --: | --: | --: | --: |
| $0.2$ | $8$ | $0$ | $8$ |
| $0.5$ | $6$ | $5$ | $26$ |
| $0.8$ | $3$ | $11$ | $47$ |

Moving the threshold to $t$ just shifts the boundary to the scores $z=\log(t/(1-t))$, for example $1.386$ for $t=0.8$. The model need not be fitted again. The formula relies on calibrated probabilities. If you choose the threshold by trying several, do it on validation data and not on the final test set. How to judge a classifier when one class is rare is discussed in the [note on system design](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/11_machine_learning_system_design.md).

## More than two classes

An iris can be a *setosa*, a *versicolor* or a *virginica*. The *one-vs-all* method (scikit-learn says one-vs-rest) trains one classifier per class. Classifier $k$ treats class $k$ as $y=1$ and everything else as $y=0$. A new flower is given to the class whose classifier reports the largest $h_\theta^{(k)}(x)$.

![Three one-against-the-rest boundaries on iris petals, and the regions where each score is the largest](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/06_one_vs_all.svg)

The picture uses the petals of 150 flowers, with a mild penalty ($\lambda=1$) on the parameters. It holds a surprise. *Versicolor* lies between the other two, and no straight line separates it from the rest. Its own classifier is right for only 90 of the 150 flowers, fewer than the 100 it would get by always saying no. Yet the three together classify 145 correctly. The scores need not be good answers to three separate questions. It is enough that the right one is the largest.

For the same reason the three outputs should not be read as probabilities of the three classes. They need not add up to 1. *Softmax regression* fits all classes jointly and does give probabilities with sum 1. It is what current versions of scikit-learn use for several classes, and it appears again in the [note on neural networks](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/08_neural_networks_representation.md).

## Where it stops working

If a line separates the classes perfectly, there is no best $\theta$. Give the four students the outcomes $0,0,1,1$. With $\theta_1=1$ the cost is $0.220$, with $5$ it is $0.0034$, with $10$ it is $0.00002$. A steeper curve is always better, and the parameters grow until the optimizer gives up. The cure is a small penalty on large parameters.

This is also why libraries add one without being asked. The `LogisticRegression` of scikit-learn has the default `C=1.0`, which corresponds to our $\lambda=1/C=1$. For an unpenalized fit $C$ has to be very large, as in the script. The parameter $C$ is deprecated from version 1.10 on in favour of $\alpha=1/C$; this repository uses version 1.8.

And logistic regression sees only the features it is given. If the classes are arranged like the corners of a square, with equal labels on the diagonals, no line will do. One then needs new features or a model that learns them.

## Questions

**1.** An applicant has 60 points in both exams. What is the probability of admission, and how many points in the second exam would raise it to $0.9$?

<details>
<summary>Answer</summary>

The score is $-25.161+0.2062\cdot60+0.2015\cdot60=-0.70$, and $g(-0.70)=0.332$. For $h=0.9$ the odds are 9, so the score must be $\log9=2.197$. The second exam then has to contribute $2.197+25.161-12.374=14.98$, which is $14.98/0.2015=74.4$ points.

</details>

**2.** Somebody multiplies the fitted $\theta$ for the applicants by 10. What happens to the decision boundary, to the 89 correct answers, and to the cost?

<details>
<summary>Answer</summary>

The boundary $\theta^Tx=0$ and the 89 correct answers stay the same. But all probabilities move towards 0 or 1, and the 11 wrong answers become confident wrong answers. The cost rises from $0.2035$ to $1.03$, worse than the $0.693$ of a coin toss. Accuracy cannot see the difference, the log loss can.

</details>

**3.** Exam scores are reported out of 10 instead of out of 100. How do the fitted parameters and probabilities change? Is the answer still the same with a penalty on $\theta$?

<details>
<summary>Answer</summary>

The features shrink by a factor of 10, so $\theta_1$ and $\theta_2$ grow by 10 and every score $z$ is unchanged. The probabilities are the same. With a penalty the larger parameters become expensive, and the fit does change. Scale the features before you penalize.

</details>

**4.** For one example with $y=0$ the score is $z=5$. Compute the derivative of the loss with respect to $z$ for the log loss and for the squared error $\frac12(h-y)^2$. Which one learns faster from this mistake?

<details>
<summary>Answer</summary>

Here $h=g(5)=0.9933$. The log loss gives $h-y=0.9933$. The squared error gives $(h-y)h(1-h)=0.0066$, which is 150 times smaller. The model is badly wrong, and only the log loss reacts to it.

</details>

## Reference

The outline follows the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The iris measurements are the data set that comes with scikit-learn.
