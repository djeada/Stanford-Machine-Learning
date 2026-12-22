# Support Vector Machines

Two groups of points lie on a sheet of paper, and you are to separate them with a straight line. If there is a gap between the groups, there are infinitely many ways to do it. Some lines brush past the outermost points of one group. If those points had been measured a little differently, they would be on the wrong side. Most people would draw the line through the middle of the gap, and a *support vector machine* (SVM) does the same. It looks for the widest empty street between the two classes and drives along its centre.

We arrive there by a small change to logistic regression, and work out the street by hand for three points. Then we replace the straight line by curves, using a measure of similarity called a kernel.

## A cost that stops at zero

[Logistic regression](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/06_logistic_regression.md) computes $z=\theta^Tx$ and from it the probability $h_\theta(x)=1/(1+e^{-z})$. For an example with $y=1$ the cost is

$$
-\log h_\theta(x)=\log(1+e^{-z}).
$$

It becomes small for large $z$ but never zero, so even an example that is far on the right side keeps pulling at $\theta$ a little. The SVM uses a cost with a corner instead:

$$
\mathrm{cost}_1(z)=\max(0,1-z)\quad\text{for }y=1,\qquad \mathrm{cost}_0(z)=\max(0,1+z)\quad\text{for }y=0.
$$

![Logistic cost and hinge cost of an example with y = 1](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/12_loss.svg)

| $z$ | $-2$ | $0$ | $0.5$ | $1$ | $2$ |
| --- | --: | --: | --: | --: | --: |
| logistic | $2.127$ | $0.693$ | $0.474$ | $0.313$ | $0.127$ |
| hinge | $3$ | $1$ | $0.5$ | $0$ | $0$ |

This is the *hinge loss*, named after its shape. The example is classified correctly as soon as $z\geq0$, but the cost is zero only from $z=1$ on. The SVM asks for a safety margin. Beyond it, the example has no influence at all. Neither function counts mistakes, as the gray line does. They grow with the distance to the wrong side, and that makes the sum convex and easy to minimize.

Added up over the training set and with a penalty for large parameters, the SVM minimizes

$$
J(\theta)=C\sum_{i=1}^{m}\left[y^{(i)}\mathrm{cost}_1(\theta^Tx^{(i)})+(1-y^{(i)})\mathrm{cost}_0(\theta^Tx^{(i)})\right]+\frac12\sum_{j=1}^{n}\theta_j^2.
$$

Regularized logistic regression is written as $A+\lambda B$, where $A$ is the cost of the examples and $B$ the penalty. The SVM is written as $CA+B$. Dividing by $\lambda$ turns one form into the other, so $C$ plays the role of $1/\lambda$: a large $C$ means little regularization. The course also divides by $m$ in logistic regression and not here, which does not move the minimum. As always, $\theta_0$ is not penalized.

The prediction is 1 if $\theta^Tx\geq0$ and 0 otherwise. The value $\theta^Tx$ is a score and not a probability.

## Why this gives the widest street

Suppose that $C$ is huge and the classes can be separated. Then every bit of hinge loss is so expensive that the solution has none. What remains is to

```math
\text{minimize}\quad\frac12\sum_{j=1}^{n}\theta_j^2\quad\text{subject to}\quad
\begin{cases}\theta^Tx^{(i)}\geq 1 & \text{if } y^{(i)}=1,\\ \theta^Tx^{(i)}\leq -1 & \text{if } y^{(i)}=0.\end{cases}
```

What does a small $\theta$ have to do with a wide street? Let $w=(\theta_1,\ldots,\theta_n)$ be the parameters without $\theta_0$. The boundary is the set of points with $w^Tx+\theta_0=0$, and $w$ is perpendicular to it. Start at a point of the boundary and walk the distance $d$ in the direction of $w$, that is, add $d\thinspace w/\Vert w\Vert$. The score changes by $d\thinspace w^Tw/\Vert w\Vert=d\Vert w\Vert$. So

$$
\text{score}=d\thinspace\Vert w\Vert,\qquad d=\frac{w^Tx+\theta_0}{\Vert w\Vert}.
$$

The edges of the street are where the score is $1$ and $-1$. They lie at the distance $1/\Vert w\Vert$ on either side of the boundary, and the street has the width $2/\Vert w\Vert$. Making $w$ small makes the street wide, and the constraints keep all examples off it.

In the course the same argument appears with $\theta_0=0$. There $\theta^Tx^{(i)}=p^{(i)}\Vert\theta\Vert$, where $p^{(i)}$ is the length of the projection of $x^{(i)}$ onto $\theta$. If the projections are short, $\Vert\theta\Vert$ has to be long to reach 1.

### Three points

Take two examples with $y=0$ at $(1,0)$ and $(0,1)$, and one with $y=1$ at $(2,2)$.

![A narrow and the widest street between three points](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/12_margin.svg)

On the left the boundary is $x_1=1.5$. With $w=(2,0)$ and $\theta_0=-3$ the scores are $-1$, $-3$ and $1$, so all constraints hold. The width of the street is $2/2=1$.

For the widest street, note that the problem does not change when $x_1$ and $x_2$ are swapped, so we try $w=(a,a)$. The street is widest when all three points touch its edges:

$$
a+\theta_0=-1,\qquad 4a+\theta_0=1.
$$

Subtracting gives $a=2/3$ and then $\theta_0=-5/3$. The length is $\Vert w\Vert=\frac23\sqrt2=0.943$ and the width $2/0.943=2.12$. This is the distance from $(2,2)$ to the midpoint $(0.5,0.5)$ of the two others. That midpoint lies on their side of every street that separates the classes, and no street is wider than the distance between two points on its opposite sides. So our guess was the optimum.

## Support vectors

For general data nobody guesses. But the condition for a minimum tells us what the solution looks like. It is convenient to write $s^{(i)}=1$ for $y^{(i)}=1$ and $s^{(i)}=-1$ for $y^{(i)}=0$. Then both costs are $\max(0,1-s^{(i)}z^{(i)})$. Where the hinge is sloped, its derivative with respect to $w$ is $-s^{(i)}x^{(i)}$. Where it is flat, the derivative is zero, and in the corner it can be anything in between. Setting the derivative of $J$ to zero gives

$$
w=\sum_{i=1}^{m}\alpha_is^{(i)}x^{(i)},\qquad 0\leq\alpha_i\leq C,\qquad \sum_{i=1}^{m}\alpha_is^{(i)}=0,
$$

where the last equation comes from the derivative with respect to $\theta_0$. The number $\alpha_i$ depends on where the example lies:

- outside the street, $\alpha_i=0$ and the example plays no part,
- exactly on the edge, $\alpha_i$ is between $0$ and $C$,
- inside the street or on the wrong side, $\alpha_i=C$.

The examples with $\alpha_i>0$ are the *support vectors*. They carry the solution, and all others could be deleted without moving the line. For the three points, $\alpha=\frac49$ for $(2,2)$ and $\frac29$ for each of the others. Check: $\frac49(2,2)-\frac29(1,0)-\frac29(0,1)=(\frac23,\frac23)$, and $\frac49-\frac29-\frac29=0$.

Since no $\alpha_i$ exceeds $\frac49$, any $C\geq\frac49$ gives the same street. The parameter $C$ is a cap on the influence of a single example.

## What C does with an outlier

Real classes have stragglers. The data set below, from programming exercise 6, has a cross far to the left, close to the other class.

![Decision boundary and street for C = 0.1, 1 and 100 on data with one outlier](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/12_c.svg)

With $C=100$ the SVM insists on classifying every point. It succeeds by tilting the boundary into an odd position, with a street of width $0.14$. With $C=1$ it accepts one mistake and keeps a street of width $0.78$ in the place where we would have drawn it. With $C=0.1$ the street is $1.58$ wide and has many points on it, all of which are support vectors (circled).

A large $C$ therefore tends towards high variance and a small $C$ towards high bias. If the classes overlap, no value of $C$ separates them. It only sets the price of the violations. Choose $C$ with a [validation set](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/10_applying_machine_learning_advice.md), in steps of about a factor of three.

## Curved boundaries

If one class surrounds the other, no line will do. We could add products and powers of the features, but with many features there are far too many of them. Here is another idea. Pick a few points $l^{(1)},l^{(2)},\ldots$, called *landmarks*, and describe an example by how similar it is to each of them:

$$
f_k=\exp\left(-\frac{\Vert x-l^{(k)}\Vert^2}{2\sigma^2}\right).
$$

This *Gaussian kernel* is 1 at the landmark and drops to zero far away. The parameter $\sigma$ sets what "far" means: at the distance $\sigma$ the similarity is $e^{-1/2}=0.61$, at $3\sigma$ it is $0.011$.

Take three landmarks at $(1,3)$, $(4,2.6)$ and $(2.5,0.7)$, $\sigma=1$, and the parameters $\theta=(-0.5,1,1,0)$. We predict 1 if $-0.5+f_1+f_2\geq0$.

![Similarity to one landmark, and the curved region in which the example predicts 1](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/12_landmarks.svg)

Point A at $(1.4,2.8)$ has the squared distance $0.4^2+0.2^2=0.2$ from the first landmark, so $f_1=e^{-0.1}=0.905$. From the second it is $6.8$, so $f_2=0.033$. The score is $0.438$ and the prediction 1. Point B at $(2.5,1)$ has $f_1=0.044$ and $f_2=0.090$. It is close to the third landmark, but $\theta_3=0$. The score is $-0.366$ and the prediction 0. A linear rule in $f$ has become a curved region in $x$.

Where do the landmarks come from? The SVM puts one on *every training example*, which gives $m$ features. That sounds extravagant, but most of them will end up with $\alpha_i=0$.

### The kernel trick

Insert $w=\sum\alpha_is^{(i)}x^{(i)}$ into the score:

$$
w^Tx+\theta_0=\sum_{i=1}^{m}\alpha_is^{(i)}\left(x^{(i)}\right)^Tx+\theta_0.
$$

The examples enter only through inner products, and this is true for the training problem as well. So if we want to work with new features $\phi(x)$, we never need $\phi$ itself. We need only the number $K(x,x')=\phi(x)^T\phi(x')$.

For example, let $K(x,x')=(x^Tx')^2$ in two dimensions. Multiplying out shows that it belongs to $\phi(x)=(x_1^2,\sqrt2\thinspace x_1x_2,x_2^2)$. For $x=(1,2)$ and $x'=(3,1)$ the kernel gives $5^2=25$. The long way is $\phi(x)=(1,2\sqrt2,4)$, $\phi(x')=(9,3\sqrt2,1)$ and $9+12+4=25$. In 1000 dimensions $\phi$ would have about half a million entries, and the kernel still costs a single inner product.

The Gaussian kernel belongs to infinitely many features, and we compute with them all the same. Not every measure of similarity is an inner product of some $\phi$. The condition is that the matrix of all $K(x^{(i)},x^{(j)})$ has no negative eigenvalue, whichever points we take (Mercer's condition). Only then is the training problem convex, with no bad local minima.

This also shows a subtle difference to the landmark picture. Computing the features $f_k$ and then training an ordinary linear SVM on them penalizes $\sum\theta_k^2$. The kernel SVM penalizes $\Vert w\Vert^2$ in the space of $\phi$, which equals $\sum_i\sum_j\alpha_i\alpha_js^{(i)}s^{(j)}K(x^{(i)},x^{(j)})$. The two give similar boundaries and not the same one.

### Four corners by hand

The smallest problem that defeats every line is XOR. The corners $(0,1)$ and $(1,0)$ of the unit square have $s=1$, and $(0,0)$ and $(1,1)$ have $s=-1$. Use a Gaussian kernel with $\sigma=0.5$, so that $K=e^{-2d^2}$ for two points at the distance $d$. Neighbouring corners have $K=e^{-2}=0.135$ and opposite ones $K=e^{-4}=0.018$.

By symmetry all $\alpha_i$ are equal and $\theta_0=0$. The score at $(0,1)$ has a contribution from the corner itself, one from the opposite corner in the same class, and two from the neighbours in the other class. We want it to be 1:

$$
\alpha\left(1+e^{-4}-2e^{-2}\right)=\alpha\left(1-e^{-2}\right)^2=1\quad\Rightarrow\quad\alpha=1.3375.
$$

All four corners now have the score $1$ or $-1$ as they should. In the centre of the square everything cancels and the score is $0$.

## Choosing sigma

The next data set comes with 211 training and 200 validation examples. We keep $C=1$ and change $\sigma$.

![Decision regions of an SVM with a Gaussian kernel for three values of sigma](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/12_sigma.svg)

With $\sigma=0.03$ each example rules only its immediate surroundings. The SVM draws islands around single points, gets one training example wrong, and errs on 9.5 percent of the validation set. With $\sigma=1$ the similarity hardly changes across the picture and the boundary is almost straight. With $\sigma=0.1$ the validation error is $3.5$ percent. The training error, at $5.2$ percent, is far from the smallest, and it would have led us to the islands.

A small $\sigma$ gives high variance and a large one high bias. Since $C$ also controls this, the two must be searched together on a grid. Look at the middle picture once more: the region at the bottom left, where there are no examples, is assigned to the crosses. Far from all data the similarities vanish and only $\theta_0$ is left, so the answer there means nothing.

## In practice

Scale the features first. The Gaussian kernel adds up squared differences, and if one feature is the area of a house in square feet and another the number of bedrooms, the bedrooms vanish. Learn the scaling from the training part only.

Scikit-learn's `SVC` takes $C$ as defined here. `LogisticRegression` has used the same letter with the same meaning, but from version 1.10 on it asks for `alpha`, which is $1/C$. Instead of $\sigma$ it asks for `gamma`, with $\gamma=1/(2\sigma^2)$, so a large `gamma` is a narrow kernel. There is no kernel called "none": ask for `kernel="linear"`, or use `LinearSVC`, which is faster for many examples and squares the hinge loss by default. With $K$ classes, `SVC` trains one SVM for every pair of classes and lets them vote, while `LinearSVC` trains one per class against the rest, as in the course.

Which method when? The course gives rough numbers for $n$ features and $m$ examples. If $n$ is large compared with $m$, say 10 000 words and 1000 emails, use a linear SVM or logistic regression, because there are too few data for anything more curved. If $n$ is at most about 1000 and $m$ between 10 and 10 000, try the Gaussian kernel. If $m$ is much larger, training a kernel SVM becomes slow, since its cost grows at least with the square of $m$. Then create better features and return to a linear method. Logistic regression and the linear SVM usually give much the same result.

Large neural networks and, for tables of mixed data, boosted decision trees have since taken over many tasks for which the course would have used a kernel. The SVM remains a good choice for some hundreds or thousands of examples with sensible distances between them. It has two parameters to choose, and because there are no local minima the result does not depend on a random start.

When you need probabilities, prefer logistic regression, or fit a calibration on top of the scores with `CalibratedClassifierCV`.

## Try it

The script confirms both hand calculations.

```python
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
```

## Questions

**1.** In the example with three points we add a fourth at $(5,1)$ with $y=1$. How does the boundary change? What if it is at $(1.5,1.5)$, also with $y=1$?

<details>
<summary>Answer</summary>

The score of $(5,1)$ is $\frac23\cdot6-\frac53=2.33$. That is beyond the edge at 1, so its hinge loss is zero, its $\alpha$ is zero, and nothing changes. Logistic regression would shift a little.

The point $(1.5,1.5)$ has the score $\frac23\cdot3-\frac53=0.33$. It is on the right side but inside the street. With a large $C$ the street has to shrink: $a+\theta_0=-1$ and $3a+\theta_0=1$ give $a=1$, $\theta_0=-2$ and a width of $2/\sqrt2=1.41$.

</details>

**2.** All features are multiplied by 100. What has to happen to $\sigma$ so that the Gaussian kernel gives the same values? What happens to a linear SVM with a fixed $C$?

<details>
<summary>Answer</summary>

All distances grow by 100, so $\sigma$ must too, and `gamma` shrinks by a factor of $10^4$.

In the linear SVM the same scores need parameters that are 100 times smaller. The penalty is then $10^4$ times smaller, and the examples count relatively more. The same solution would need a $C$ that is $10^4$ times smaller. A value of $C$ means nothing without the scale of the features.

</details>

**3.** After training with a Gaussian kernel, 206 of 211 examples are support vectors. Is that good or bad?

<details>
<summary>Answer</summary>

It is a warning. This is the case $\sigma=0.03$ above. Each example knows only about itself, so nearly all are needed, and the model has more or less stored the training set. With $\sigma=0.1$ there are 98. A small $C$ can also produce many support vectors, because the street becomes wide. In that case the cause is too little freedom, so look at the training and validation errors before changing anything.

</details>

**4.** Your SVM with a Gaussian kernel has a training error of 1 percent and a validation error of 15 percent. Which way do you move $C$ and $\sigma$?

<details>
<summary>Answer</summary>

This is high variance. Decrease $C$, so that single examples have less influence, or increase $\sigma$, so that the score varies more slowly. More training examples would help as well.

</details>

## Reference

These notes follow Andrew Ng's course [Machine Learning](https://www.coursera.org/learn/machine-learning), offered by Stanford University on Coursera. The two real data sets are those of programming exercise 6, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_6/src/main.ipynb).
