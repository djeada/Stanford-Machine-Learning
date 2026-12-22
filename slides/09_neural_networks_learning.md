# Neural Networks: Learning

The network from the [previous note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/08_neural_networks_representation.md) reads handwritten digits with 10 285 weights. Somebody had to find them. We know how to improve weights: compute the slope of the cost in every direction and take a step downhill. But where do 10 285 slopes come from?

One could nudge each weight a little up and a little down and watch the cost. That takes 20 570 passes through the data for a single step. *Backpropagation* gets all slopes from one pass forward and one pass backward. It is the chain rule, organized so that nothing is computed twice. We first do it by hand on a network with nine weights, then derive it, and then let it learn.

The notation is that of the previous note. Layer $l$ has $s_l$ units with scores $z^{(l)}$ and activations $a^{(l)}=g(z^{(l)})$, and $z^{(l+1)}=\Theta^{(l)}a^{(l)}$ after the constant $a_0^{(l)}=1$ has been added.

## The cost

There are $m$ training examples. If the network answers a yes-or-no question, it has one output unit and $y$ is 0 or 1. With $K\geq3$ classes it has $K$ output units, and $y$ is a vector with a single 1, at the position of the right class. The cost is the log loss of [logistic regression](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/06_logistic_regression.md), added up over the output units, plus a [penalty](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/07_regularization.md):

$$
J(\Theta)=-\frac1m\sum_{i=1}^m\sum_{k=1}^K\Bigl[y_k^{(i)}\log h_\Theta(x^{(i)})_k+\bigl(1-y_k^{(i)}\bigr)\log\bigl(1-h_\Theta(x^{(i)})_k\bigr)\Bigr]
+\frac{\lambda}{2m}\sum_{l=1}^{L-1}\sum_{i=1}^{s_{l+1}}\sum_{j=1}^{s_l}\bigl(\Theta_{ij}^{(l)}\bigr)^2 .
$$

The last sum runs over all weights except those with $j=0$, the biases. A network that answers $0.5$ on each of ten outputs has the cost $10\log2=6.93$. If a program starts far above that, look for a mistake.

## One example, forward and backward

Take two inputs, two hidden units and one output, with the weights

```math
\Theta^{(1)}=\begin{bmatrix}0&1&-1\\1&-1&0.5\end{bmatrix},\qquad
\Theta^{(2)}=\begin{bmatrix}0&2&-1\end{bmatrix}.
```

There is a single training example, $x=(1,2)$ with $y=1$, and no penalty.

![The small network with its activations written in the units and the errors next to them](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/09_hand_network.svg)

*Forward.* The hidden scores are $z_1^{(2)}=0+1-2=-1$ and $z_2^{(2)}=1-1+1=1$. The sigmoid turns them into $a_1^{(2)}=0.2689$ and $a_2^{(2)}=0.7311$. The output score is $2\cdot0.2689-0.7311=-0.1932$, and the output is $h=0.4519$. It should be 1. The cost is $-\log0.4519=0.7944$.

*Backward.* We ask of each score how the cost would change if that score were raised a little, and call the answer $\delta$. For the output unit we know it from logistic regression, where the derivative was the plain error:

$$
\delta_1^{(3)}=h-y=0.4519-1=-0.5481 .
$$

It is negative, so a higher score would lower the cost.

The first hidden unit influences the cost only through the output. If $z_1^{(2)}$ goes up by a little, $a_1^{(2)}$ goes up by $g'(z_1^{(2)})=0.2689\cdot0.7311=0.1966$ times as much, and the output score by the weight 2 times that. So

$$
\delta_1^{(2)}=(-0.5481)\cdot2\cdot0.1966=-0.2155 .
$$

For the second hidden unit the weight is $-1$ and the slope of the sigmoid happens to be the same:

$$
\delta_2^{(2)}=(-0.5481)\cdot(-1)\cdot0.1966=0.1078 .
$$

*The weights.* A weight acts by multiplying the activation at its start. Raising $\Theta_{ij}^{(l)}$ by $\varepsilon$ raises the score at its end by $\varepsilon a_j^{(l)}$. So its derivative is the $\delta$ at the end times the activation at the start. With $a^{(1)}=(1,1,2)$ and $a^{(2)}=(1,0.2689,0.7311)$ this gives

```math
\frac{\partial J}{\partial\Theta^{(2)}}=-0.5481\begin{bmatrix}1&0.2689&0.7311\end{bmatrix}=\begin{bmatrix}-0.5481&-0.1474&-0.4007\end{bmatrix},
```

```math
\frac{\partial J}{\partial\Theta^{(1)}}=\begin{bmatrix}-0.2155\\0.1078\end{bmatrix}\begin{bmatrix}1&1&2\end{bmatrix}=\begin{bmatrix}-0.2155&-0.2155&-0.4311\\0.1078&0.1078&0.2155\end{bmatrix}.
```

Let us test one entry. With $\Theta_{11}^{(1)}=1.0001$ the cost is $0.7943709$, and with $0.9999$ it is $0.7944140$. The difference divided by $0.0002$ is $-0.2155$, as it should be.

*The step.* Subtract the derivatives from the weights, with $\alpha=1$. The output rises from $0.452$ to $0.806$ and the cost falls from $0.794$ to $0.215$.

## The derivation

Nothing in the example depended on its size. For the general case take one training example, let $J$ be its cost without the penalty, and *define*

$$
\delta_j^{(l)}=\frac{\partial J}{\partial z_j^{(l)}} .
$$

There is one $\delta$ for each unit except the constants. All we need are three applications of the chain rule.

**From $\delta$ to the weights.** The weight $\Theta_{ij}^{(l)}$ enters only the score $z_i^{(l+1)}=\sum_j\Theta_{ij}^{(l)}a_j^{(l)}$, and there it is multiplied by $a_j^{(l)}$. Hence

$$
\frac{\partial J}{\partial\Theta_{ij}^{(l)}}=\frac{\partial J}{\partial z_i^{(l+1)}}\cdot\frac{\partial z_i^{(l+1)}}{\partial\Theta_{ij}^{(l)}}=\delta_i^{(l+1)}a_j^{(l)} .
$$

This includes the biases, for which $a_0^{(l)}=1$.

**The last layer.** The score $z_k^{(L)}$ affects only the output $a_k^{(L)}=g(z_k^{(L)})$, whose share of the cost is $-y_k\log a_k^{(L)}-(1-y_k)\log(1-a_k^{(L)})$. Its derivative with respect to $a_k^{(L)}$ is

$$
-\frac{y_k}{a_k^{(L)}}+\frac{1-y_k}{1-a_k^{(L)}}=\frac{a_k^{(L)}-y_k}{a_k^{(L)}\bigl(1-a_k^{(L)}\bigr)} .
$$

The derivative of the sigmoid is $g'(z)=g(z)(1-g(z))$, which is exactly the denominator. The product is

$$
\delta_k^{(L)}=a_k^{(L)}-y_k .
$$

**From one layer to the layer before.** The score $z_j^{(l)}$ determines $a_j^{(l)}$, and $a_j^{(l)}$ enters *every* score of the next layer. When a quantity acts along several paths, the effects add up:

$$
\delta_j^{(l)}=\sum_{i=1}^{s_{l+1}}\frac{\partial J}{\partial z_i^{(l+1)}}\cdot\frac{\partial z_i^{(l+1)}}{\partial a_j^{(l)}}\cdot\frac{\partial a_j^{(l)}}{\partial z_j^{(l)}}
=\left(\sum_{i=1}^{s_{l+1}}\delta_i^{(l+1)}\Theta_{ij}^{(l)}\right)g'(z_j^{(l)}) .
$$

Forward, the activations flow along row $i$ of $\Theta^{(l)}$. Backward, the errors flow along column $j$. That is a product with the transposed matrix:

$$
\delta^{(l)}=\bigl(\Theta^{(l)}\bigr)^T\delta^{(l+1)}\odot a^{(l)}\odot(1-a^{(l)}),
$$

where $\odot$ multiplies entry by entry, and the bias column of $\Theta^{(l)}$ is left out because nothing flows back into a constant. We start with $\delta^{(L)}$ and work down to $\delta^{(2)}$. There is no $\delta^{(1)}$, since the inputs are given and cannot be changed.

Why is it so cheap? Every weight is used once on the way forward, once on the way back, and once more to form the derivative. The cost of the whole gradient is thus a small multiple of the cost of one prediction, no matter how many weights there are.

## All examples and the penalty

The cost is an average over the examples, so the derivatives are averaged too. In the course's formulation one adds them up in a matrix $\Delta^{(l)}$, which starts at zero. For each example, propagate forward, compute the errors backward, and set

$$
\Delta_{ij}^{(l)}:=\Delta_{ij}^{(l)}+a_j^{(l)}\delta_i^{(l+1)} .
$$

At the end divide by $m$ and add the derivative of the penalty, except for the biases:

$$
\frac{\partial J}{\partial\Theta_{ij}^{(l)}}=\frac1m\Delta_{ij}^{(l)}+\frac\lambda m\Theta_{ij}^{(l)}\quad(j\geq1),
\qquad
\frac{\partial J}{\partial\Theta_{i0}^{(l)}}=\frac1m\Delta_{i0}^{(l)} .
$$

In a program the loop over the examples becomes a matrix product. If each row of a matrix holds one example, then $\Delta^{(l)}=(\delta^{(l+1)})^Ta^{(l)}$. The script follows this layout.

```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def cost_and_gradient(theta, X, y, lam, hidden):
    """J and all its derivatives for one hidden layer and one sigmoid output."""
    m, n = X.shape
    Theta1 = theta[: hidden * (n + 1)].reshape(hidden, n + 1)
    Theta2 = theta[hidden * (n + 1) :]
    # Forward: activations, layer by layer.
    a1 = np.column_stack([np.ones(m), X])
    a2 = np.column_stack([np.ones(m), expit(a1 @ Theta1.T)])
    z3 = a2 @ Theta2
    # Backward: errors, layer by layer.
    delta3 = expit(z3) - y
    delta2 = np.outer(delta3, Theta2[1:]) * a2[:, 1:] * (1 - a2[:, 1:])
    # The penalty skips the bias weights in column 0.
    W1 = Theta1 * (np.arange(n + 1) > 0)
    W2 = Theta2 * (np.arange(hidden + 1) > 0)
    J = np.mean(np.logaddexp(0, z3) - y * z3)
    J += lam / (2 * m) * (np.sum(W1**2) + np.sum(W2**2))
    gradient1 = (delta2.T @ a1 + lam * W1) / m
    gradient2 = (delta3 @ a2 + lam * W2) / m
    return J, np.concatenate([gradient1.ravel(), gradient2])


# The network worked out by hand in the note: x = (1, 2), target 1.
weights = np.array([0, 1, -1, 1, -1, 0.5, 0, 2, -1])
J, gradient = cost_and_gradient(weights, np.array([[1.0, 2.0]]), np.array([1.0]), 0, 2)
print(f"by hand: J = {J:.4f}, gradient =\n{gradient.round(4)}")

# XOR with three hidden units: check the gradient first, then learn the weights.
X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0.0, 1.0, 1.0, 0.0])
problem = (X, y, 0.004, 3)
start = np.random.default_rng(2).normal(size=13)


def slope(shift):
    up, down = (cost_and_gradient(start + s, *problem)[0] for s in (shift, -shift))
    return (up - down) / (2 * shift.max())


numerical = np.array([slope(1e-5 * unit) for unit in np.eye(13)])
exact = cost_and_gradient(start, *problem)[1]
print(f"largest gradient error: {np.abs(exact - numerical).max():.0e}")
np.testing.assert_allclose(exact, numerical, atol=1e-8)

fit = minimize(cost_and_gradient, start, args=problem, jac=True, method="BFGS")
Theta1, Theta2 = fit.x[:9].reshape(3, 3), fit.x[9:]
hidden = expit(np.column_stack([np.ones(4), X]) @ Theta1.T)
h = expit(Theta2[0] + hidden @ Theta2[1:])
print(f"cost {cost_and_gradient(start, *problem)[0]:.3f} -> {fit.fun:.3f}")
print("learned XOR:", h.round(3))
np.testing.assert_array_equal(h > 0.5, y)
```

Note that backpropagation only *computes* the gradient. What to do with it is the business of an optimizer. The script hands it to BFGS. Gradient descent would do as well, only more slowly.

## Check the gradient

A wrong gradient rarely causes an error message. The network just learns a bit worse, and one blames the data. So compare every hand-written gradient with the central difference

$$
\frac{\partial J}{\partial\theta_j}\approx\frac{J(\theta+\varepsilon e_j)-J(\theta-\varepsilon e_j)}{2\varepsilon},
$$

where $\theta$ lists all weights in one long vector and $e_j$ picks one of them.

![Relative difference between backpropagation and central differences for a right and a wrong gradient](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/09_gradient_check.svg)

The green line belongs to the nine weights of our example. The difference shrinks by a factor of 100 whenever $\varepsilon$ shrinks by 10, down to about $10^{-11}$. For still smaller steps it grows again, since two nearly equal numbers are subtracted and only their rounding errors are left. A step near $10^{-5}$ is a good choice in double precision.

The red line contains a popular mistake. The slope of the sigmoid is $a(1-a)$. Whoever has a function for $g'(z)$ and calls it with $a$ instead of $z$ applies the sigmoid twice. The difference then stays at 7% whatever $\varepsilon$ is. That is the signature of a wrong formula.

On the 5000 digits this mistake does not look like one. We trained the network below with 400 steps of gradient descent on 4000 images. With the right gradient it reads about 90 percent of the other 1000 correctly, with the wrong one about 84. Without something to compare to, one would accept the 84.

Check with a small network, a few examples and random weights, and include the penalty. Then switch the check off, because it is as slow as the method we wanted to avoid. And remember what it does not see. It compares the gradient with the cost *as programmed*. If the cost is wrong or the labels are shifted by one, the check passes.

## Start with random weights

For logistic regression we could start with $\theta=0$. Here that fails. If all hidden units have the same weights, they compute the same value, receive the same $\delta$ and change by the same amount. They stay copies of each other, and the 25 hidden units are worth one.

![Training and test cost of the digit network, and gradient descent from random and from equal weights](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/09_digits.svg)

The right panel shows this for the digits. From equal weights, the red curve gets stuck near a cost of 3, while random starting weights lead steadily down. (In exact arithmetic the copies would remain equal for ever. On a computer rounding errors differ slightly, grow, and separate the units after some hundred steps. It is not a method to rely on.)

The random numbers should be small, so that the sigmoids start in their steep middle part. The course draws them uniformly from $-\varepsilon_0$ to $\varepsilon_0$ with

$$
\varepsilon_0=\frac{\sqrt6}{\sqrt{s_l+s_{l+1}}},
$$

which gives $0.12$ for 400 inputs and 25 hidden units. This $\varepsilon_0$ has nothing to do with the step $\varepsilon$ of the gradient check.

## There may be several valleys

The cost of logistic regression is convex. The cost of a network is not, and where we end up depends on where we start. To see how much, we trained a network with two hidden units on XOR from 200 random starts, with $\lambda=0.004$.

![Final costs of 200 runs on XOR, and the outputs of a good and of a poor solution](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/09_xor_starts.svg)

About two thirds of the runs reach the cost $0.156$ and solve the problem. The hidden units have placed two lines with the 1s between them. Most of the others stop at $0.446$. That solution gets one corner of each kind right and shrugs at the other two, with outputs near $0.5$.

So train a small network from several starts and keep the best. Extra hidden units help as well. With three of them, every one of 200 runs solved XOR. For large networks poor valleys are a smaller worry than one might expect. In practice, different starts usually end at similar costs, although with quite different weights.

## Learning to read

Now the real task: 400 inputs, 25 hidden units, 10 outputs. The images come from [exercise 4](https://github.com/djeada/Stanford-Machine-Learning/tree/main/src/exercise_4). We train on 4000 of them with the optimizer L-BFGS and test on the remaining 1000. The left panel of the digit figure shows the costs without the penalty.

| | right on training images | right on test images |
| --- | --: | --: |
| ten logistic regressions, $\lambda=1$ | 95% | 90% |
| network, $\lambda=0$ | 100% | 89% |
| network, $\lambda=1$ | 99.5% | 93% |

With $\lambda=0$ the network learns all training images by heart. Its training cost drops below $0.001$, but the cost on the test images passes a minimum after about 30 iterations and then climbs above 3, because the network makes its mistakes with more and more confidence. A penalty of $\lambda=1$ prevents that. Stopping after 30 iterations, called *early stopping*, would be another way. With 1000 test images the percentages are uncertain by about one point.

The network beats logistic regression, but only when it is regularized. More weights are no advantage in themselves.

## What is done differently today

The algorithm of this note is still at the heart of every deep network, but hardly anyone writes it by hand. Libraries such as PyTorch or JAX record the operations of the forward pass and apply the chain rule to them automatically.

Large data sets are processed in small random portions, and there are optimizers such as Adam that adapt the step for each weight. The [note on large-scale learning](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/17_large_scale_machine_learning.md) covers the first of these. For classes that exclude each other, the softmax output with its own log loss has replaced the $K$ sigmoids. Its $\delta^{(L)}$ is again $a^{(L)}-y$.

In the hidden layers the sigmoid has mostly given way to the ReLU, $\max(0,z)$. The recursion for $\delta$ shows why. Each layer multiplies by $g'(z)\leq1/4$. After ten layers this factor alone is at most $4^{-10}\approx10^{-6}$, and the first layers hardly learn. The slope of the ReLU is 1 wherever the unit is active.

## Questions

**1.** Replace the log loss in the hand example by $\frac12(h-y)^2$. What is $\delta_1^{(3)}$? What would it be for a hopelessly wrong output $h=0.0001$, with either cost?

<details>
<summary>Answer</summary>

Now nothing cancels the slope of the sigmoid, so $\delta_1^{(3)}=(h-y)h(1-h)=-0.5481\cdot0.2477=-0.1358$. For $h=0.0001$ it is about $-0.0001$, while the log loss gives $-0.9999$. With the squared error a very wrong unit learns almost nothing, and all errors further back are scaled down with it.

</details>

**2.** Add a penalty with $\lambda=1$ to the hand example, where $m=1$. What are the derivatives with respect to $\Theta_{10}^{(2)}$, $\Theta_{11}^{(2)}$ and $\Theta_{20}^{(1)}$?

<details>
<summary>Answer</summary>

$\Theta_{10}^{(2)}$ and $\Theta_{20}^{(1)}$ are biases, so their derivatives remain $-0.5481$ and $0.1078$. For $\Theta_{11}^{(2)}=2$ we add $\lambda\Theta/m=2$ and get $-0.1474+2=1.8526$. The sign has changed: the penalty now wants to reduce a weight that the example would like to increase.

</details>

**3.** Suppose $\Theta^{(1)}$ is random but $\Theta^{(2)}$ starts at zero, and there is no penalty. Which weights change in the first step? And in the second?

<details>
<summary>Answer</summary>

With $\Theta^{(2)}=0$ all $\delta^{(2)}$ are zero, so $\Theta^{(1)}$ does not move in the first step. $\Theta^{(2)}$ does, because its derivative $\delta^{(3)}a^{(2)}$ contains the activations, which are not zero and differ from unit to unit. From the second step on both change. Unlike equal weights everywhere, this start is not stuck.

</details>

**4.** A gradient check shows agreement to ten digits with $\lambda=0$. With $\lambda=1$ exactly the bias weights disagree, each by $\Theta_{i0}^{(l)}/m$. What is wrong?

<details>
<summary>Answer</summary>

The gradient and the cost treat the biases differently. The gradient adds $\frac\lambda m\Theta_{i0}^{(l)}$ while the cost does not penalize the biases, or the other way round. The sign of the difference tells which. The check cannot say which of the two you meant. By the convention of the course the biases are free.

</details>

## Reference

The outline follows the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The digits are a subset of the MNIST collection, distributed with its exercises.
