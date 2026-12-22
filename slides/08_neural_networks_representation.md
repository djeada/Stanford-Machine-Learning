# Neural Networks: Representation

Show a child a handwritten 5 and it says "five". A computer receives 400 numbers, the gray levels of 20 by 20 pixels, and has to come to the same conclusion. Which formula turns these numbers into a digit?

Logistic regression on the raw pixels gets surprisingly far, but it can only add up evidence pixel by pixel. "Dark here *and* light there" is beyond it, unless we supply products of pixels as new features. With an image of 50 by 50 pixels, that is 2500 inputs, there are already 3 126 250 products of two pixels. In colour there are 7500 inputs and 28 million products. Most of them are useless, and we do not know which.

A *neural network* builds its own features. It feeds the outputs of several logistic regressions into another one. In this note we see what such a stack can express, with weights chosen by hand. How the weights are found from data is the topic of the [next note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/09_neural_networks_learning.md).

## One unit

The building block is logistic regression, now called a *unit* or neuron. It takes inputs $x_1,\ldots,x_n$, adds the constant $x_0=1$, forms a weighted sum and applies the sigmoid:

$$
h_\theta(x)=g(\theta_0x_0+\theta_1x_1+\cdots+\theta_nx_n),\qquad g(z)=\frac{1}{1+e^{-z}} .
$$

The parameters are called *weights*, and $\theta_0$, which belongs to the constant input, is the *bias*. In this context $g$ is the *activation function*.

The names come from biology. A nerve cell collects signals through its dendrites, and if the total is strong enough it sends a pulse down its axon to other cells. That is as far as the likeness goes for our purposes. What the network does is defined completely by the formulas.

Let the inputs be 0 or 1. The unit with the weights $-30,20,20$ computes

| $x_1$ | $x_2$ | $z=-30+20x_1+20x_2$ | $g(z)$ |
| --: | --: | --: | --: |
| 0 | 0 | $-30$ | $0.0000$ |
| 0 | 1 | $-10$ | $0.0000$ |
| 1 | 0 | $-10$ | $0.0000$ |
| 1 | 1 | $10$ | $1.0000$ |

This is the logical AND. The large weights only make the answers sharp. The weights $-10,20,20$ give OR, and $10,-20,-20$ give "neither of the two", also called NOR.

![Outputs of three single units over the plane, each with one straight boundary](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/08_one_neuron.svg)

Each unit draws one straight line and is close to 1 on one side of it and close to 0 on the other.

## What one unit cannot do

Now ask for a unit that says 1 when the two inputs are *equal*. This function is called XNOR, and its opposite is the exclusive or, XOR. The points $(0,0)$ and $(1,1)$ should give 1, and $(0,1)$ and $(1,0)$ should give 0.

No weights will do it. Suppose there were some, with the score $z=\theta_0+\theta_1x_1+\theta_2x_2$. The two points that should give 1 require

$$
\theta_0\geq0,\qquad\theta_0+\theta_1+\theta_2\geq0,
$$

and the other two require

$$
\theta_0+\theta_2<0,\qquad\theta_0+\theta_1<0 .
$$

Add the first pair: $2\theta_0+\theta_1+\theta_2\geq0$. Add the second pair: $2\theta_0+\theta_1+\theta_2<0$. Both cannot be true. In the picture, no straight line has the two diagonal corners on one side and the other two on the other side.

## Two layers

But "equal" means "both or neither", and each half of that is a job for one unit. So let one unit compute AND, a second one compute NOR, and a third one take the OR of their answers.

![The network for XNOR with its nine weights](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/08_xnor_network.svg)

The first column is the *input layer*, the last one the *output layer*, and what lies between is a *hidden layer*. Hidden means only that the training data do not tell what its values should be.

| $x_1$ | $x_2$ | AND | NOR | output |
| --: | --: | --: | --: | --: |
| 0 | 0 | $0.000000$ | $0.999955$ | $0.999955$ |
| 0 | 1 | $0.000045$ | $0.000045$ | $0.000045$ |
| 1 | 0 | $0.000045$ | $0.000045$ | $0.000045$ |
| 1 | 1 | $0.999955$ | $0.000000$ | $0.999955$ |

Follow the first row. Both inputs are 0, so the hidden scores are the biases, $-30$ and $10$. The hidden values are $g(-30)\approx10^{-13}$ and $g(10)=0.999955$. The output unit sees the score $-10+20\cdot0+20\cdot0.999955=9.9991$ and returns $0.999955$.

How did a line become possible? The output unit does not look at $x_1$ and $x_2$. It looks at the two hidden values, and in that plane the points lie differently.

![The four points in the input plane, where no line separates them, and in the plane of the hidden values, where one does](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/08_hidden_plane.svg)

The corners $(0,1)$ and $(1,0)$ have landed on the same spot, and one line now cuts it off from the other two. This is the central idea. The hidden layer moves the data to a place where the last layer, an ordinary logistic regression, can finish the job.

## Notation for any network

Number the layers $1,\ldots,L$, starting with the input. Layer $l$ has $s_l$ units, not counting the constant 1. Write $a_i^{(l)}$ for the value, or *activation*, of unit $i$ in layer $l$. The weights from layer $l$ to layer $l+1$ form a matrix $\Theta^{(l)}$, and its entry $\Theta^{(l)}_{ij}$ belongs to the connection *to* unit $i$ *from* unit $j$. The order may seem backwards, but it makes the matrix product come out right.

For three inputs and three hidden units this means

$$
a_1^{(2)}=g\bigl(\Theta^{(1)}_{10}x_0+\Theta^{(1)}_{11}x_1+\Theta^{(1)}_{12}x_2+\Theta^{(1)}_{13}x_3\bigr),
$$

$$
a_2^{(2)}=g\bigl(\Theta^{(1)}_{20}x_0+\Theta^{(1)}_{21}x_1+\Theta^{(1)}_{22}x_2+\Theta^{(1)}_{23}x_3\bigr),
$$

and so on. Each unit has its own row of weights. The whole layer is therefore one product of a matrix and a vector. Set $a^{(1)}=x$ and repeat for $l=1,\ldots,L-1$:

1. Put the constant $a_0^{(l)}=1$ in front of $a^{(l)}$.
2. Compute the scores $z^{(l+1)}=\Theta^{(l)}a^{(l)}$.
3. Compute the activations $a^{(l+1)}=g(z^{(l+1)})$, entry by entry.

The last activation is the answer, $h_\Theta(x)=a^{(L)}$. This is *forward propagation*. For the XNOR network the matrices are

```math
\Theta^{(1)}=\begin{bmatrix}-30&20&20\\10&-20&-20\end{bmatrix},\qquad
\Theta^{(2)}=\begin{bmatrix}-10&20&20\end{bmatrix}.
```

Because of the constant, $\Theta^{(l)}$ has $s_{l+1}$ rows and $s_l+1$ columns. That is a good first check when a program complains about shapes. It also counts the weights: $2\cdot3+1\cdot3=9$ here.

```python
import numpy as np
from scipy.special import expit


def layer(a, Theta):
    """Put a 1 in front of every row of a, multiply by the weights, apply the sigmoid."""
    a = np.column_stack([np.ones(len(a)), a])
    return expit(a @ Theta.T)


X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Theta1 = np.array(
    [
        [-30.0, 20.0, 20.0],  # unit 1: x1 AND x2
        [10.0, -20.0, -20.0],
    ]
)  # unit 2: neither x1 nor x2
Theta2 = np.array([[-10.0, 20.0, 20.0]])  # output: unit 1 OR unit 2

hidden = layer(X, Theta1)
h = layer(hidden, Theta2)[:, 0]

print("x1 x2 |    AND      NOR   |   h(x)")
for x, a, out in zip(X, hidden, h):
    print(f" {x[0]:.0f}  {x[1]:.0f} | {a[0]:.6f} {a[1]:.6f} | {out:.6f}")
np.testing.assert_array_equal(h > 0.5, X[:, 0] == X[:, 1])

# Swapping the hidden units, together with their output weights, changes nothing.
swapped = layer(layer(X, Theta1[::-1]), Theta2[:, [0, 2, 1]])[:, 0]
np.testing.assert_allclose(swapped, h)

# Without the sigmoid in the middle, two layers are only one straight-line score.
score = np.column_stack([np.ones(4), X @ Theta1[:, 1:].T + Theta1[:, 0]]) @ Theta2[0]
np.testing.assert_allclose(score[0] + score[3], score[1] + score[2])
```

The code handles all four examples at once. They are the *rows* of `X`, so the product is written the other way round, `a @ Theta.T`. Most libraries go one step further and store the biases separately from the other weights: scikit-learn and PyTorch keep a matrix without the constant column and a vector of biases. The numbers are the same.

## Why the sigmoid in the middle is needed

What if the hidden units just passed on their scores? Then the output score would be

$$
\Theta^{(2)}_{10}+\sum_i\Theta^{(2)}_{1i}\sum_j\Theta^{(1)}_{ij}x_j,
$$

which is again a constant plus a weighted sum of $x_1$ and $x_2$. A stack of linear layers, however tall, is one linear layer, and XNOR is out of reach. The last lines of the script confirm it. It is the bend in the activation function that makes depth worthwhile.

The sigmoid is not the only choice. The hyperbolic tangent has the same shape between $-1$ and $1$. Most networks today use $\max(0,z)$ in their hidden layers, the *rectified linear unit* or ReLU. It is cheap, and its slope does not fade for large scores, which makes training easier.

## Reading digits

Now back to the handwriting. [Exercise 3](https://github.com/djeada/Stanford-Machine-Learning/tree/main/src/exercise_3) of the course contains 5000 images of digits and a network with 400 inputs, 25 hidden units and 10 output units, one for each digit. The weights are supplied, 10 285 of them:

$$
25\cdot401+10\cdot26=10\ 025+260 .
$$

![Two digit images, the values of the 25 hidden units, and the ten outputs](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/08_digits.svg)

The first image is a 5. Its output unit says $0.908$, while the unit for 3 says $0.303$, and one can see why. The second image is a 1, leaning far to the left. No output is above $0.18$. The largest belongs to 8, so the network answers 8, and it is wrong. But the low value is a warning that a careful program could use to ask a human.

The network reads $97.5$ percent of the 5000 images correctly. These are the images it was trained on, so that number says little about new handwriting. In the next note we train a network ourselves and keep some images aside.

The middle column shows the 25 hidden values. Nobody decided what they should mean. Sometimes a hidden unit turns out to respond to a stroke or a loop. Often it does not, and there is no guarantee that it should.

## Several outputs

With one output unit the network answers a yes-or-no question. With $K$ classes it has $K$ output units, and the target for class $k$ is the vector with 1 at position $k$ and 0 elsewhere, for example $(0,0,1,0)$ for the third of four classes. The prediction is the class with the largest output.

The outputs of the course's network are $K$ separate sigmoids. That suits questions which can have several true answers at once, such as "is there a dog, is there a car". Their sum is not 1. For the image of the 5 it is $1.23$. When exactly one class is right, it is more common today to combine the scores with the *softmax* function,

$$
p_k=\frac{e^{z_k}}{\sum_{j=1}^Ke^{z_j}} .
$$

The scores $1,2,3$ become $0.090,0.245,0.665$, which add up to 1. Three sigmoids would give $0.731,0.881,0.953$. If the scores are large, subtract the largest one first. The result does not change, and nothing overflows.

## How large should a network be?

More units and more layers allow more complicated functions. A single hidden layer with enough sigmoids can approximate any continuous function on a bounded region as closely as desired. This theorem does not say how many units are enough, whether training will find the weights, or how the network behaves for inputs unlike those it was trained on.

Connecting everything to everything is also wasteful for images. A colour image of 50 by 50 pixels, connected to 100 hidden units, needs $7500\cdot100+100=750\ 100$ weights, and what the network learns about the top left corner is of no use in the bottom right. A *convolutional* layer slides the same small patch of weights across the image. With 16 patches of 3 by 3 pixels and 3 colours it has $16\cdot(27+1)=448$ weights. The two layers do not compute the same thing, but the second one has the structure of images built in.

And for many tables with a few dozen meaningful columns, a network has no advantage over logistic regression or decision trees that would pay for the extra effort. Try the simple model first, and you will know what the network has to beat.

## Questions

**1.** The weights of the AND unit need not be so large. What does a unit with $\theta=(-8.3,5.5,5.5)$ return for the four inputs? Is it still an AND?

<details>
<summary>Answer</summary>

The scores are $-8.3,-2.8,-2.8,2.7$, and the outputs are $0.0002,0.057,0.057,0.937$. With the threshold $0.5$ it is an AND. The boundary $x_1+x_2=8.3/5.5=1.51$ is practically the same as before, only the transition is softer. Trained units tend to look like this, because the last bit of sharpness gains almost nothing.

</details>

**2.** Swap the two hidden units of the XNOR network. Which weights must be moved, and what happens to the output? What does this mean for comparing two trained networks with 25 hidden units?

<details>
<summary>Answer</summary>

Exchange the rows of $\Theta^{(1)}$ and the last two entries of $\Theta^{(2)}$. The output is the same for every input. With 25 hidden units there are $25!\approx1.6\cdot10^{25}$ such orderings, all computing the same function. So "the first hidden unit" has no meaning of its own, and two networks can agree on every image while their weights look entirely different. Compare predictions, not weights.

</details>

**3.** A network has 3 inputs, two hidden layers with 5 units each, and 4 outputs. What are the shapes of the weight matrices, and how many weights are there?

<details>
<summary>Answer</summary>

$\Theta^{(1)}$ is $5\times4$, $\Theta^{(2)}$ is $5\times6$ and $\Theta^{(3)}$ is $4\times6$. Together they have $20+30+24=74$ weights.

</details>

**4.** Write XOR as a two-layer network. The simplest way changes only $\Theta^{(2)}$.

<details>
<summary>Answer</summary>

XOR is the opposite of XNOR, and $1-g(z)=g(-z)$. So change the sign of the output weights to $10,-20,-20$, which is a NOR: neither both nor neither. Another way is to use OR and AND in the hidden layer and $-10,20,-40$ for the output, which says "at least one, but not both".

</details>

## Reference

The outline follows the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The digits are a subset of the MNIST collection, distributed with the course exercises. The approximation theorem is due to G. Cybenko, "Approximation by superpositions of a sigmoidal function", *Mathematics of Control, Signals and Systems* 2, 303-314, 1989.
