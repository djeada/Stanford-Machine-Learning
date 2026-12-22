# Anomaly Detection

You run 307 servers. For each one you know how long it takes to answer and how much data it delivers. A few of them are probably about to fail, but nobody has told you which, or what a failing server looks like. You cannot train a classifier without examples of the thing you are looking for.

What you do have is plenty of examples of normal behaviour. So describe the normal, and report whatever does not fit. We do this with a probability density $p(x)$ that is high where normal examples are common. A new example is flagged when

$$
p(x)<\varepsilon
$$

for a small threshold $\varepsilon$. The same scheme is used to look for stolen credit cards (unusual amounts, places and hours) and for aircraft engines that run too hot or vibrate too much. The note answers three questions: where $p$ comes from, how to choose $\varepsilon$, and what goes wrong.

## The Gaussian density

For a single feature the usual choice is the Gaussian, or normal, density with mean $\mu$ and variance $\sigma^2$:

$$
p(x;\mu,\sigma^2)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).
$$

It is a bell with its peak at $\mu$. The standard deviation $\sigma$ is its half-width, roughly speaking. The factor in front makes the area under the curve equal to 1, so a wide bell has to be low.

Which $\mu$ and $\sigma^2$ belong to our data $x^{(1)},\ldots,x^{(m)}$? We take those under which the data are most probable. The joint density is a product, and its logarithm is a sum:

$$
\ell(\mu,\sigma^2)=-\frac m2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_{i=1}^{m}\left(x^{(i)}-\mu\right)^2.
$$

At the maximum both derivatives vanish:

$$
\frac{\partial\ell}{\partial\mu}=\frac{1}{\sigma^2}\sum_{i=1}^{m}\left(x^{(i)}-\mu\right)=0,
\qquad
\frac{\partial\ell}{\partial\sigma^2}=-\frac{m}{2\sigma^2}+\frac{1}{2\sigma^4}\sum_{i=1}^{m}\left(x^{(i)}-\mu\right)^2=0.
$$

The first gives the mean, and the second then gives the average squared deviation from it:

$$
\mu=\frac1m\sum_{i=1}^{m}x^{(i)},\qquad \sigma^2=\frac1m\sum_{i=1}^{m}\left(x^{(i)}-\mu\right)^2.
$$

Statistics books often divide by $m-1$ instead, which removes a small bias of the variance. For hundreds of examples it makes no difference.

### Several features

With $n$ features the simplest model fits one Gaussian to each feature and multiplies:

$$
p(x)=\prod_{j=1}^{n}p(x_j;\mu_j,\sigma_j^2).
$$

The product would be exact if the features were independent of each other. We come back to this.

**Example.** Four engines have the features $(1.1,2.2)$, $(1.3,2.1)$, $(1.2,2.3)$ and $(1.1,2.4)$. The means are $\mu_1=1.175$ and $\mu_2=2.25$. The deviations of the first feature are $-0.075,0.125,0.025,-0.075$, so $\sigma_1^2=0.0275/4=0.006875$. In the same way $\sigma_2^2=0.0125$.

For a new engine with $x=(1.2,2.2)$ the first factor is $4.811\cdot e^{-0.0455}=4.597$ and the second $3.568\cdot e^{-0.1}=3.229$. The product is $p(x)=14.84$.

A probability above 1? No, a *density*. It is probability per unit of $x_1$ and per unit of $x_2$, and only its integral over a region is a probability. If the features are measured in other units, $p$ changes, and so does any sensible $\varepsilon$. That is why nobody can tell you a good value of $\varepsilon$ in advance.

## The servers

The data come from programming exercise 8 of the course: the latency in milliseconds and the throughput in Mb/s. The fit gives $\mu=(14.11,15.00)$ and $\sigma^2=(1.83,1.71)$.

![Unlabelled and labelled servers with lines of equal density](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/15_servers.svg)

The curves are lines of equal density, at $10^{-2}$, $10^{-4}$ (orange) and $10^{-8}$. On the left are the servers used for the fit. Six of them lie outside the orange line. On the right is a second set of 307 servers for which somebody has found out the truth: nine of them were faulty.

### Choosing epsilon

This second set is what we need for $\varepsilon$. We never use the labels to fit $p$, only to choose the threshold and to judge the result. Accuracy would be misleading: declaring all servers healthy is right in $298/307=97$ percent of the cases. We use [precision, recall and F1](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/11_machine_learning_system_design.md) with $y=1$ for a faulty server.

At $\varepsilon=10^{-4}$ we flag seven servers, and all seven are faulty. The precision is $1$, the recall $7/9=0.78$, and

$$
F_1=\frac{2\cdot7}{2\cdot7+0+2}=0.875.
$$

![Precision, recall and F1 for the labelled servers against the threshold](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/15_epsilon.svg)

Every $\varepsilon$ in the gray band, from $1.7\cdot10^{-5}$ to $5.0\cdot10^{-4}$, flags the same seven servers. A lower threshold misses more faults and a higher one raises false alarms. To find all nine we would have to go up to $0.077$, close to the peak density of $0.090$, and flag nearly everything.

The two missed servers explain why. They sit at $(14.9,14.9)$ and $(13.6,14.0)$, in the middle of the crowd. Their fault does not show in latency or throughput. No threshold and no better density will find them. We need another feature.

Notice the logarithmic axis. The interesting densities span many powers of ten, and a search in equal steps passes over them. The exercise has a second set with 11 features and tries 1000 equal steps between the smallest and the largest density. This finds $\varepsilon=1.38\cdot10^{-18}$ with $F_1=0.615$, eight hits and eight false alarms. Trying every density that occurs finds $F_1=0.75$ at $\varepsilon=6.4\cdot10^{-21}$, six hits and no false alarm. For the same reason programs work with $\log p(x)$, a sum in place of a product, so that nothing underflows with hundreds of features.

### An honest evaluation

The course uses this example. There are 10 000 good engines and 50 flawed ones. Fit $p$ on 6000 good engines. Choose $\varepsilon$ and the features on 2000 other good engines and 25 flawed ones. Report the result for the last 2000 good and 25 flawed. The flawed engines are too few to learn from, but enough to measure with. Never put the same flawed engines into both sets.

With nine faults, as for our servers, a recall of $0.78$ is itself uncertain. One server more or less changes it by $0.11$. If there are no labels at all, choose $\varepsilon$ from the number of alarms you can afford to check. If the engineers can inspect five machines a day, flag the five with the lowest density.

## Features that suit the bell

The Gaussian is symmetric and rare values are very rare. Many quantities are not like that. Below is the number of different vocabulary words in the emails of programming exercise 6.

![A skewed distribution with a badly fitting Gaussian, and its logarithm with a better one](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/15_log_transform.svg)

The Gaussian on the left puts much of its area at negative numbers of words and nearly none beyond 400, where there are plenty of long emails. The rule "more than three standard deviations above the mean" flags 2.5 percent of the emails instead of the $0.13$ percent that a Gaussian would have there. On the right we replaced $x$ by $\log x$. The fit is not perfect, but the bell now covers the data and no email is that far above the mean. Plot a histogram of every feature, and try $\log x$, $\log(x+c)$ or $\sqrt x$ if it has a long tail.

When a known fault gets an ordinary $p(x)$, like our two servers, look at that single case and ask what is odd about it. A computer stuck in an endless loop has a high CPU load and little network traffic. Each may be normal in itself, so add the ratio of the two as a new feature.

## When the features move together

Six healthy machines have these values of CPU load and memory use (made-up numbers): $(0.5,1.2)$, $(0.6,1.4)$, $(0.8,1.3)$, $(0.7,1.5)$, $(0.9,1.7)$, $(0.6,1.3)$. The busier the machine, the more memory it uses. Now a machine shows $(0.85,1.2)$, a busy CPU with little memory.

![A combination that only the full covariance matrix finds unusual, and the effect of six outliers on the fit](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/15_covariance.svg)

Taken one at a time, both values are within the range we have seen. The CPU load is $1.24$ standard deviations above its mean and the memory $1.22$ below. The product of two Gaussians finds this quite normal, because its lines of equal density are ellipses with axes parallel to the coordinates (dashed). The data are stretched along a diagonal.

The *multivariate Gaussian* handles this. In place of $n$ variances it has a matrix of covariances:

```math
\Sigma=\frac1m\sum_{i=1}^{m}(x^{(i)}-\mu)(x^{(i)}-\mu)^T=\begin{bmatrix}0.01806&0.01667\\0.01667&0.02667\end{bmatrix},\qquad \mu=\begin{bmatrix}0.6833\\1.4\end{bmatrix}.
```

The variances are on the diagonal. The off-diagonal entry is positive because the two features rise together. The density is

$$
p(x;\mu,\Sigma)=\frac{1}{(2\pi)^{n/2}\lvert\Sigma\rvert^{1/2}}\exp\left(-\frac12D^2\right),\qquad D^2=(x-\mu)^T\Sigma^{-1}(x-\mu).
$$

$D$ is called the *Mahalanobis distance*. It measures how far $x$ is from the mean in units of the spread *in that direction*. The factor in front contains the determinant $\lvert\Sigma\rvert$, which is large when the cloud is large.

Let us compute $D^2$ for the odd machine. The determinant is $0.01806\cdot0.02667-0.01667^2=0.0002037$ and the inverse is

```math
\Sigma^{-1}=\begin{bmatrix}130.9&-81.8\\-81.8&88.6\end{bmatrix}.
```

The deviation is $x-\mu=(0.1667,-0.2)$, so

$$
D^2=130.9\cdot0.1667^2+2\cdot81.8\cdot0.1667\cdot0.2+88.6\cdot0.2^2=3.64+5.45+3.55=12.64.
$$

The mixed term is positive because the two deviations have opposite signs, against the trend. With a diagonal $\Sigma$ there is no such term, and $D^2=1.24^2+1.22^2=3.04$. If the sample were large and Gaussian, one machine in a hundred would exceed $D^2=9.21$. The full model flags this machine and the diagonal one does not. A machine at $(0.85,1.6)$, equally far from both means but following the trend, has $D^2=1.73$.

The simple model is the special case in which $\Sigma$ is diagonal: the exponentials multiply to the exponential of a sum, and the determinant is the product of the variances. You can also keep the simple model and add a feature. The ratio of CPU load to memory is $0.49\pm0.07$ for the six machines and $0.71$ for the odd one, $3.3$ standard deviations too high.

### Which of the two?

The full covariance finds unusual combinations by itself. It has $n(n+1)/2$ numbers to estimate, though, which is 5050 for 100 features, and $\Sigma$ has to be inverted. After subtracting the mean, $m$ examples span at most $m-1$ directions, so for $m\leq n$ the matrix is certainly singular. It is also singular if one feature is a copy or a linear combination of others. The course's rule is to use it only for $m\geq10n$. With fewer data use the diagonal model with a few well-chosen ratios, or shrink $\Sigma$ towards a diagonal matrix, for example with `LedoitWolf` in scikit-learn.

## Six outliers bend the fit

We said that $p$ describes the normal servers. But our 307 unlabelled servers were not all normal. The right panel above shows the effect. The gray ellipse is the full Gaussian fitted to all of them, drawn at $D=3$. The orange one was fitted without the six servers that have $p<10^{-4}$.

Six servers in 307, two percent, nearly double both variances, from $0.94$ to $1.83$ and from $0.85$ to $1.71$. They even turn the correlation around, from $+0.36$ in the crowd to $-0.13$. The outliers widen the very yardstick by which they are judged, and with more of them some would hide. This is called *masking*.

So fit on data that are known to be good. If you cannot, fit, remove the most extreme examples, and fit again, or use a robust estimate such as `MinCovDet` in scikit-learn. Do not add newly found anomalies to the training set "to learn from them". They would be learned as normal.

## Anomaly detection or a classifier?

If there are labels, why not train logistic regression? With 20 faults, and each of its own kind, there is nothing to generalize from, and the next fault may look different again. A model of the normal does not care what the fault looks like. It is the right tool when positive examples are few or future ones may be new: rare defects, break-ins, failing machines.

If you have hundreds of positive examples and expect the next ones to resemble them, a classifier will be better, because it learns which deviations matter. Spam is the standard example. Fraud moves from one side to the other as cases are collected.

Keep in mind what $p(x)$ says. It is the density of $x$ among the examples of the fit, and not the probability of a fault. The fastest server in the building is an anomaly too. And if normal behaviour consists of several groups, say web servers and database servers, a single bell puts its peak in the empty space between them. Then fit a mixture of Gaussians, or use a method that makes no assumption about the shape, such as an isolation forest.

## Try it

The script treats the six machines with both models. It compares $D^2$ with the limit $-2\log0.01=9.21$, since for a Gaussian in two dimensions the probability of a larger $D^2$ than $t$ is $e^{-t/2}$.

```python
import numpy as np
from scipy.stats import multivariate_normal

# CPU load and memory use of six healthy machines (made-up numbers).
healthy = np.array(
    [[0.5, 1.2], [0.6, 1.4], [0.8, 1.3], [0.7, 1.5], [0.9, 1.7], [0.6, 1.3]]
)
mu = healthy.mean(axis=0)
centered = healthy - mu
Sigma = centered.T @ centered / len(healthy)  # divide by m, as in the course
diagonal = np.diag(np.diag(Sigma))  # the simpler model: ignore the covariance
print("mu =", mu.round(4), "\nSigma =\n", Sigma.round(5))


def distance2(x, cov):  # squared distance in units of the spread
    return (x - mu) @ np.linalg.solve(cov, x - mu)


def log_density(x, cov):  # logarithms, because a product of densities underflows
    log_det = np.linalg.slogdet(cov)[1]
    return -(len(mu) * np.log(2 * np.pi) + log_det + distance2(x, cov)) / 2


machines = {
    "typical": np.array([0.7, 1.4]),
    "busy CPU, little memory": np.array([0.85, 1.2]),
    "far out in both": np.array([1.5, 0.4]),
}
print(f"{'machine':24s} {'D2 diagonal':>12s} {'D2 full':>9s} {'log p':>9s}")
for name, x in machines.items():
    simple, full = distance2(x, diagonal), distance2(x, Sigma)
    print(f"{name:24s} {simple:12.2f} {full:9.2f} {log_density(x, Sigma):9.2f}")
    expected = multivariate_normal.logpdf(x, mu, Sigma)
    np.testing.assert_allclose(log_density(x, Sigma), expected)

# Flag what lies further out than 99% of a two-dimensional Gaussian would.
limit = -2 * np.log(0.01)
odd = machines["busy CPU, little memory"]
print("limit for D2:", round(limit, 2))
assert distance2(odd, diagonal) < limit < distance2(odd, Sigma)
assert all(distance2(x, Sigma) < limit for x in healthy)
```

## Questions

**1.** The latency is now recorded in seconds instead of milliseconds. What happens to $p(x)$, to a suitable $\varepsilon$, and to the set of flagged servers?

<details>
<summary>Answer</summary>

The standard deviation of the latency becomes 1000 times smaller, so the density becomes 1000 times larger everywhere. The exponent does not change. With $\varepsilon=0.1$ in place of $10^{-4}$ the same servers are flagged. If $\varepsilon$ stays at $10^{-4}$, fewer are.

</details>

**2.** For $\mu=0$ and variances 1 with covariance $0.9$, compute $D^2$ for $(1,1)$ and $(1,-1)$. What would the diagonal model say?

<details>
<summary>Answer</summary>

The determinant is $1-0.81=0.19$, so $D^2=(x_1^2-1.8x_1x_2+x_2^2)/0.19$. This gives $0.2/0.19=1.05$ for $(1,1)$ and $3.8/0.19=20$ for $(1,-1)$. The diagonal model gives 2 for both and cannot tell them apart.

</details>

**3.** You lower $\varepsilon$ from $10^{-4}$ to $10^{-6}$ for the servers and find four of the nine faulty ones, with no false alarm. Compute $F_1$. Was it a good idea?

<details>
<summary>Answer</summary>

$F_1=2\cdot4/(2\cdot4+0+5)=0.615$, against $0.875$ before. The precision was already 1, so there was nothing to win and three faults were lost.

</details>

**4.** A detector looks at 20 independent features of a healthy machine and raises an alarm if any of them is more than three standard deviations from its mean, which happens with probability $0.0027$ for each. How often does a healthy machine cause an alarm? What does this mean for 1000 machines?

<details>
<summary>Answer</summary>

The probability is $1-0.9973^{20}=0.053$. Among 1000 healthy machines there will be about 53 alarms at every check. The threshold has to become stricter as features are added. A single threshold on $p(x)$, chosen on labelled data that contain enough healthy machines, takes care of this.

</details>

## Reference

These notes follow Andrew Ng's course [Machine Learning](https://www.coursera.org/learn/machine-learning), offered by Stanford University on Coursera. The server data are those of programming exercise 8, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_8/src/main.ipynb).
