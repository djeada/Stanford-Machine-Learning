# Dimensionality Reduction with Principal Component Analysis (PCA)

A picture of a face with 32 by 32 pixels is a list of 1024 numbers. Do we need that many to describe a face? If you fill the 1024 pixels with random numbers, you get gray noise, and you could go on for the rest of your life without producing a nose. Faces occupy only a tiny corner of the space of all pictures. There ought to be a shorter description.

*Principal component analysis*, PCA for short, looks for one of a simple kind. It finds a few directions along which the data vary most, and describes every example by its position along these directions. The rest is dropped. We first go from two numbers to one, where everything can be drawn, and then from 1024 to 100.

## From a plane to a line

Here are four examples with two features each: $(5,5)$, $(4,6)$, $(1,3)$ and $(2,2)$. The features rise and fall together, as height and weight do, or a length measured once in centimeters and once in inches. So one number per example might do. We lay a line through the data, replace each point by the nearest point on the line, and store only how far along the line that is.

![Four points projected onto a line, the variance kept for every angle of the line, and the regression line for comparison](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/14_hand.svg)

Which line? The one that moves the points as little as possible. PCA minimizes the mean squared distance between the points and their *projections* on the line, the red segments in the left panel.

The best line passes through the mean of the data. (This is the argument from the note on [clustering](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/13_clustering.md): the mean is the point with the smallest sum of squared distances.) The mean is $\mu=(3,4)$, and subtracting it leaves the centered points

$$
(2,1),\quad(1,2),\quad(-2,-1),\quad(-1,-2).
$$

From here on, $x^{(i)}$ stands for the centered points. We need the direction of the line, a vector $u$ of length 1.

## Small errors and large variance are the same

The projection of $x$ onto the line has the position $z=u^Tx$, a plain number. The point, its projection and the origin form a right triangle, so by Pythagoras

$$
\left\Vert x\right\Vert^2=(u^Tx)^2+\left\Vert x-(u^Tx)u\right\Vert^2 .
$$

The left side does not depend on the line. What the projection gains, the error loses. Averaged over all points, the first term on the right is the variance of $z$, and the second is the mean squared error. The line with the *smallest error* is therefore the line along which the points are *spread out most*. The middle panel shows both while the line is turned through 180 degrees. They always add up to 5.

The variance along $u$ is

$$
\frac1m\sum_{i=1}^m(u^Tx^{(i)})^2=u^T\left(\frac1m\sum_{i=1}^mx^{(i)}(x^{(i)})^T\right)u=u^T\Sigma u .
$$

The matrix $\Sigma$ in the middle is the *covariance matrix*. Its diagonal holds the variances of the features. For our points the squares of the first feature add up to $4+1+4+1=10$, those of the second as well, and the products to $2+2+2+2=8$. Divided by $m=4$ this is

```math
\Sigma=\begin{bmatrix}2.5&2\\2&2.5\end{bmatrix}.
```

## The best direction

A symmetric matrix such as $\Sigma$ has $n$ *eigenvectors* $u^{(1)},\ldots,u^{(n)}$ of length 1 that are perpendicular to each other. Multiplied by $\Sigma$ they only change their length: $\Sigma u^{(j)}=S_ju^{(j)}$. The numbers $S_j$ are the *eigenvalues*, and we sort them so that $S_1$ is the largest.

Any direction can be put together from them, $u=a_1u^{(1)}+\cdots+a_nu^{(n)}$, and since $u$ has length 1, the squares $a_j^2$ add up to 1. Insert this into the variance. All mixed products vanish because the eigenvectors are perpendicular:

$$
u^T\Sigma u=a_1^2S_1+a_2^2S_2+\cdots+a_n^2S_n .
$$

This is a weighted average of the eigenvalues. It cannot exceed the largest one, and it reaches $S_1$ when $u=u^{(1)}$. So the first principal direction is the eigenvector with the largest eigenvalue, and that eigenvalue *is* the variance along it.

For the second direction we ask for the largest variance perpendicular to the first. Then $a_1=0$, and the same argument gives $u^{(2)}$, and so on. The $k$ best directions are the first $k$ eigenvectors.

In the example, the eigenvalues solve $(2.5-S)^2-2^2=0$, so $S_1=4.5$ and $S_2=0.5$. The first direction is $u^{(1)}=(1,1)/\sqrt2$. Check it: $\Sigma(1,1)^T=(4.5,4.5)^T$. It is the diagonal at 45 degrees, where the orange curve has its maximum.

## Compress and rebuild

Put the first $k$ eigenvectors side by side into a matrix $U_{reduce}$ with $n$ rows and $k$ columns. To compress an example, compute

$$
z=U_{reduce}^T(x-\mu),
$$

which gives $k$ numbers, and to rebuild it,

$$
x_{approx}=\mu+U_{reduce}z .
$$

The point $(4,6)$ becomes $z=(1+2)/\sqrt2=2.12$. Back in the plane this is $(3,4)+(1.5,1.5)=(4.5,5.5)$. We have lost $(-0.5,0.5)$, with the squared length $0.5$. The point $(5,5)$ is mapped to the same $z$. Once compressed, the two cannot be told apart.

The mean squared error is $0.5$ here, exactly $S_2$. In general it is the sum of the eigenvalues that were dropped. Of the total variance $4.5+0.5=5$ we have kept $4.5/5=90$ percent.

The script does all of this. The course calculates the eigenvectors with `svd(Sigma)`, the *singular value decomposition*, which for a covariance matrix gives the same directions, already sorted.

```python
import numpy as np
from sklearn.decomposition import PCA

# The four points of the note: two measurements that rise and fall together.
X = np.array([[5.0, 5.0], [4.0, 6.0], [1.0, 3.0], [2.0, 2.0]])

mu = X.mean(axis=0)  # 1. move the center of the data to the origin
centered = X - mu
Sigma = centered.T @ centered / len(X)  # 2. covariance matrix
U, S, _ = np.linalg.svd(Sigma)  # 3. directions, and the variance along each
U_reduce = U[:, :1]  # 4. keep the first k = 1 directions
z = centered @ U_reduce  # 5. one number per point instead of two
X_approx = mu + z @ U_reduce.T  # and back again

print("covariance matrix:", Sigma.tolist())
print("first direction (up to its sign):", np.abs(U_reduce[:, 0]).round(4))
print("variance along the directions:", S, "-> retained", S[0] / S.sum())
print("rebuilt points:\n", X_approx)

error = np.mean(np.sum((X - X_approx) ** 2, axis=1))
print("mean squared error:", round(error, 6), "= the variance we threw away")
np.testing.assert_allclose(S, [4.5, 0.5])
np.testing.assert_allclose(error, S[1])

# scikit-learn centers the data too, but divides by m - 1 instead of m.
library = PCA(n_components=1).fit(X)
print("scikit-learn's variance:", library.explained_variance_, "= 4.5 * 4 / 3")
np.testing.assert_allclose(library.explained_variance_, S[:1] * 4 / 3)
np.testing.assert_allclose(library.explained_variance_ratio_, [0.9])
np.testing.assert_allclose(library.inverse_transform(library.transform(X)), X_approx)
```

Three things can differ between programs. The sign of a direction is arbitrary, since $u$ and $-u$ describe the same line. `PCA` in scikit-learn divides by $m-1$ instead of $m$, which changes the variances but neither the directions nor the percentages. And it does not form $\Sigma$ at all when it can apply the SVD directly to the centered data, which loses fewer digits.

## This is not regression

The right panel of the figure shows both lines. Regression predicts $x_2$ from $x_1$ and measures its errors *vertically*. Its slope is $2/2.5=0.8$. PCA has no target. It treats all features alike, measures perpendicular to the line, and finds the slope 1. If you want to predict something, use regression.

## Faces

Now to the 5000 faces of programming exercise 7. The mean is an average face, $\Sigma$ has 1024 rows and columns, and each eigenvector can itself be drawn as a picture.

![Eight faces, the same faces rebuilt from 100 and from 16 numbers, and the first eight principal directions](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/14_faces.svg)

These pictures are called *eigenfaces*. The first one mostly makes the whole picture brighter or darker, and it alone carries 30 percent of the variance. The second lights the face from one side. Each face is the mean plus a mixture of such patterns, and $z$ holds the recipe.

With 100 numbers instead of 1024 the people are still recognizable, and 93 percent of the variance is kept. With 16 numbers we keep 74 percent, and everybody begins to look like everybody else.

What does it save? The original takes $5000\cdot1024=5.12$ million numbers. The compressed version takes $5000\cdot100$ for the $z$, $100\cdot1024$ for the directions and 1024 for the mean, together $603424$. That is 8.5 times less. The directions have to be stored only once, so the saving grows with the number of faces.

## How many directions?

The usual rule keeps a fixed share of the variance, such as 99 percent. In terms of the eigenvalues, take the smallest $k$ with

$$
\frac{S_1+\cdots+S_k}{S_1+\cdots+S_n}\geq0.99 .
$$

One decomposition gives the answer for every $k$. For the faces, 90 percent need 68 directions, 95 percent need 129, and 99 percent need 332. In scikit-learn, `PCA(0.99)` applies this rule by itself.

![Variance kept against k for the faces, accuracy on digits against k, and digits drawn with two components](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/14_choice.svg)

If the compressed data feed another algorithm, there is a better judge: the result of that algorithm. The middle panel takes 5000 handwritten digits with 400 pixels each, trains on 4000 of them, and counts how many of the other 1000 are read correctly. With 30 directions, which keep only 80 percent of the variance, the method of nearest neighbors already gets 95 percent right, as many as with all 400 pixels. A rule that insists on 99 percent would have asked for 153 directions.

The right panel uses the smallest useful $k$. With two numbers per digit we can *look* at the data. Zeros and ones lie far apart, and the sevens lie between the ones and the rest. The gray points are the other digits, in a hopeless muddle. The two directions carry 19 percent of the variance, so points that overlap here may be well separated in the other 398.

## When PCA misleads

*The units decide.* Record the first feature of our example in a unit ten times smaller, so that its values become ten times larger. The first direction now almost coincides with the first axis and "explains" 99.6 percent of the variance. Nothing about the data has changed. Unless all features share a unit, as pixels do, divide each by its standard deviation first. PCA in scikit-learn centers the data but does not do this for you.

*Much variance is not much use.* PCA never sees the target. Suppose the examples are $(8,19)$, $(8,21)$, $(12,19)$, $(12,21)$, and the label says whether the second feature is above 20. The variances are 4 and 1, so $k=1$ keeps the first feature, 80 percent of the variance, and nothing at all about the label.

For the same reason PCA is a poor cure for overfitting. It does reduce the number of features, but blindly. [Regularization](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/07_regularization.md) also restrains a model, and it takes the target into account. The course's advice is to try the raw data first, and to turn to PCA when memory, speed or a plot demands it.

*Curves are not flat.* Points on a circle are described by one number, the angle. PCA knows only straight directions. The variance is the same along all of them, and dropping either one ruins the circle. Methods such as t-SNE and UMAP, or neural networks called autoencoders, can follow curved shapes, at the price of a result that is harder to interpret.

And finally, $\mu$, the scaling and $U_{reduce}$ are learned from data, like any parameters. Compute them from the training set and apply them unchanged to validation and test examples.

## Questions

**1.** You forget to subtract the mean and take the eigenvectors of $\frac1m\sum x^{(i)}(x^{(i)})^T$ for the four points. What does the first direction show?

<details>
<summary>Answer</summary>

Mostly where the data are, not how they vary. The matrix is $\Sigma+\mu\mu^T$, with the entries $11.5$, $14$ and $18.5$, and its first eigenvector is $(0.62,0.79)$. The direction from the origin to the mean is $(0.6,0.8)$. The larger the mean compared with the spread, the closer the two get.

</details>

**2.** A covariance matrix of three features has the eigenvalues 6, 3 and 1. What is the mean squared error for $k=1$ and for $k=2$? What do you know about the data if the last eigenvalue is 0 instead?

<details>
<summary>Answer</summary>

The errors are $3+1=4$ and $1$, that is 40 and 10 percent of the variance. If the last eigenvalue is 0, the points lie exactly in a plane. One feature can be calculated from the others, and going to $k=2$ and back loses nothing.

</details>

**3.** All ten features are independent and have variance 1. What does PCA achieve?

<details>
<summary>Answer</summary>

Nothing. $\Sigma$ is the identity matrix, every direction has variance 1, and $k$ directions keep $k/10$ of the variance. PCA compresses by exploiting that features vary together. In a real sample the eigenvalues differ a little by chance, and PCA will dutifully report a "first" direction.

</details>

**4.** For a point $x$ we use $z=U_{reduce}^T(x-\mu)$. Why is rebuilding done with $U_{reduce}$ and not with an inverse matrix?

<details>
<summary>Answer</summary>

$U_{reduce}$ is not square, so it has no inverse. But its columns have length 1 and are perpendicular, hence $U_{reduce}^TU_{reduce}=I$. The entries of $z$ are the coordinates along the columns, and $U_{reduce}z$ adds the columns up with these coordinates. The product in the other order, $U_{reduce}U_{reduce}^T$, is not the identity. It is the projection.

</details>

## Reference

The outline follows the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The faces belong to programming exercise 7, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_7/src/main.ipynb), and the digits to exercise 3.
