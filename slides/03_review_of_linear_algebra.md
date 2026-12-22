# Linear Algebra Review

You have the sizes of four houses and three competing formulas for the price. That makes twelve predictions. You could write a loop within a loop, or you could write a single multiplication of two tables. The second way is shorter, a computer does it faster, and, more importantly, it lets us think about all houses at once.

This note collects the parts of linear algebra that the course needs. Two ideas carry most of the weight. A matrix is a table that *acts* on vectors, and fitting a line means dropping a perpendicular onto a plane. If you know the rules of matrix multiplication, skip to the section "The Best Fit Is a Perpendicular".

## Matrices and Vectors

A *matrix* is a rectangular table of numbers. Its size is given as rows by columns, in this order. Here is one with four rows and two columns, a $4\times2$ matrix:

```math
X=\begin{bmatrix}1&2104\\1&1416\\1&1534\\1&852\end{bmatrix}
```

Each row describes one house. The second column holds the sizes in square feet, and the use of the column of ones will soon be clear. The entry in row $i$ and column $j$ is written $X_{ij}$, so $X_{32}=1534$. Mathematicians count from 1. Python counts from 0 and calls the same entry `X[2, 1]`.

A *vector* is a matrix with a single column. Matrices usually get capital letters and vectors small ones. A vector with $n$ entries is a point in $n$-dimensional space, or the arrow from the origin to this point, whichever picture helps.

Two matrices of the same size are added entry by entry, and a matrix is multiplied by a number by multiplying every entry. Both do what one expects:

```math
\begin{bmatrix}1&0\\2&5\end{bmatrix}+3\begin{bmatrix}4&1\\0&2\end{bmatrix}
=\begin{bmatrix}13&3\\2&11\end{bmatrix}
```

## Matrix Times Vector

The formula "price $=-40+0.25\cdot$ size" (in thousands of dollars) has two parameters. Put them into a vector $\theta$ and multiply:

```math
X\theta=\begin{bmatrix}1&2104\\1&1416\\1&1534\\1&852\end{bmatrix}
\begin{bmatrix}-40\\0.25\end{bmatrix}
=\begin{bmatrix}486\\314\\343.5\\173\end{bmatrix}
```

Each row of $X$ is laid along $\theta$, matching entries are multiplied, and the products are added. The first row gives $1\cdot(-40)+2104\cdot0.25=486$. The column of ones is there to pick up the constant. This only works if a row of the matrix is as long as the vector.

The same product can be read by columns. The result is $-40$ times the first column of $X$ plus $0.25$ times the second. So $X\theta$ is a *combination of the columns of* $X$, with the entries of $\theta$ as amounts. The row view is good for computing. The column view explains regression, as we will see.

## Matrix Times Matrix

Now try three formulas at once. Give each its own column of parameters, and multiply $X$ by each column in turn:

![Four houses times three rules gives twelve prices](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/03_matrix_product.svg)

The entry in row $i$ and column $k$ of a product $AB$ is row $i$ of $A$ times column $k$ of $B$,

$$
(AB)_{ik}=\sum_jA_{ij}B_{jk}.
$$

The row of $A$ and the column of $B$ must have the same length. An $m\times n$ matrix times an $n\times p$ matrix is an $m\times p$ matrix. The inner sizes have to agree and then disappear. Checking this is the fastest way to find mistakes in a formula.

## Order Matters

For numbers $3\cdot5=5\cdot3$. For matrices the order is part of the meaning. Often the other product does not even exist, as with the $4\times2$ and $2\times3$ matrices above. But even for square matrices the results usually differ. Take

```math
A=\begin{bmatrix}0&-1\\1&0\end{bmatrix},\qquad
B=\begin{bmatrix}2&0\\0&1\end{bmatrix},\qquad
AB=\begin{bmatrix}0&-1\\2&0\end{bmatrix},\qquad
BA=\begin{bmatrix}0&-2\\1&0\end{bmatrix}.
```

As actions on the plane, $A$ turns every arrow by a quarter turn to the left, and $B$ doubles its first coordinate. In $ABv=A(Bv)$ the matrix next to the vector acts first.

![A flag stretched then turned, and turned then stretched](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/03_order_matters.svg)

Stretching sideways and then turning makes the flag tall. Turning first and then stretching makes it long. Socks and shoes obey the same law.

What does survive is the freedom to place brackets: $(AB)C=A(BC)$. The result is the same, but the work may not be. If $A$ and $B$ are $1000\times1000$ and $v$ is a vector, $(AB)v$ takes about a billion multiplications and $A(Bv)$ takes two million. Multiply towards the vector.

## Transpose

The *transpose* $A^\top$ is the table read sideways: the rows become the columns, so $B=A^\top$ has the entries $B_{ij}=A_{ji}$. An $m\times n$ matrix becomes an $n\times m$ matrix. For two vectors of the same length, $u^\top v=u_1v_1+\cdots+u_nv_n$ is a single number, the *inner product*. It is zero exactly when the arrows are perpendicular, and $v^\top v=\Vert v\Vert^2$ is the squared length.

For a product, $(AB)^\top=B^\top A^\top$. The order is reversed, and the sizes show that it has to be: if $AB$ is $(m\times n)(n\times p)$, then only $(p\times n)(n\times m)$ fits together.

The product $X^\top X$ will appear in every note on regression. Its entries are the inner products of the columns of $X$ with each other. It is always square and symmetric, whatever the shape of $X$.

## Identity and Inverse

The *identity matrix* $I$ has ones on the diagonal and zeros elsewhere. It plays the part of the number 1: $AI=A$ and $IA=A$. If $A$ is not square, the two identities have different sizes.

The *inverse* of a square matrix $A$ is a matrix $A^{-1}$ that undoes it, $A^{-1}A=AA^{-1}=I$. For the $2\times2$ case there is a formula:

```math
\begin{bmatrix}a&b\\c&d\end{bmatrix}^{-1}
=\frac1{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}
```

The number $ad-bc$ is the *determinant*. If it is zero there is no inverse, and the matrix is called *singular*. Zero is the only number without an inverse, but there are many singular matrices besides the zero matrix. A singular matrix flattens some direction to nothing, and what has been flattened cannot be restored.

As an example, solve $3\theta_0+6\theta_1=5$ and $6\theta_0+14\theta_1=11$. The determinant is $3\cdot14-6\cdot6=6$, and

```math
\begin{bmatrix}\theta_0\\\theta_1\end{bmatrix}
=\frac16\begin{bmatrix}14&-6\\-6&3\end{bmatrix}\begin{bmatrix}5\\11\end{bmatrix}
=\frac16\begin{bmatrix}4\\3\end{bmatrix}
=\begin{bmatrix}2/3\\1/2\end{bmatrix}.
```

These two numbers are the best line through the three houses of the [previous note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/02_linear_regression.md). The next section explains where the equations come from.

## The Best Fit Is a Perpendicular

The three houses had the sizes $1,2,3$ and the prices $1,2,2$. A line that passes through all of them would satisfy

```math
X\theta=y,\qquad
X=\begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\qquad
y=\begin{bmatrix}1\\2\\2\end{bmatrix}.
```

That is three equations for two unknowns, and they contradict each other. Recall the column view. Whatever $\theta$ we choose, $X\theta$ is a combination of the two columns $(1,1,1)$ and $(1,2,3)$. All such combinations fill a plane in the three-dimensional space with one axis per house. The vector $y$ does not lie in this plane, so it cannot be reached.

The best we can do is to go to the point of the plane that is closest to $y$. The squared distance is $\Vert X\theta-y\Vert^2$, the sum of the squared errors, so this is the same "best" as before.

![The vector y, its projection onto the plane of the columns, and the perpendicular residual](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/03_projection.svg)

The closest point is found by dropping a perpendicular. The *residual* $r=y-X\theta$ must be perpendicular to the plane, and for this it is enough that it is perpendicular to both columns. The inner products of the columns with $r$ are the entries of $X^\top r$, so the condition is $X^\top(y-X\theta)=0$, or

$$
X^\top X\theta=X^\top y.
$$

These are the *normal equations*, "normal" in the old sense of perpendicular. For our houses

```math
X^\top X=\begin{bmatrix}3&6\\6&14\end{bmatrix},\qquad
X^\top y=\begin{bmatrix}5\\11\end{bmatrix},
```

the system we have just solved. With $\theta=(\frac23,\frac12)$ the residual is $(-\frac16,\frac13,-\frac16)$. Test it. Against the ones, $-\frac16+\frac13-\frac16=0$. Against the sizes, $-\frac16+\frac23-\frac12=0$. The first zero says that the errors add up to nothing, the second that they have no linear trend left in them. If there were a trend, the line could still be improved.

## When There Is No Single Answer

Suppose somebody adds the size a second time, as a third column. The table looks richer, but the plane is the same as before, because the new column already lies in it. The number of truly different columns is the *rank*. Here it is 2, although there are 3 columns.

The closest point in the plane is still unique, and so are the predictions. The parameters are not. The slope $\frac12$ can be shared between the two copies as $\frac14+\frac14$, or as $\frac12+0$, or as $10\frac14-9\frac34$. The matrix $X^\top X$ is singular, and no inverse exists. A solver such as `numpy.linalg.lstsq` returns the shortest of all solutions, $(\frac23,\frac14,\frac14)$. That is a convention and says nothing about houses. Collecting more houses does not help as long as the two columns stay equal.

### Nearly Singular

Exact copies are rare. Near copies, such as the size in square feet and the size in rounded square metres, are common, and here the arithmetic works but the answer trembles. Compare two pairs of equations, both with the solution $(1,1)$:

```math
\begin{aligned}x_1+x_2&=2\\x_1-x_2&=0\end{aligned}
\qquad\text{and}\qquad
\begin{aligned}x_1+x_2&=2\\x_1+1.01x_2&=2.01\end{aligned}
```

Add $0.01$ to the right side of each second equation. The first solution moves to $(1.005,0.995)$. The second jumps to $(0,2)$.

![A small shift moves the crossing of clearly crossing lines a little and of nearly parallel lines a lot](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/03_sensitivity.svg)

Each equation is a line, and the solution is where they cross. Two nearly parallel lines cross somewhere, but the slightest shift moves the crossing far away. The *condition number* measures this. It is the ratio of the largest to the smallest factor by which the matrix stretches a vector. It is 1 for the first matrix and 402 for the second.

Forming $X^\top X$ squares the condition number. For the three houses it rises from $6.8$ to $46$, which is harmless. When columns are nearly dependent it can use up half of the digits of the computer. This is why libraries do not compute $(X^\top X)^{-1}X^\top y$ as it stands. They work on $X$ itself, with a QR or singular value decomposition. Read $A^{-1}b$ in a formula as "the solution of $Ax=b$", and call `solve` or `lstsq` rather than `inv`.

## Shapes in NumPy

```python
import numpy as np

# One product prices four houses with three competing rules at once.
houses = np.column_stack([np.ones(4), [2104, 1416, 1534, 852]])
rules = np.array([[-40, 200, -150], [0.25, 0.1, 0.4]])
print("one column per rule ($1000):\n", houses @ rules)
np.testing.assert_allclose((houses @ rules)[1], [314, 341.6, 416.4])

# Three houses, two parameters: the best fit leaves a perpendicular residual.
X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
y = np.array([1.0, 2.0, 2.0])
theta = np.linalg.solve(X.T @ X, X.T @ y)
residual = y - X @ theta
print("theta:", theta.round(4), " residual:", residual.round(4))
np.testing.assert_allclose(theta, [2 / 3, 1 / 2])
np.testing.assert_allclose(X.T @ residual, 0, atol=1e-12)

# List the size twice. Now many parameter vectors give the same predictions.
twice = np.column_stack([X, X[:, 1]])
shortest, _, rank, _ = np.linalg.lstsq(twice, y, rcond=None)
other = shortest + np.array([0, 10, -10])
print(
    "rank:", rank, " shortest solution:", shortest.round(4), " another:", other.round(4)
)
assert rank == 2 < twice.shape[1]
np.testing.assert_allclose(shortest, [2 / 3, 1 / 4, 1 / 4])
np.testing.assert_allclose(twice @ shortest, twice @ other)

# A trap: a column minus a flat array is a table of all pairs, not three residuals.
column = (X @ theta).reshape(-1, 1)
print("shape of column - flat array:", (column - y).shape)
assert (column - y).shape == (3, 3)
```

In NumPy `@` is the matrix product, while `*` multiplies entry by entry. The last lines of the program show a trap that has cost many people an afternoon. A flat array of shape `(3,)` is neither a row nor a column. Subtract it from a column of shape `(3, 1)` and NumPy stretches both to a $3\times3$ table of all differences, without a word of complaint. The mean of its squares is a perfectly plausible wrong cost. Keep predictions and targets both flat, and look at `.shape` when a result surprises you. Transposing does not help here, since `v.T` of a flat array is the same flat array.

## Questions

**1.** A table has 47 houses and, with the column of ones, 3 columns. What are the shapes of $X\theta$, $X^\top y$, $X^\top X$ and $XX^\top$? Which of the two square matrices would you rather not compute for a million houses?

<details>
<summary>Answer</summary>

$X\theta$ is $47\times1$, one prediction per house. $X^\top y$ is $3\times1$, one number per parameter. $X^\top X$ is $3\times3$ and $XX^\top$ is $47\times47$. For a million houses $X^\top X$ is still $3\times3$, but $XX^\top$ has $10^{12}$ entries. Stored with 8 bytes each they fill 8 terabytes.

</details>

**2.** Find the inverse of the matrix with the rows $(3,4)$ and $(2,16)$, and check it.

<details>
<summary>Answer</summary>

The determinant is $3\cdot16-4\cdot2=40$. The inverse is

```math
\frac1{40}\begin{bmatrix}16&-4\\-2&3\end{bmatrix}=\begin{bmatrix}0.4&-0.1\\-0.05&0.075\end{bmatrix}.
```

Check: the first row of the inverse times the columns of the matrix gives $0.4\cdot3-0.1\cdot2=1$ and $0.4\cdot4-0.1\cdot16=0$. The second gives $-0.05\cdot3+0.075\cdot2=0$ and $-0.05\cdot4+0.075\cdot16=1$.

</details>

**3.** The predictions are $\hat y=Py$ with $P=X(X^\top X)^{-1}X^\top$. Show that $PP=P$ and say in words why this must be so. What is $P$ for the three houses?

<details>
<summary>Answer</summary>

In $X(X^\top X)^{-1}X^\top X(X^\top X)^{-1}X^\top$ the middle part $X^\top X(X^\top X)^{-1}$ is the identity, and $P$ remains. In words: $\hat y$ already lies in the plane, so projecting it again does not move it. Fitting a line to predictions that lie on a line returns the same line. For the three houses

```math
P=\frac16\begin{bmatrix}5&2&-1\\2&2&2\\-1&2&5\end{bmatrix},\qquad
Py=\begin{bmatrix}7/6\\5/3\\13/6\end{bmatrix}.
```

</details>

**4.** To cure a singular $X^\top X$, somebody writes every row of the table twice. Does it work? What does this do to a regression that had no problem to begin with?

<details>
<summary>Answer</summary>

It does not work. Twice the rows make $X^\top X$ exactly twice as large, and twice a singular matrix is singular. The columns are as dependent as before.

In a healthy regression $X^\top y$ doubles as well, and $\theta$ does not change. The danger lies elsewhere. If copies of the same house end up in both the training and the test set, the test error no longer measures anything.

</details>

## Reference

These notes follow the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford University and on Coursera. The four houses and the three rules are from the lectures.
