# Clustering in Unsupervised Learning

A small photo of a bird has 16 384 pixels, and among them are 13 930 different colors. You may keep only 16. Which ones? Nobody has marked the right answer. There are no labels $y$, only the points $x^{(i)}$, here the colors, and we hope that they form groups which a few representatives can stand for.

Finding such groups is called *clustering*. The same question appears when a shop looks for types of customers, or when a tailor wants to serve all body shapes with three sizes of a T-shirt. The best known method is *k-means*. Its idea fits in one sentence: put down a few representatives, let every point join the nearest one, move each representative to the middle of its points, and repeat.

## Four points on a line

Take the numbers $0,2,8,10$ and ask for $K=2$ groups. The representatives are called *centroids* and written $\mu_1,\mu_2$. We start them clumsily, at $\mu_1=0$ and $\mu_2=2$.

*Assign.* The point 0 joins $\mu_1$. The points 2, 8 and 10 are nearer to $\mu_2$. We write this as $c^{(1)}=1$ and $c^{(2)}=c^{(3)}=c^{(4)}=2$, where $c^{(i)}$ is the number of the centroid that point $i$ belongs to.

*Move.* The mean of the first group is 0, so $\mu_1$ stays. The mean of the second is $(2+8+10)/3=6.67$, and $\mu_2$ moves there.

*Assign.* The point 2 is now at distance $2$ from $\mu_1$ and $4.67$ from $\mu_2$. It changes sides.

*Move.* The means are $\mu_1=(0+2)/2=1$ and $\mu_2=(8+10)/2=9$. If we assign once more, nobody changes sides, and we are done.

Here are the same steps for 300 points in the plane, taken from programming exercise 7. After six rounds the centroids have come to rest.

![Three centroids are placed, points join the nearest one, centroids move to the means, and finally each sits in one group](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/13_steps.svg)

## What is being minimized

Each step in the example looked sensible. To see that they work towards a common goal, measure how badly the centroids represent the points, by the average squared distance

$$
J(c^{(1)},\ldots,c^{(m)},\mu_1,\ldots,\mu_K)=\frac1m\sum_{i=1}^m\left\Vert x^{(i)}-\mu_{c^{(i)}}\right\Vert^2 .
$$

The symbol $\mu_{c^{(i)}}$ is the centroid that point $i$ has been assigned to. The course calls $J$ the *distortion*. In our example it starts at $(0+0+36+64)/4=25$ and continues with $8.67$, $4.22$ and $1$.

It never went up, and it never can. The assignment step changes only the $c^{(i)}$. Each of them appears in a single term of the sum, and choosing the nearest centroid makes that term as small as possible.

The moving step changes only the centroids. Consider one group with $m_k$ points and mean $\bar x$, and split each difference as $x^{(i)}-\mu=(x^{(i)}-\bar x)+(\bar x-\mu)$. When we square and add up, the mixed products cancel, because the differences from a mean add up to zero. What remains is

$$
\sum_{i:c^{(i)}=k}\left\Vert x^{(i)}-\mu\right\Vert^2=\sum_{i:c^{(i)}=k}\left\Vert x^{(i)}-\bar x\right\Vert^2+m_k\left\Vert\bar x-\mu\right\Vert^2 .
$$

The first part does not depend on $\mu$. The second is zero exactly at $\mu=\bar x$. So the mean is the best place, and the formula even says what the move is worth. In the first round above, three points and a move from 2 to $6.67$ save $3\cdot4.67^2=65.3$ in the sum, or $16.3$ in $J$. That is the drop from $25$ to $8.67$.

This also tells us that the algorithm stops. There are finitely many ways to divide $m$ points among $K$ centroids, and with a fixed rule for ties no division can come back once the cost has dropped below its value.

## It can stop in the wrong place

"No step can improve this" is weaker than "this is the best". Take the corners of a wide rectangle, $(0,0)$, $(0,1)$, $(4,0)$ and $(4,1)$. The sensible groups are the left pair and the right pair, with centroids at $(0,0.5)$ and $(4,0.5)$ and $J=0.25$.

Now start at the two left corners. The lower right corner joins the lower left one, the upper right corner the upper left one, and the centroids move to $(2,0)$ and $(2,1)$. Every point is at distance 2 from its own centroid and $\sqrt5$ from the other. Nobody moves any more, and $J=4$, sixteen times the best value.

The remedy is plain. Start many times and keep the result with the smallest $J$. The course starts from $K$ training examples picked at random. On our 300 points with $K=3$, about 87 percent of such starts find the three groups. Most of the others end as in the left panel below, where two centroids share one group and the third has to serve two.

![A run that got stuck, the cost against K for 300 points, and the same for the colors of a photo](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/13_choice.svg)

With many centroids luck runs out faster. For $K=10$ only two or three starts in a hundred reach the lowest cost that we found. A better way to start is *k-means++*, the default in scikit-learn. It picks the first centroid at random and each further one with a probability proportional to the squared distance from the nearest centroid chosen so far, so that the starting points are spread out. For $K=3$ it succeeded in more than 99 percent of our runs. For $K=10$ it reached the lowest cost in about 6 percent, still few, but a typical run ended much closer to it.

A centroid may also lose all its points. Then it has no mean. One can leave it where it is, as our script does, drop it, or put it on a far-away point, as scikit-learn does.

## How many clusters?

The cost cannot answer this alone. An extra centroid never makes the smallest possible $J$ larger, and with one centroid per point it is zero.

What we can look for is a change of pace. In the middle panel the cost falls from $6.53$ to $3.04$ to $0.89$, and then only to $0.70$ and $0.54$. Up to three centroids, each new one takes over a group of its own. The fourth can only cut a group in half. This bend is called the *elbow*, and it says $K=3$.

Often there is no such bend. The right panel shows the colors of the bird photo. The curve is smooth, and reasonable people would point at different places on it. That is not a failure of the method. The colors in a photo do not come in a natural number of groups. Then the purpose must decide. For T-shirts, each additional size fits people better and costs money to produce and to store, and the shop has to weigh one against the other.

## Sixteen colors

For the photo the purpose is memory. A color is a point with three coordinates, its red, green and blue. We run k-means on the 16 384 points and replace every pixel by its centroid.

![A bird photo with all its colors, with 16, with 4 and with 2 colors, and the palettes](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/13_bird.svg)

The original needs 24 bits per pixel, together $16384\cdot24=393216$ bits. With 16 colors, a pixel only stores a number from 0 to 15, which takes 4 bits, and the palette takes $16\cdot24$ more. That makes $65920$ bits, about a sixth. The typical error of a color channel is then $12.5$ on the scale from 0 to 255. With 4 colors the bird is still recognizable, but the blue around the eye is gone. The blue pixels are few, and an average over all pixels hardly notices them.

## Try it

The script runs both examples from above. It prints the cost after every single step, so that you can watch it go down. Note the last lines. What scikit-learn calls `inertia_` is the *sum* of the squared distances, which is $mJ$.

```python
import numpy as np
from sklearn.cluster import KMeans


def k_means(X, centroids):
    """Repeat the two steps until nothing moves; return the cost after each step."""
    costs = []
    while True:
        squares = ((X[:, None] - centroids) ** 2).sum(axis=2)  # point i, centroid k
        c = squares.argmin(axis=1)  # step 1: every point joins its nearest centroid
        costs.append(squares.min(axis=1).mean())
        moved = centroids.copy()
        for k in np.unique(c):  # step 2: every centroid moves to the mean of its points
            moved[k] = X[c == k].mean(axis=0)  # (a centroid without points stays put)
        costs.append(((X - moved[c]) ** 2).sum(axis=1).mean())
        if np.array_equal(moved, centroids):
            return c, centroids, costs
        centroids = moved


# Four numbers on a line, and both centroids start among the small ones.
line = np.array([[0.0], [2.0], [8.0], [10.0]])
c, centroids, costs = k_means(line, line[:2])
print("groups", c, "centroids", centroids.ravel())
print("cost after each step:", np.round(costs, 3))
np.testing.assert_allclose(centroids.ravel(), [1, 9])
assert all(np.diff(costs) <= 0)  # neither step can make the cost larger

# The corners of a wide rectangle: a bad start is never repaired.
corners = np.array([[0.0, 0.0], [0.0, 1.0], [4.0, 0.0], [4.0, 1.0]])
good = k_means(corners, corners[[0, 2]])  # a left corner and a right corner
bad = k_means(corners, corners[[0, 1]])  # both corners on the left
print("good start", good[0], good[2][-1], "  bad start", bad[0], bad[2][-1])
assert (good[2][-1], bad[2][-1]) == (0.25, 4.0)

# scikit-learn tries several starts and reports the sum of squares, not the mean.
library = KMeans(n_clusters=2, n_init=10, random_state=0).fit(corners)
print("scikit-learn:", library.inertia_, "/ 4 =", library.inertia_ / 4)
np.testing.assert_allclose(library.inertia_ / 4, good[2][-1])
```

The numbers of the groups mean nothing. Another start may call the left pair 1 and the right pair 0. When you compare two clusterings, compare which points are together, not the labels.

## What k-means cannot see

The algorithm always returns $K$ groups. It does not report whether they exist. The three data sets below are made up to show what can happen.

![K-means dividing uniform noise, two half moons, and data with features in different units](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/13_limits.svg)

On the left the points are spread evenly over a square, and k-means divides them without hesitation. For T-shirts such a division is just what we want. As a discovery about nature it would be worthless. A useful test is to repeat the clustering on random halves of the data and see whether the same groups return.

In the middle there are two clear groups, but not round ones. A squared distance to a center favors compact groups of similar width, and the border between two centroids is always a straight line. For shapes like these, take a method that follows chains of neighboring points, such as DBSCAN.

On the right the two groups differ in $x_1$, and yet they are cut across. The reason is the unit of $x_2$. Suppose two customers differ by 1 child and by 100 dollars of income. The squared distance is $1+10000$, and the children do not count. If we divide each feature by its standard deviation, say 1 child and 100 dollars, the two differences count equally. Whether they *should* count equally is a question about customers, not about mathematics. K-means will never tell you that you chose badly.

## Questions

**1.** Add the point 100 to the numbers $0,2,8,10$. What are the best two groups now?

<details>
<summary>Answer</summary>

The outlier gets a centroid for itself. With $\lbrace0,2,8,10\rbrace$ and $\lbrace100\rbrace$ the first mean is 5, and the sum of squares is $25+9+9+25=68$. Keeping $\lbrace0,2\rbrace$ and putting 100 together with 8 and 10 gives a mean of $39.3$ and a sum of $5525$. Squares make distant points very expensive. Look for outliers before you look for groups.

</details>

**2.** Someone replaces the squared distance by the plain distance $\lvert x-\mu\rvert$ in the assignment step and in $J$, for data on a line, but keeps moving the centroids to the means. Does $J$ still never go up?

<details>
<summary>Answer</summary>

No. The sum of the distances is smallest at the *median*, not at the mean. For the group $0,0,9$ a centroid at 0 gives the sum 9. Moving it to the mean 3 gives $3+3+6=12$. Both steps have to serve the same cost. With medians they do, and the method is called k-medians.

</details>

**3.** You plot the smallest $J$ found against $K$, and it goes up from $K=7$ to $K=8$. What does this tell you about the data?

<details>
<summary>Answer</summary>

Nothing. It tells you about the search. Take the seven centroids and add an eighth anywhere. After the next assignment the cost is the same or lower, so the best value for $K=8$ cannot be higher. The runs for $K=8$ all got stuck. Use more starts, or start from the solution for $K=7$ plus one point.

</details>

**4.** One start in 200 finds the best solution. How many starts do you need to find it with a probability of 95 percent?

<details>
<summary>Answer</summary>

All $N$ starts fail with probability $0.995^N$. This must be at most $0.05$, so $N\geq\log0.05/\log0.995=597.6$, that is 598 starts. A better way of starting is worth more than patience.

</details>

## Reference

The outline follows the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The points and the photo belong to programming exercise 7, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_7/src/main.ipynb). K-means++ was proposed by D. Arthur and S. Vassilvitskii, "k-means++: The Advantages of Careful Seeding", *Proceedings of the 18th ACM-SIAM Symposium on Discrete Algorithms*, 2007.
