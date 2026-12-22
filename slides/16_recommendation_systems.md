# Recommendation Systems

Five movies, five people, and a table with holes:

| | Alice | Bob | Carol | Dave | Eve |
| --- | :-: | :-: | :-: | :-: | :-: |
| Love at last | 5 | 5 | 0 | 0 | ? |
| Romance forever | 5 | ? | ? | 0 | ? |
| Cute puppies of love | ? | 4 | 0 | ? | ? |
| Nonstop car chases | 0 | 0 | 5 | 4 | ? |
| Swords vs. karate | 0 | 0 | 5 | 0 | ? |

The ratings go from 0 to 5 stars, and a question mark means that the person has not rated the movie. Should we suggest *Cute puppies of love* to Alice? You would say yes at once. But how did you know? You read the titles, noticed that some are romances and some are action movies, and saw that Alice likes the first kind.

A program can do the same without reading a single title. It gives every movie a few numbers and every person a few numbers, and adjusts them all until their products reproduce the ratings in the table. The holes then fill themselves. This is called *collaborative filtering*, because every rating by any person improves the predictions for all the others.

## Notation

There are $n_m$ movies and $n_u$ users. We write $r(i,j)=1$ if user $j$ has rated movie $i$, and then $y^{(i,j)}$ is the rating. For $r(i,j)=0$ there is no $y^{(i,j)}$.

Take care here. A missing rating is not a rating of 0. Alice's 0 for *Nonstop car chases* says that she disliked it. Her question mark says nothing. Many programs store the table as a matrix with zeros in the holes, which is harmless only if a second matrix records which entries are real.

## If we knew the movies

Suppose somebody has judged how romantic each movie is, on a scale from 0 to 1: $0.9$, $1.0$, $0.99$, $0.1$ and $0$. Call this number $x^{(i)}$. We predict Alice's rating of movie $i$ as $\theta^{(1)}x^{(i)}$, where $\theta^{(1)}$ says how much she likes romance. This is linear regression with one feature, and Alice's four ratings are the training set. With a small [penalty](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/07_regularization.md) we minimize

$$
\frac12\sum_{i:r(i,1)=1}\left(\theta^{(1)}x^{(i)}-y^{(i,1)}\right)^2+\frac\lambda2\left(\theta^{(1)}\right)^2 .
$$

Setting the derivative to zero gives

$$
\theta^{(1)}=\frac{\sum x^{(i)}y^{(i,1)}}{\sum\left(x^{(i)}\right)^2+\lambda}=\frac{0.9\cdot5+1.0\cdot5}{0.81+1+0.01+\lambda}.
$$

With $\lambda=0.1$ this is $9.5/1.92=4.95$. The prediction for the puppies is $4.95\cdot0.99=4.90$.

With several features, $x^{(i)}$ and $\theta^{(j)}$ become vectors with $n$ entries, and the prediction is $(\theta^{(j)})^Tx^{(i)}$. Every user gets a small regression of his or her own. Note that the sum of the errors is not divided by the number of ratings here. The course drops this factor, so that users with many ratings are restrained less.

## If we knew the people

Judging thousands of movies by hand is tedious. Turn the question around. Suppose the users have told us how much they like romance: $\theta=5,5,0,0$ for Alice, Bob, Carol and Dave. What kind of movie is *Love at last*, with the ratings $5,5,0,0$? The same formula with the roles exchanged, and without a penalty, says

$$
x=\frac{\sum_j\theta^{(j)}y^{(j)}}{\sum_j(\theta^{(j)})^2}=\frac{25+25+0+0}{25+25+0+0}=1 .
$$

It is a pure romance. For the puppies we have only Bob's 4 and Carol's 0, so $x=20/25=0.8$. For *Nonstop car chases* we get 0. The ratings reveal the movies, just as the movies reveal the people.

## If we know neither

Each side can be calculated from the other. So start with random features for the movies, calculate the users, recalculate the movies, and go on. That this leads anywhere is not obvious. It does, because both halves lower the same cost:

$$
J(X,\Theta)=\frac12\sum_{(i,j):r(i,j)=1}\left((\theta^{(j)})^Tx^{(i)}-y^{(i,j)}\right)^2+\frac\lambda2\sum_{i=1}^{n_m}\left\Vert x^{(i)}\right\Vert^2+\frac\lambda2\sum_{j=1}^{n_u}\left\Vert\theta^{(j)}\right\Vert^2 .
$$

With all $\theta^{(j)}$ fixed, only the errors of movie $i$ and its own penalty depend on $x^{(i)}$. The derivative is

$$
\frac{\partial J}{\partial x^{(i)}}=\sum_{j:r(i,j)=1}\left((\theta^{(j)})^Tx^{(i)}-y^{(i,j)}\right)\theta^{(j)}+\lambda x^{(i)} .
$$

Let the rows of $A$ be the $\theta^{(j)}$ of those who rated the movie, and let $b$ hold their ratings. Then the derivative is zero for

$$
\left(A^TA+\lambda I\right)x^{(i)}=A^Tb .
$$

This is the normal equation of ridge regression, with as many unknowns as there are features. The formula for $\theta^{(j)}$ is the same with movies and users exchanged. Going back and forth is called *alternating least squares*. No half-step can raise $J$, just as in [k-means](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/13_clustering.md).

The course instead updates everything together by gradient descent. Stack the $x^{(i)}$ as rows of a matrix $X$ and the $\theta^{(j)}$ as rows of $\Theta$. All predictions together are $X\Theta^T$, a matrix of low rank, which is why the method is also called *low rank matrix factorization*. If $E$ holds the errors at the rated places and 0 elsewhere, the gradients are $E\Theta+\lambda X$ and $E^TX+\lambda\Theta$. Compute both before changing either.

Two remarks. We must start from random numbers, because at $X=\Theta=0$ both gradients vanish and nothing would ever move. And there is no constant feature $x_0=1$. If the method needs one, it is free to learn it.

## Eve

Eve has not rated anything. No error in $J$ involves her, only the penalty $\frac\lambda2\Vert\theta^{(5)}\Vert^2$, and that is smallest for $\theta^{(5)}=0$. We would predict zero stars for every movie. That is a silly guess for a new customer.

The remedy is *mean normalization*. Subtract from each rating the mean rating $\mu_i$ of its movie, factorize what is left, and add $\mu_i$ to the predictions. For Eve we then predict the mean. For our table

$$
\mu=(2.5,\ 2.5,\ 2,\ 2.25,\ 1.25).
$$

Each mean runs over the ratings that exist. *Cute puppies* has two, 4 and 0, with the mean 2. Counting the holes as zeros would give $0.8$, and leaving out the real zeros would give 4. Both are wrong.

Here is the table after factorization with two features and $\lambda=0.1$. The predictions for the holes are red.

![The five by five table of ratings with holes, and the same table filled in](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/16_table.svg)

```python
import numpy as np

movies = "Love at last", "Romance forever", "Cute puppies of love"
movies += "Nonstop car chases", "Swords vs. karate"
no = np.nan  # not rated, which is something else than a rating of 0
Y = np.array(  # columns: Alice, Bob, Carol, Dave, and Eve, who has just signed up
    [[5, 5, 0, 0, no], [5, no, no, 0, no], [no, 4, 0, no, no], [0, 0, 5, 4, no], [0, 0, 5, 0, no]]
)  # fmt: skip
rated = ~np.isnan(Y)
mu = np.nanmean(Y, axis=1, keepdims=True)  # mean of the ratings that exist
k, lam = 2, 0.1


def errors(X, Theta):
    return np.where(rated, X @ Theta.T + mu - Y, 0)  # only observed ratings count


def J(X, Theta):
    return (np.sum(errors(X, Theta) ** 2) + lam * (np.sum(X**2) + np.sum(Theta**2))) / 2


def ridge(A, b):  # the best parameters when the other side is held fixed
    return np.linalg.solve(A.T @ A + lam * np.eye(k), A.T @ b)


X = np.random.default_rng(0).normal(size=(5, k))  # random features to start
Theta = np.zeros((5, k))
costs = []
for _ in range(300):
    for j in range(5):  # every user: learn the taste from the movies
        Theta[j] = ridge(X[rated[:, j]], (Y - mu)[rated[:, j], j])
    for i in range(5):  # every movie: learn the features from the users
        X[i] = ridge(Theta[rated[i]], (Y - mu)[i, rated[i]])
    costs.append(J(X, Theta))

print(f"cost: {costs[0]:.2f}, {costs[1]:.2f}, {costs[2]:.2f} ... {costs[-1]:.3f}")
print(f"{'':22}{'Alice':>6}{'Bob':>6}{'Carol':>6}{'Dave':>6}{'Eve':>6}")
for movie, row in zip(movies, X @ Theta.T + mu + 0.0):
    print(f"{movie:22}" + "".join(f"{value:6.1f}" for value in row))

assert np.all(np.diff(costs) < 1e-12)  # neither half-step can raise the cost
slope = errors(X, Theta) @ Theta + lam * X  # the gradient for X, zero at the end
assert np.abs(slope).max() < 1e-3
np.testing.assert_allclose((X @ Theta.T + mu)[:, 4], mu[:, 0])  # Eve gets the means
```

## Real ratings

Exercise 8 of the course contains 100 000 ratings of 1682 movies by 943 users, from 1 to 5 stars. They come from the MovieLens project. Only 6.3 percent of the table is filled.

![Mean rating against the number of ratings, and training and validation error against lambda](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/16_errors.svg)

Look at the means first. Ten movies have a perfect mean of 5. One of them is *Santa with Muscles*, a comedy with a professional wrestler, rated by two people. The left panel shows why the top of such a list is worthless. Movies with few ratings scatter over the whole range, and 141 movies have a single rating. A better estimate mixes in $\kappa$ imaginary ratings at the overall mean of $3.53$:

$$
\tilde\mu_i=\frac{\text{sum of the ratings}+3.53\kappa}{\text{number of ratings}+\kappa}.
$$

With $\kappa=5$ the wrestler falls to $(10+17.65)/7=3.95$, and *Schindler's List* leads with $4.45$ from 298 ratings. We use these damped means below.

For the factorization we keep 80 000 ratings for training, 10 000 for validation and 10 000 for a final test, and measure the *root mean squared error* (RMSE) in stars. The right panel shows it for ten features. With small $\lambda$ the model learns the training ratings and is no better than the movie means on new ones. The validation error is smallest at $\lambda=10$.

| prediction | RMSE on the test ratings |
| --- | --: |
| always 3.53 | 1.13 |
| mean of the movie | 1.03 |
| mean of the movie, plus the user's usual deviation from it | 0.94 |
| mean of the movie, plus ten learned features | 0.94 |
| all of these together, with $\lambda=15$ | 0.91 |

The third line is a lesson in modesty. Some people are generous and others are strict. One number per user captures that, and it does as well as ten learned features. Always compare with such a simple rule. The best result comes from subtracting both averages and learning features for the rest.

## What the features mean

Nobody told the program about genres. Let us look at what it found. The map shows the movies in a factorization with only two features.

![A map of movies by two learned features](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/16_map.svg)

At the top are volcanoes, presidents in peril and an alien invasion. At the bottom are *Pulp Fiction*, *Fargo* and *A Clockwork Orange*. The vertical axis looks like a scale from popcorn to art house, and the program found it from nothing but stars.

Do not read too much into the axes. If we rotate all $x^{(i)}$ and all $\theta^{(j)}$ by the same angle, no product changes and neither does the penalty. The cost cannot prefer one pair of axes to another. For the map we turned them so that the first axis explains as much as possible.

Distances between movies do survive a rotation, and they answer a useful question: what is similar to the movie you just watched? With ten features the nearest neighbors of *Star Wars*, among movies with at least 50 ratings, are *The Empire Strikes Back*, *Return of the Jedi* and *Raiders of the Lost Ark*.

## From ratings to recommendations

A shop does not want to know ratings. It wants to show a short list, and the list should contain things you will like and have not seen. A model with a smaller RMSE does not always make the better list, because most of the RMSE comes from movies that would never be on it.

So judge the list itself. Suppose we show five movies, of which the first and the fourth are among those that the user later liked, and suppose there were four such movies in total. The *precision at 5* is $2/5$, and the *recall at 5* is $2/4$.

Even this has a catch that no formula removes. People choose what they watch, and they rate what they choose. The 6.3 percent of the table that we know are not a random sample. A movie that was never shown to a user has no rating, and counting it as disliked would be unfair. A test on old ratings says how well we predict *those*. Whether people like the new list better can only be found out by showing it to some of them.

A new *movie* without ratings is worse off than Eve. It gets the overall mean, is never recommended, and so never gets a rating. Here one needs features that are known in advance, such as the genre or the director, or one shows new movies to a few people on purpose.

## Questions

**1.** You factorize a table of 1682 movies and 943 users with ten features. How many numbers are learned, and how does that compare with the 80 000 training ratings? Why does this work at all?

<details>
<summary>Answer</summary>

There are $(1682+943)\cdot10=26250$ numbers, one for every three ratings. That is a flexible model, and without a sizable penalty it overfits, as the figure shows. The number of ratings per movie or per user matters more than the total. A movie with three ratings and ten features would fit them perfectly without the penalty.

</details>

**2.** Eve rates one movie, *Love at last*, with 5 stars. What does the model with one feature predict for *Romance forever*, if both movies have $x=1$ and $\mu=2.5$, and $\lambda=0.1$?

<details>
<summary>Answer</summary>

After normalization her rating is $5-2.5=2.5$. The formula gives $\theta=2.5/(1+0.1)=2.27$, and the prediction is $2.5+2.27=4.77$. With $\lambda=10$ it would be $2.5+0.23=2.73$. The penalty decides how much we trust a single rating.

</details>

**3.** Should we subtract the mean of each user (the columns) instead of the mean of each movie (the rows)?

<details>
<summary>Answer</summary>

It helps against the difference between generous and strict users, but not in Eve's case, because she has no mean. It does help a movie without ratings, which is then predicted to get each user's usual rating. Subtracting both kinds of mean covers both cases and gave the best result in the table.

</details>

**4.** A colleague fills the holes with zeros and minimizes the squared error over the whole table. The training error is much smaller than ours. What went wrong?

<details>
<summary>Answer</summary>

About 94 percent of the table are now zeros that nobody gave. The model learns to predict values near zero almost everywhere, and gets a small error for it. It has learned who rated what, not who liked what. That can be useful when there are no ratings, only clicks, but then the invented zeros should count much less than the real entries.

</details>

## Reference

The outline and the small table follow the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The ratings belong to programming exercise 8, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_8/src/main.ipynb). They are the MovieLens 100K data, described in F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context", *ACM Transactions on Interactive Intelligent Systems* 5(4), 2015.
