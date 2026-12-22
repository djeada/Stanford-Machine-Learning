# Introduction to Machine Learning

A friend wants to sell a house of 750 square feet and asks what it is worth. You could try to write down a rule: so much for the land, so much per square foot, something off for the noisy road. You would soon be guessing the numbers. But you do have a list of 47 houses that were sold in the same town, with their sizes and prices, and the numbers you need are hidden in that list.

*Machine learning* means letting a program find such numbers from examples. We choose the general form of the rule, for example "a constant plus an amount per square foot". The program adjusts the numbers in it until the rule agrees with the examples as well as it can. The hope is that it will then also be right about houses that are not on the list, and much of this course is about when that hope is justified.

## What Counts as Learning

Arthur Samuel wrote a program in the 1950s that played checkers and improved by playing. He is usually credited with describing machine learning as the field of study that gives computers the ability to learn without being explicitly programmed. Tom Mitchell gave a definition in 1997 that can be checked. A program learns from *experience* E with respect to some *task* T and *performance measure* P if its performance at T, as measured by P, improves with E.

For the checkers program, T is playing checkers, P is the fraction of games won, and E is the games played so far. For our friend, T is naming a price for a house, P could be the average error in dollars, and E is the list of sold houses. The definition is useful because it forces us to name all three. Without P we could not say whether anything had been learned.

Learning is worth the trouble when examples are easier to get than rules. Nobody can write down the rules by which we recognize a handwritten 7, but collecting thousands of sevens is easy. The same is true of spoken words, of spam, and of which film you would like next. When the rule is known, as for income tax, write the rule.

## House Prices: Regression

Start with a list short enough for pencil and paper. These four houses are made up:

| size $x$ (1000 square feet) | price $y$ (1000 dollars) |
| --: | --: |
| 1.0 | 200 |
| 1.5 | 260 |
| 2.0 | 350 |
| 2.5 | 390 |

The course uses a few letters throughout. The number of examples is $m$, here $4$. The input is $x$ and the *target*, the thing to be predicted, is $y$. The $i$-th example is the pair $(x^{(i)},y^{(i)})$, so $x^{(2)}=1.5$ and $y^{(2)}=260$. The bracketed number is a label and not a power. The list as a whole is the *training set*. The rule that comes out is called the *hypothesis* $h$, an old name for what most people now call the model.

Take a straight line as the form of the rule. The [next note](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/02_linear_regression.md) shows how to find the best one. It is

$$
h(x)=69+132x.
$$

A house of 1200 square feet should therefore cost about $69+132\cdot1.2=227.4$ thousand dollars.

Because the examples come with the right answers, this is called *supervised learning*. Because the answer is a number on a continuous scale, it is a *regression* problem.

## Has It Learned Anything?

The line was chosen to fit the four houses, so its small errors on them prove little. We need houses it has not seen. Suppose two more are sold: one of 1200 square feet for 215 thousand and one of 2200 square feet for 370 thousand. The line predicts $227.4$ and $359.4$. It is off by $12.4$ and $10.6$, on average by $11.5$ thousand dollars. This average is the *mean absolute error*.

Is that good? A number like this means nothing until it is compared with something simpler. The simplest rule ignores the size and always answers with the mean training price, $(200+260+350+390)/4=300$. It is off by $85$ and $70$, on average by $77.5$. The line has learned something about size that is worth 66 thousand dollars per house.

```python
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Experience: four sold houses (made up). Size in 1000 square feet, price in $1000.
size_train = np.array([[1.0], [1.5], [2.0], [2.5]])
price_train = np.array([200.0, 260.0, 350.0, 390.0])

# Two more houses that neither model may look at while it learns.
size_test = np.array([[1.2], [2.2]])
price_test = np.array([215.0, 370.0])

line = LinearRegression().fit(size_train, price_train)
baseline = DummyRegressor(strategy="mean").fit(size_train, price_train)

print(f"learned rule: price = {line.intercept_:.0f} + {line.coef_[0]:.0f} * size")
for name, model in {"line": line, "always the mean": baseline}.items():
    guess = model.predict(size_test)
    error = mean_absolute_error(price_test, guess)
    print(f"{name:>15}: guesses {np.round(guess, 1)}, mean absolute error {error:.1f}")

np.testing.assert_allclose([line.intercept_, line.coef_[0]], [69.0, 132.0])
np.testing.assert_allclose(line.predict(size_test), [227.4, 359.4])
np.testing.assert_allclose(baseline.predict(size_test), [300.0, 300.0])
assert np.isclose(mean_absolute_error(price_test, line.predict(size_test)), 11.5)
assert np.isclose(mean_absolute_error(price_test, baseline.predict(size_test)), 77.5)
```

Two houses are of course far too few for a verdict. The left side of the next figure shows the real list of 47 houses from the first programming exercise, with a line and a parabola fitted to them. For the 750 square feet of our friend, the line says about 172 thousand dollars. The parabola says 170, and nothing in the data speaks for the extra bend.

![47 houses with a fitted line and parabola, and the errors of the line and of the mean price on unseen houses](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/01_houses.svg)

For the right side, 12 of the 47 houses were hidden at random, the line was fitted to the other 35 and judged on the hidden ones. This was repeated 1000 times. The mean absolute error is 54 thousand dollars on average, against 99 thousand for always naming the mean price. Notice how wide both heaps are. With 12 test houses, a single split can make the line look twice as good or as bad as another split does.

Notice also that the smallest house on the list has 852 square feet. The question about 750 lies outside the data. The line answers without hesitation, as it would for a house of 10 square feet, for which it demands 73 thousand dollars. No formula warns you when you leave the range in which it was learned.

### The Choice of the Measure

We have used the mean absolute error, which is in dollars and easy to explain. The *mean squared error* averages the squares instead, and the next note uses it for fitting. The two disagree about what is bad. Errors of 2 and 8 have a mean absolute error of 5 and a mean squared error of 34. Errors of 5 and 5 have the same mean absolute error, but a mean squared error of only 25. Squaring punishes the one large miss. Which measure is right depends on what a large miss costs, and it should be decided before looking at which model wins.

## Tumours: Classification

A doctor takes a sample of cells from a lump in the breast, and the question is whether it is *malignant* or *benign*. The answer is no longer a number but one of two classes, and we have a *classification* problem. It is customary to write $y=1$ for malignant and $y=0$ for benign.

The figure uses the Wisconsin breast cancer data that come with scikit-learn: 569 tumours, of which 212 were malignant. For each one, the nuclei of the cells were measured under a microscope.

![Diagnosis against the radius of the cell nuclei, and the two classes in the plane of radius and texture](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/01_nuclei.svg)

On the left, only the mean radius of the nuclei is used. (The points are shaken a little up and down so that they do not hide each other.) Large nuclei are mostly malignant, but between 14 and 16 the classes are mixed almost evenly, 45 malignant out of 91. An honest answer there is a probability. The black curve estimates it, and it comes from [logistic regression](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/06_logistic_regression.md), which despite its name is a method for classification. Cutting the curve at one half gives a decision, and it is right for 88 of 100 tumours. Always saying "benign" would be right for 63 of 100.

On the right a second feature is added, the *texture*, which measures how much the gray level varies. The boundary between the classes is now a line in a plane. It is right for 89 of 100, a small gain. The full data set has 30 features, and the boundary is a flat surface in a space of 30 dimensions that nobody can draw. The mathematics does not mind.

These percentages were measured on the same tumours that were used for fitting, so they are slightly flattering. And one half is a convenient place for the cut, not a sensible one. To overlook a cancer is worse than to raise a false alarm. [Note 11](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/11_machine_learning_system_design.md) returns to this.

## No Labels: Clustering

Now suppose that nobody has recorded the diagnoses. We have the measurements and nothing else, as in the left panel below. In *unsupervised learning* there is no $y$, and we ask whether the inputs have some structure of their own.

![The same measurements without labels, split in two by k-means, and with the true diagnosis](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/01_clusters.svg)

The method called [k-means](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/13_clustering.md) looks for a given number of compact groups. Asked for two, it finds those in the middle panel. The right panel shows the diagnosis, which the method never saw. The groups agree with it for 86 of 100 tumours.

This is a happy case, and it is easy to read too much into it. The method was asked for two groups and would have delivered two from any data. It does not know that one of them is dangerous. Had we measured the age of the patients too, the groups might have been young and old. A cluster is a statement about distances between points, and whether it means anything has to be decided with knowledge from outside.

Clustering is used where labels are missing or where the categories are not known in advance. News sites gather articles about the same event, biologists group genes that are active together, and shops group customers with similar habits.

## Two Voices, Two Microphones

A second kind of hidden structure appears in the *cocktail party problem*. Two people talk at the same time, and two microphones in different places record the mixture. Can we recover the voices from the recordings alone?

In the simplest model each microphone hears a weighted sum. For the figure we made two signals, a sine wave $s_1$ and a square wave $s_2$ with some noise, and mixed them as

$$
x_1=s_1+s_2,
\qquad
x_2=0.5s_1+2s_2.
$$

If we knew the four weights, this would be two equations for two unknowns at each moment. We know only $x_1$ and $x_2$.

![Two sources, their mixtures, the components from the SVD and the components from ICA](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/01_cocktail_party.svg)

A first idea is to look for combinations of the recordings that are uncorrelated. The *singular value decomposition* (SVD) does this. It writes the matrix $X$ of the recordings, one row per moment and one column per microphone, as

$$
X=U\Sigma V^\top,
$$

where $U$ and $V$ have orthonormal columns and $\Sigma$ is diagonal. The columns of $U$ are uncorrelated once the mean has been removed. The third pair of panels shows them, and they are still mixtures. The reason is that being uncorrelated is a weak demand. Take two uncorrelated signals of equal strength and rotate them into each other by any angle, and they are still uncorrelated. The SVD picks one angle, and it is not the one we want. Multiplying $U$, $\Sigma$ and $V^\top$ back together returns the recordings exactly, which checks the arithmetic and separates nothing.

*Independent component analysis* (ICA) settles the angle. It uses the fact that a sum of independent signals usually looks more like a bell curve than each signal does alone, and turns the components until they look as little like bell curves as possible. The last pair of panels shows the result. Each component has a correlation above $0.99$ with one of the sources.

The components have come out in the opposite order. ICA cannot know which voice was the first, nor how loud it was, nor its sign, because all of these could be exchanged against the unknown weights. It also fails when more than one source has a perfectly normal distribution, since then no angle is special. In a real room, sound arrives late and with echoes, and the simple sum is no longer a good model. For our made-up signals we can compare with the truth. For a real party somebody has to listen.

## Learning by Trial and Error

There is a third kind of learning, which this course mentions only here. In *reinforcement learning* a program acts and receives a reward, often much later. A chess program learns only at the end whether it has won, and has to work out which of its forty moves deserved the credit. Samuel's checkers player belongs to this family.

## Where Deep Learning Fits

*Deep learning* is a way of building the rule $h$, and it can be used for all three kinds. The rule is a chain of many simple steps, each of which transforms the output of the one before, and all their numbers are learned together. In a network for images, the first steps often respond to edges and later ones to textures and parts of objects. Nobody asked for that. It emerged because it helped with the task.

The structure of a network can reflect the structure of the data. A *convolutional* network applies the same small pattern detector everywhere in an image. *Recurrent* networks read a sequence step by step. For text they have mostly been replaced by *transformers*, in which every word can look directly at every other. Such networks need many examples and much computing. For a table with 47 rows, the straight line is the better choice. [Note 8](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/08_neural_networks_representation.md) starts with networks of a few neurons.

## Before Choosing an Algorithm

Most failures of machine learning have little to do with the algorithm. They are decided earlier, when somebody chooses what one row of the table is, which columns it has and where the rows come from.

The columns may contain only what is known at the moment of prediction. Suppose the house data include the fee of the estate agent, which is 3% of the final price. Any method will discover that the price is the fee divided by $0.03$, and the test error will be zero. The model is worthless, because the fee is not known until the house is sold. This is called *leakage*, and a result that looks too good is its usual sign.

The rows have to resemble the cases the rule will be used for. Training makes the average error over the $m$ examples small. What we care about is the average error over future cases. The two are close only if the examples are many and are drawn from the same source as the future. Prices from before a boom, or tumours from a single hospital, may not be. More rows of the wrong kind do not help. They make the wrong answer more precise.

## Questions

**1.** A shop wants to predict how many of its 5000 identical items it will sell in the next three months. A web service wants to decide for each account whether it has been hacked. Which kind of problem is each?

<details>
<summary>Answer</summary>

The first is regression. The number of items is a whole number, but there are so many possible values, and their order and distance matter so much, that it is best treated as continuous. The second is classification with $y=1$ for hacked and $y=0$ for not hacked. Both are supervised, provided that past sales and past cases of hacking are on record.

</details>

**2.** One patient in a hundred has a certain disease. A company advertises a test that is right in 98% of all cases. Is this impressive?

<details>
<summary>Answer</summary>

No. The rule "nobody has the disease" is right in 99% of all cases, and it finds not a single patient. Always work out the score of the simplest rule first. When one class is rare, the fraction of right answers is a poor measure, and one asks instead how many of the sick are found and how many of the alarms are true.

</details>

**3.** A bank predicts which customers will fail to repay a loan. One of its columns is "number of reminder letters sent". The model does extremely well on held-out customers. What will happen when it is used on new applications?

<details>
<summary>Answer</summary>

It will fail. Reminder letters are sent after a customer has missed a payment, so the column contains the answer. At the time of the application it is zero for everyone. Holding out customers does not reveal the problem, because the held-out rows contain the same leak. Only asking when each value becomes known reveals it.

</details>

**4.** In the cocktail party figure, you add a third microphone but there are still two speakers and hardly any noise. What will the SVD of the three recordings show, and is it useful after all?

<details>
<summary>Answer</summary>

Every recording is a combination of the same two signals, so the matrix $X$ has only two singular values that are clearly different from zero. The third is of the size of the noise. The SVD does not separate the voices, but it tells us how many there are and reduces three recordings to two without losing anything but noise. That is why it is a common first step before ICA.

</details>

## Reference

These notes follow the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford University and on Coursera. The definition of learning is from T. M. Mitchell, *Machine Learning*, McGraw-Hill, 1997.
