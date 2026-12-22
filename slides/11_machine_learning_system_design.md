# Machine Learning System Design

Suppose you are asked to build a spam filter. There is no shortage of ideas. You could collect many more emails, analyse the sender's address, handle deliberate misspellings such as "m0rtgage", or treat "discount" and "discounts" as one word. Each idea sounds reasonable, and each could fill a month. Choosing by gut feeling is how months get lost.

The course proposes a different order. Build something simple in a day, measure it with a number that means something, look at its mistakes, and let the mistakes decide what comes next. In this note we do that with 5000 real emails.

## From an email to a vector

A learning algorithm needs numbers. The simplest translation is a fixed list of $n$ words, the *vocabulary*, and one feature per word: $x_j=1$ if the word occurs in the email and $x_j=0$ if it does not. With the vocabulary buy, discount, deal, andrew, now we get

| email | buy | discount | deal | andrew | now |
| --- | --: | --: | --: | --: | --: |
| Buy now at a great discount | 1 | 1 | 0 | 0 | 1 |
| Meeting Andrew now | 0 | 0 | 0 | 1 | 1 |
| Deal of the century | 0 | 0 | 1 | 0 | 0 |

The order of the words and the number of repetitions are lost. That is a lot to throw away, and it works surprisingly well all the same.

Our data are those of programming exercise 6, taken from the public SpamAssassin collection. Only the body of each email is used. All words are in lower case and cut down to their stem, so "guarantee" and "guaranteed" both become "guarante", and "money" becomes "monei". Every web address is replaced by the word "httpaddr", and every amount in dollars by "dollarnumb". The vocabulary was not invented at a desk. It consists of the 1899 stems that occur at least 100 times in the collection. The names people would think of first, such as "viagra", did not make the list.

We take 3000 emails for training, 1000 for validation, and leave the 1000 of the exercise's test set alone until the end. A little under a third of them are spam.

![Percentage of legitimate and spam emails that contain each of eleven words](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/11_words.svg)

More than half of the spam says "click", against one legitimate email in eighteen. "Wrote" appears in a third of the legitimate emails, because replies quote what somebody "wrote", and almost never in spam. Intuition is a poor guide here. "Now" sounds urgent, but it is only slightly more common in spam. A web address, which looks suspicious, is a sign of a *legitimate* email in this collection.

## A first model, by hand

*Naive Bayes* turns such percentages directly into a classifier. Take four training emails. "Buy deal" and "buy" are spam, "meeting" and "meeting deal" are not. The vocabulary is buy, deal, meeting.

For each class we estimate the probability that an email contains a given word. "Buy" occurs in 2 of 2 spam emails, which would make the probability 1. But two emails cannot prove that spam always says "buy". So we pretend to have seen one more email with the word and one without it. This is *Laplace smoothing*, and it gives $(2+1)/(2+2)=3/4$.

| class | buy | deal | meeting |
| --- | --: | --: | --: |
| spam | $3/4$ | $1/2$ | $1/4$ |
| legitimate | $1/4$ | $1/2$ | $3/4$ |

Now a new email arrives: "buy deal". The model assumes that within each class the words occur independently of one another, so probabilities multiply. A word that is present contributes $p$, and an absent one contributes $1-p$. Half of the training emails are spam, which is the first factor:

$$
\text{spam:}\quad \tfrac12\cdot\tfrac34\cdot\tfrac12\cdot\left(1-\tfrac14\right)=0.140625,
$$

$$
\text{legitimate:}\quad \tfrac12\cdot\tfrac14\cdot\tfrac12\cdot\left(1-\tfrac34\right)=0.015625.
$$

By Bayes' rule the probability of spam is the share of the first number in the total, $0.140625/0.15625=0.9$. The word "deal" is equally likely in both classes and changed nothing.

The word "naive" refers to the independence. In real text, "click" and "here" travel together, and the model counts them as two separate pieces of evidence. We will see what this does. For real emails one adds logarithms instead of multiplying, because a product of 1899 factors underflows to zero.

## Where do we stand?

Naive Bayes, trained on the 3000 emails, misjudges 51 of the 1000 validation emails. [Logistic regression](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/06_logistic_regression.md) on the same features, with $C=0.1$ in scikit-learn (that is $\lambda=10$, and from version 1.10 on it is written `alpha=10`), misjudges 22. Should we now collect more emails? The [learning curve](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/10_applying_machine_learning_advice.md) answers that. Up to 1600 emails, each point is an average over ten random subsets.

![Training and validation error of naive Bayes and logistic regression against the number of training emails](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/11_learning_curves.svg)

For naive Bayes the two curves have nearly met at 5 percent. Its assumption is too crude for this task, and more emails will not repair an assumption. Logistic regression still shows a gap, $0.6$ percent on the training set against $2.2$ percent on the validation set. More data should help, but the curve has become flat, so do not expect miracles.

A large data set pays off under two conditions. The features must contain enough information, and the model must be flexible enough to use it. For the first, ask whether a human expert could decide from $x$ alone. Nobody can guess the price of a house from its area, however many houses they have seen. If both conditions hold, flexibility keeps the bias low, the amount of data keeps the variance low, and which algorithm you choose matters less.

## Look at the mistakes

Of the 22 mistakes, 17 are spam that got through and 5 are legitimate emails that were blocked. Reading them is called *error analysis*, and it takes an hour. Sort them into groups and count.

One group stands out. Of the 17 missed spam emails, 13 contain a web address. The model has learned that "httpaddr" speaks for a legitimate email, and here this misleads it. So let us remove "httpaddr" and the other placeholders ("emailaddr", "number", "dollarnumb") and train again.

The result is 23 mistakes instead of 22. Five of the old ones are fixed and six new ones appear. The idea was plausible and wrong, and we learned that in a minute because there was a number to look at. The size of a group, 13 here, is only an upper limit on what a fix can achieve. A fix rarely catches the whole group, and it can break what used to work.

Is 23 really worse than 22? A count of 22 in 1000 has a standard error of about $\sqrt{1000\cdot0.022\cdot0.978}=4.6$, so one more mistake proves nothing. To compare two versions, look at the emails on which they disagree. Five against six is a draw. If you cannot tell two versions apart, keep the simpler one or get a larger validation set.

Do all this on the validation set. Once you have read the test emails and changed the filter because of them, they are no longer a test.

## When 99 percent is bad

A filter that is right on 99 percent of the emails sounds good. If only half a percent of them are spam, a "filter" that lets everything pass is right on 99.5 percent. The same trap awaits a cancer test when half a percent of the patients are ill. With such *skewed classes* accuracy hides exactly the failure we care about.

Give the rare class the label $y=1$ and count four cases:

| | actually 1 | actually 0 |
| --- | --: | --: |
| **predicted 1** | true positives, TP | false positives, FP |
| **predicted 0** | false negatives, FN | true negatives, TN |

Two questions matter. Of the emails we blocked, how many were spam? That is the *precision*. Of all the spam, how much did we catch? That is the *recall*:

$$
P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN}.
$$

For logistic regression $TP=296$, $FP=5$ and $FN=17$. The precision is $296/301=0.983$ and the recall $296/313=0.946$. The filter that lets everything pass has recall $0$, and the trick no longer works.

### Moving the threshold

Logistic regression returns a number $h_\theta(x)$ between 0 and 1. We flag an email if it reaches a threshold, by habit $0.5$. A higher threshold means that we block only when we are very sure.

![Precision, recall and F1 against the threshold, and precision against the share of spam](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/11_threshold.svg)

Recall can only fall as the threshold rises, since fewer emails are flagged. Precision usually rises, but this is not guaranteed. The example at the end of this note has ten emails, and its two highest-ranked negatives survive every reasonable threshold. There precision falls from $0.75$ to $0.60$ to $0.33$ as the threshold goes from $0.35$ to $0.5$ to $0.8$.

To compare filters it is convenient to have one number. The plain average will not do, because flagging everything has recall 1 and gets an average of at least $0.5$. The harmonic mean is small as soon as one of the two is small:

$$
F_1=\frac{2}{1/P+1/R}=\frac{2PR}{P+R}=\frac{2TP}{2TP+FP+FN}.
$$

The last form follows by inserting the definitions. It is still defined when nothing is flagged, while $P$ is then $0/0$. At threshold $0.5$ our filter has $F_1=592/614=0.964$. The best value on the validation set is $0.976$, at a threshold near $0.38$. Only thresholds equal to one of the scores need to be tried, since nothing changes in between.

Now that the threshold is fixed, we use the test set for the first time. With $0.38$ the filter catches 305 of 308 spam emails and blocks 7 of 692 legitimate ones, so $F_1=0.984$.

### What F1 does not know

$F_1$ treats both mistakes alike. For a spam filter, losing a job offer is worse than seeing one more advertisement. If you can put a price on the mistakes, use it. Let a blocked legitimate email cost 9 and a missed spam email 1, and let $p$ be the probability of spam. Blocking costs $9(1-p)$ on average and letting it pass costs $p$. So block if $9(1-p)\leq p$, that is if $p\geq0.9$.

$F_1$ also depends on how common spam is. Our filter catches 94.6 percent of the spam and blocks 5 of 687 legitimate emails, or 0.73 percent. In a mailbox where only 1 percent is spam, 10 000 emails contain 100 spam emails. We catch about 95 of them and block $9900\cdot0.0073\approx72$ good ones. The precision has dropped from $0.98$ to $0.57$ without any change in the filter. The right panel of the figure shows the whole curve. Validate on data with the class proportions that the filter will meet, or convert.

## Can the probabilities be trusted?

The rule $p\geq0.9$ is only as good as $p$. A model is *calibrated* if, among all emails to which it gives about 80 percent, about 80 percent are spam. In the figure each disc is a group of validation emails with similar predictions, and the label is their number. A calibrated model lies on the diagonal.

![Predicted probability against the actual fraction of spam for logistic regression and naive Bayes](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/11_calibration.svg)

Logistic regression with this strong penalty is too modest. All 62 emails with $p$ between $0.7$ and $0.9$ are spam. The rule $p\geq0.9$ lets them pass and costs 91 in total, while the threshold $0.71$ would cost 29.

Naive Bayes errs in the other direction. It gives 958 of the 1000 emails a probability below $0.01$ or above $0.99$, and is wrong on 36 of these. This is the price of counting "click" and "here" twice. Its decisions are usable, its probabilities are not.

A single number for the quality of probabilities is the *Brier score*, the mean of $(p-y)^2$. It rewards honesty: if spam has the true probability $q$, the expected score of the answer $p$ is

$$
q(1-p)^2+(1-q)p^2=(p-q)^2+q(1-q),
$$

which is smallest at $p=q$. For $q=0.6$ the boastful answer $0.9$ gets $0.33$ and the honest one $0.24$. On the validation set logistic regression scores $0.018$ and naive Bayes $0.047$. If you need better probabilities, fit a correction on data that were not used for training. Scikit-learn does this with `CalibratedClassifierCV`.

## Leaks

The validation error is believable only if the validation emails are news to the model. Two checks are easily forgotten.

The first concerns copies. Spam is sent in bulk. Of our 1000 validation emails, 117 have exactly the same features as some training email, and the filter gets every one of them right. On the 883 others the error is $2.5$ percent and not $2.2$. Put copies, and all emails of one campaign or one conversation, into the same set. If the filter is to work next month, validate on emails that are newer than the training emails.

The second concerns everything that is learned from data, including the vocabulary. If it is chosen by looking at all emails, the validation emails have had a say in it. That is a small sin here, because the labels were not used. Picking the 100 words that separate the classes best on *all* emails would be a serious one. In scikit-learn put the `CountVectorizer` and the classifier into one pipeline, and cross-validation will repeat both steps in every fold.

## Try it

The script checks the naive Bayes calculation and then tries thresholds on ten invented scores.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import BernoulliNB

# Part 1: a spam filter small enough to check by hand.
emails = ["buy deal", "buy", "meeting", "meeting deal"]
spam = np.array([1, 1, 0, 0])
vectorizer = CountVectorizer(binary=True, vocabulary=["buy", "deal", "meeting"])
X = vectorizer.fit_transform(emails).toarray()
print("feature vectors:\n", X)

# Share of emails in each class that contain a word, with one imaginary email
# that has it and one that lacks it (Laplace smoothing).
word_given = np.array(
    [(X[spam == c].sum(0) + 1) / (sum(spam == c) + 2) for c in (0, 1)]
)
new = vectorizer.transform(["buy deal"]).toarray()[0]
# Present words count with p, absent words with 1 - p; both classes have prior 1/2.
joint = 0.5 * np.prod(np.where(new == 1, word_given, 1 - word_given), axis=1)
posterior = joint / joint.sum()
print(f"P(spam | 'buy deal') = {posterior[1]:.3f}")
np.testing.assert_allclose(posterior, [0.1, 0.9])
np.testing.assert_allclose(
    BernoulliNB().fit(X, spam).predict_proba([new])[0], posterior
)

# Part 2: ten validation emails, each with its label and its score.
label = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 1])
score = np.array([0.1, 0.4, 0.35, 0.8, 0.45, 0.05, 0.6, 0.9, 0.75, 0.85])
print("threshold  TP FP FN  precision  recall     F1")
for threshold in (0.35, 0.5, 0.8):
    flagged = score >= threshold
    tp = np.sum(flagged & (label == 1))
    fp = np.sum(flagged & (label == 0))
    fn = np.sum(~flagged & (label == 1))
    f1 = 2 * tp / (2 * tp + fp + fn)
    print(f"{threshold:9.2f}  {tp:2d} {fp:2d} {fn:2d}", end="")
    print(f"  {tp / (tp + fp):9.4f}  {tp / (tp + fn):6.4f} {f1:6.4f}")
    np.testing.assert_allclose(f1, f1_score(label, flagged))

# Only thresholds equal to a score can change the set of flagged emails.
best = max(np.unique(score), key=lambda t: f1_score(label, score >= t))
print("best threshold on these ten:", best)
assert best == 0.35
```

## Questions

**1.** In the hand example half of the emails were spam. What does the filter say about "buy deal" in a mailbox where only 10 percent are spam?

<details>
<summary>Answer</summary>

The words are $0.28125/0.03125=9$ times as likely in spam as in legitimate email. The odds of spam before reading are $0.1/0.9=1/9$. Multiplying gives odds of $1$, so the probability is $0.5$. The evidence is the same and the starting point is different. This conversion assumes that spam itself has not changed its vocabulary.

</details>

**2.** A test for a disease has recall 0.9 and wrongly alarms 1 percent of the healthy. Of 10 000 people, 100 are ill. What are the precision and $F_1$? What is the accuracy, and how does it compare with declaring everybody healthy?

<details>
<summary>Answer</summary>

$TP=90$, $FN=10$ and $FP=99$. The precision is $90/189=0.476$ and $F_1=180/289=0.623$. The accuracy is $1-109/10000=98.91$ percent, lower than the 99 percent of the useless rule. For a first screening, where every alarm is followed by a better test, a precision of one half may be excellent.

</details>

**3.** Filter A has $P=0.5$ and $R=0.4$, filter B has $P=0.7$ and $R=0.1$, and filter C flags everything, with $P=0.02$ and $R=1$. Rank them by the average and by $F_1$.

<details>
<summary>Answer</summary>

The averages are $0.45$, $0.40$ and $0.51$, so the useless filter C wins. $F_1$ gives $0.444$, $0.175$ and $0.039$, and puts A first and C last.

</details>

**4.** Two models judge one spam and one legitimate email. The first gives the probabilities $0.51$ and $0.49$, the second $0.99$ and $0.01$. Compare their accuracy, Brier score and mean logistic cost.

<details>
<summary>Answer</summary>

Both have accuracy 1 and $F_1=1$. The Brier scores are $0.49^2=0.2401$ and $0.01^2=0.0001$. The logistic costs are $-\log0.51=0.673$ and $-\log0.99=0.010$. The thresholded numbers cannot see that the second model knows more.

</details>

## Reference

These notes follow Andrew Ng's course [Machine Learning](https://www.coursera.org/learn/machine-learning), offered by Stanford University on Coursera. The emails are those of programming exercise 6, which is [solved in this repository](https://github.com/djeada/Stanford-Machine-Learning/blob/main/src/exercise_6/src/main.ipynb) with a support vector machine. They were taken from the [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/).
