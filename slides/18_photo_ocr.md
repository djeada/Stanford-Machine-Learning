# Application Example - Photo OCR

You photograph a street and want to find the picture again later by typing the name of a shop. For this the computer has to read the sign in the photo. Reading a scanned page is an old and largely solved problem. A sign in a photo is harder. It may be anywhere, in any font and color, half in the shadow, between windows and lamp posts.

No single method from the previous notes does this. But we can cut the problem into pieces that they can solve: find the text, separate its characters, name each one. Such a chain is called a *pipeline*, and most practical systems that use machine learning are built like this. The course uses photo OCR (*optical character recognition*) to teach three things that apply to all of them: how to search with a classifier, how to manufacture training data, and how to find out which part of the chain deserves your next month of work.

## The pipeline

Here is a small complete system at work. The photo is artificial, a word drawn on a blotchy background, as are all pictures in this note.

![A picture of the word ANTIQUE, the map of text windows, the cuts between the letters and the recognized letters](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/18_pipeline.svg)

Each stage is an ordinary classifier, here a neural network with 60 hidden units, and each answers a simple question about a small patch of the picture. The next figure shows some of the patches they were trained on.

![Training patches for the three classifiers: text or not, gap or not, and letters](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/18_patches.svg)

## Finding the text with a sliding window

Start with an easier task: find pedestrians. All pedestrians have roughly the same proportions. Collect patches of 82 by 36 pixels, some that show a pedestrian ($y=1$) and some that do not ($y=0$), and train a classifier. Then put a window of this size in the upper left corner of the photo, classify what is in it, move it a few pixels to the right, classify again, and so on through the whole picture. People nearer to the camera are larger. So repeat the search with larger windows, and shrink each patch to 82 by 36 before classifying it.

The distance between neighboring positions is called the *step* or *stride*. A window of height $h$ and width $w$ with stride $s$ fits into a picture of height $H$ and width $W$

$$
\left(\left\lfloor\frac{H-h}s\right\rfloor+1\right)\left(\left\lfloor\frac{W-w}s\right\rfloor+1\right)
$$

times, where $\lfloor\ \rfloor$ means rounding down. Our pictures have 96 by 240 pixels. With windows of 28 by 28 and stride 4 there are $18\cdot54=972$ positions. With stride 1 there would be $69\cdot213=14697$. For a photo with 12 million pixels and several window sizes the number runs into millions, so the classifier must be fast, and it must be right nearly always. If it raises one false alarm in a thousand patches, a million patches give a thousand false alarms.

Text differs from pedestrians in one respect. It comes in all lengths, so no single window fits a word. The classifier therefore only says whether a small window contains *some* text. The black and white map above shows its answers. Then come a few simple steps without any learning. Widen each white spot to the left and right, so that spots with small gaps between them merge into one. Draw a box around each connected region, and discard boxes of the wrong shape, for example those that are taller than wide. Our system simply keeps the largest region.

## Cutting between the characters

Within the box we only need to search in one direction. A window as high as the line slides from left to right, and a second classifier says whether there is a gap between two characters *in its middle*. The green curve in the figure is its answer. We cut at the peaks.

One could instead look for columns without any ink. That fails as soon as letters touch, as they do in many fonts, or if a shadow falls on the sign.

The third classifier gets one piece at a time and names the letter. We gave it a 27th class for "nothing there", so that superfluous pieces beside the word do no harm.

## Manufacturing training data

The classifiers above were trained on thousands of letters, and nobody had to collect or label them. A program drew random words in eight fonts, put them on random backgrounds, and changed brightness, contrast and sharpness. Since it knew what it was drawing, the labels came for free. This is *artificial data synthesis*.

The second way is to take real labeled examples and distort them. A slightly shifted or slanted A is still an A. For speech, one can add the noise of a crowd or of a bad telephone line to clean recordings.

The distortions must be of the kind that occurs in reality. We tested this. We took 26 letters in eight fonts, 208 clean pictures, and made copies in two ways. One adds a little random noise to each pixel. The other shifts the letter, shades the background, and varies contrast and blur.

![Accuracy with two kinds of artificial copies, and words read correctly as stages are replaced by perfect ones](https://github.com/djeada/Stanford-Machine-Learning/raw/refs/heads/main/slides/resources/plots/18_results.svg)

With pixel noise the share of correctly read letters stays at 58 percent, whether we make one copy of each letter or 64. The network learns nothing from them that it did not know. With realistic distortions it rises from 56 to 83 percent.

Two checks should come first. Make sure with a [learning curve](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/10_applying_machine_learning_advice.md) that the classifier has low bias, or more data will not help. And ask how long it would take to get ten times as much *real* data. If labeling a letter takes 10 seconds, 1000 letters take less than three hours. People often work for weeks on algorithms before they think of this.

When you distort, split first and distort afterwards. If copies of the same original get into both the training and the test set, the test is worthless.

## Which part to improve?

A word is read correctly only if all stages succeed. If detection works in 90 percent of the photos, segmentation in 95 percent of those, and recognition of all letters in 98 percent of those, then

$$
0.90\cdot0.95\cdot0.98=0.838 .
$$

The word "those" matters. Each rate has to be measured on what the stage before it delivers. A recognizer tested on neatly cropped letters will do worse on what the segmenter hands it.

Errors within a stage pile up too. If each letter is read correctly with probability $0.98$, independently of the others, a word of ten letters comes out right with probability $0.98^{10}=0.82$.

*Ceiling analysis* finds the stage that costs most. Take a set of test photos and measure the whole system. Then replace the first stage by the truth: mark the text by hand, let the rest run, and measure again. Next, provide the correct cuts as well, and so on. We did this with 300 photos. In the figure, the blue bars belong to a system trained on 2500 words.

| | words right | gain |
| --- | --: | --: |
| the system alone | 63% | |
| with perfect detection | 70% | 7 |
| with perfect cuts, too | 88% | 18 |
| with perfect reading, too | 100% | 12 |

Even a perfect text detector would bring only 7 points. Whoever spends months on it cannot gain more. The cuts and the letters are where the errors are.

A ceiling is what a *perfect* stage would bring. It does not say how hard it is to get closer. So we made the experiment, and trained the stages with four times as many artificial words. With only the detector retrained the system reads 65 percent, with only the segmenter 67, and with only the recognizer 74. The segmenter had more room for improvement, but the recognizer improved more easily. With all three retrained the system reaches 85 percent. That is more than the separate gains suggest, since a word is only counted when *every* stage gets it right.

With 300 photos these percentages are uncertain by two or three points. A gain of 2 points could be luck.

## Counting errors

"Words right" is a strict measure, because ANTIOUE counts as much as XXXX. A finer one is the *edit distance*, the smallest number of letters that must be inserted, deleted or replaced to turn one word into the other. Divided by the length of the true word it is the *character error rate*. If GATE is read as GTE, one letter was lost, and the rate is $1/4$. If CAT is read as CUTS, one was replaced and one added, and the rate is $2/3$. In our system the errors add up to 14 percent of the letters before the extra training and 5 percent after.

The detector is judged by its boxes. The usual measure of agreement is the area of the overlap divided by the area covered by the two boxes together, called *intersection over union*. Two squares of side 4, shifted against each other by 2, overlap in an area of 8 and together cover $16+16-8=24$. The value is $1/3$. Often a box counts as correct from $0.5$ on. The same measure removes duplicates. If two boxes with high scores overlap that much, only the better one is kept.

## Try it

The script is a pipeline of two stages for house numbers. It uses real handwritten digits, puts four of them side by side, sometimes touching, and cuts where a column is empty. Then it performs a ceiling analysis.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Handwritten digits of 8 by 8 pixels. Some are kept away from the classifier.
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.images, digits.target, test_size=0.4, random_state=0, stratify=digits.target
)
reader = KNeighborsClassifier(3).fit(X_train.reshape(-1, 64), y_train)
rng = np.random.default_rng(0)


def house_number():
    """Four unseen digits side by side, sometimes so close that they touch."""
    chosen = rng.integers(len(X_test), size=4)
    parts = []
    for i in chosen:
        parts += [X_test[i], np.zeros((8, rng.integers(0, 3)))]
    return np.hstack(parts), X_test[chosen], y_test[chosen]


def segment(strip):
    """Stage 1: cut wherever a column is empty, and center each piece in 8 columns."""
    ink = np.r_[0, strip.any(axis=0), 0]
    starts, ends = np.flatnonzero(np.diff(ink) == 1), np.flatnonzero(np.diff(ink) == -1)
    wide = np.pad(strip, ((0, 0), (4, 4)))
    middles = (starts + ends) // 2 + 4
    return np.array([wide[:, m - 4 : m + 4] for m in middles])


def read(pieces):  # Stage 2: one digit at a time
    return "".join(map(str, reader.predict(pieces.reshape(-1, 64))))


whole = by_hand = 0
for trial in range(1000):
    strip, pieces, truth = house_number()
    truth = "".join(map(str, truth))
    whole += read(segment(strip)) == truth
    by_hand += read(pieces) == truth  # what if somebody else did the cutting?
    if trial < 3:
        print("truth", truth, " found", read(segment(strip)))

p = reader.score(X_test.reshape(-1, 64), y_test)
print(f"single digits right:       {p:.1%}   (to the power 4: {p**4:.1%})")
print(f"numbers right, cut by us:  {by_hand / 1000:.1%}")
print(f"numbers right, whole chain: {whole / 1000:.1%}")
assert whole < by_hand and abs(by_hand / 1000 - p**4) < 0.03
```

A single digit is right in 98.6 percent of the cases. Four in a row are right in about 95 percent if we do the cutting. The whole chain manages only 87. The simple cutting rule causes most of the errors, since it cannot separate digits that touch. More training data for the digits would not change that.

## Where this ends

Our pictures are far simpler than real photos. The text is horizontal, has nearly the same size everywhere and consists of capital letters, and the test pictures come from the same program as the training pictures. A system trained this way will be disappointed by real streets. Artificial data have to be checked against real ones, and the final test must use real photos only.

Ceiling analysis needs a pipeline with separate parts and a truth for each of them. Modern systems for reading text often have no such parts. A single network takes the picture of a whole line and outputs the letters, without deciding on cuts first. This avoids errors that come from a wrong early decision, but it needs more data, and there is less to look at when it fails. The question behind the analysis remains good for any system made of parts: before you improve one, find out what a perfect one would be worth.

## Questions

**1.** You search a photo of 600 by 800 pixels with windows of 82 by 36 and a stride of 8. How many patches is that? The classifier is right on 99.9 percent of patches without a pedestrian. How many false alarms do you expect in an empty street?

<details>
<summary>Answer</summary>

There are $(\lfloor518/8\rfloor+1)(\lfloor764/8\rfloor+1)=65\cdot96=6240$ patches. One in a thousand is wrong, so about 6 false alarms, for a single window size. Accuracy is a misleading measure when almost all patches are negative. Look at [precision and recall](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/11_machine_learning_system_design.md).

</details>

**2.** A pipeline has an overall accuracy of 72 percent. With perfect detection it has 89, with perfect segmentation in addition 90, and with perfect recognition 100. Two engineers want to spend half a year on segmentation. What do you say?

<details>
<summary>Answer</summary>

The best they can reach is one point. Detection is worth up to 17 points and recognition up to 10. Before deciding, look at what detection gets wrong and whether it seems curable. These are the numbers that Andrew Ng uses in his lecture.

</details>

**3.** Does the gain attributed to a stage depend on the order in which the stages are made perfect?

<details>
<summary>Answer</summary>

Yes. Suppose detection and segmentation each fail in the same 10 percent of the photos. Perfect detection alone brings nothing, because these photos still fail in the second stage, and the 10 points are credited to segmentation. In the other order it would be the detector that gets the credit. The usual order follows the pipeline, since a later stage cannot be given the truth in a meaningful way while the earlier one looks at the wrong place.

</details>

**4.** To get more training data for letters, someone mirrors every letter left to right, which has worked well for photos of cats. What happens?

<details>
<summary>Answer</summary>

A mirrored cat is a cat. A mirrored A, H, I, M, O, T, U, V, W, X or Y is still the same letter, at least without serifs and slant. But a mirrored E, R or S never occurs on a sign, and a mirrored lower-case b *is* a d and gets the wrong label. A distortion is allowed only if it keeps the label and could occur in reality.

</details>

## Reference

The outline, the pedestrians and the ceiling analysis follow the lectures of Andrew Ng's [Machine Learning course](https://www.coursera.org/learn/machine-learning) at Stanford and Coursera. The complete system behind the figures is in [18_photo_ocr.py](https://github.com/djeada/Stanford-Machine-Learning/blob/main/slides/resources/18_photo_ocr.py). The digits in the example come with scikit-learn.
