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
