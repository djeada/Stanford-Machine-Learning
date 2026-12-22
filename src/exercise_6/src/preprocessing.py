"""Reading the data of exercise 6, and turning an email into a feature vector."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io


def read_data(
    path: Path, column_names: tuple[str, ...] = ("X", "y")
) -> tuple[np.ndarray, ...]:
    """Read variables from a MATLAB file. A single column becomes a flat vector."""
    raw_data = scipy.io.loadmat(path)
    columns = (raw_data[name] for name in column_names)
    return tuple(c.ravel() if c.shape[1] == 1 else c for c in columns)


@dataclass
class ClassifiedData:
    """The examples of the two classes, separated."""

    positive: np.ndarray
    negative: np.ndarray

    @classmethod
    def from_data(cls, x: np.ndarray, y: np.ndarray) -> "ClassifiedData":
        y = np.ravel(y)
        return cls(x[y == 1], x[y == 0])


def read_vocabulary(path: Path) -> list[str]:
    """Read lines such as "86<tab>anyon" and return the words in their order."""
    return [line.split("\t")[1] for line in Path(path).read_text().splitlines()]


class WordCleaner:
    """Lower-case a text and replace what is different in every email by a fixed word."""

    # HTML tags go first. In <a href=http://...> the pattern for web addresses would
    # otherwise swallow the closing bracket, and the tag would stay in the text.
    REPLACEMENTS = (
        (r"<[^<>]+>", " "),  # HTML tags
        (r"https?://\S*", "httpaddr"),
        (r"\S+@\S+", "emailaddr"),
        (r"[0-9]+", "number"),
        (r"[$]+", "dollar"),
    )

    def clean(self, text: str) -> str:
        text = text.lower()
        for pattern, replacement in self.REPLACEMENTS:
            text = re.sub(pattern, replacement, text)
        return text


class PorterStemmer:
    """Cut English words down to their stem, so that "includes" and "including" agree.

    This is the algorithm of M. F. Porter, "An algorithm for suffix stripping" (1980),
    with the two small changes of his own later program ("bli" and "logi" in step 2).
    The vocabulary of the exercise was made with it. The result need not be a word:
    "anyone" becomes "anyon".
    """

    STEP_2 = (
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
        ("izer", "ize"), ("bli", "ble"), ("alli", "al"), ("entli", "ent"), ("eli", "e"),
        ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"), ("ator", "ate"),
        ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
        ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"), ("logi", "log"),
    )  # fmt: skip
    STEP_3 = (
        ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
        ("ful", ""), ("ness", ""),
    )  # fmt: skip
    STEP_4 = tuple(
        (suffix, "")
        for suffix in [
            "ement",
            "ance",
            "ence",
            "able",
            "ible",
            "ment",
            "ant",
            "ent",
            "ism",
            "ate",
            "iti",
            "ous",
            "ive",
            "ize",
            "al",
            "er",
            "ic",
            "ou",
        ]
    )

    @staticmethod
    def _shape(word: str) -> str:
        """Write c for each consonant and v for each vowel; y after a consonant is a vowel."""
        shape = ""
        for letter in word:
            vowel = letter in "aeiou" or (letter == "y" and shape.endswith("c"))
            shape += "v" if vowel else "c"
        return shape

    def _measure(self, stem: str) -> int:
        """How often a vowel is followed by a consonant, roughly the number of syllables."""
        return self._shape(stem).count("vc")

    def _is_short(self, stem: str) -> bool:
        """Does it end like "hop", with consonant, vowel, consonant (not w, x or y)?"""
        return self._shape(stem).endswith("cvc") and stem[-1] not in "wxy"

    def _replace(
        self, word: str, rules: Sequence[tuple[str, str]], minimum: int
    ) -> str:
        """Apply the rule with the longest matching suffix if enough of the word is left."""
        for suffix, replacement in sorted(rules, key=lambda rule: -len(rule[0])):
            if word.endswith(suffix):
                stem = word.removesuffix(suffix)
                return stem + replacement if self._measure(stem) >= minimum else word
        return word

    def stem(self, word: str) -> str:
        if len(word) <= 2:
            return word

        # Step 1: plurals, -ed and -ing, and y at the end.
        if word.endswith(("sses", "ies")):
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word.endswith("eed"):
            if self._measure(word[:-3]) > 0:
                word = word[:-1]
        else:
            for suffix in ("ed", "ing"):
                stem = word.removesuffix(suffix)
                if stem != word and "v" in self._shape(stem):
                    word = self._repair(stem)
                    break
        if word.endswith("y") and "v" in self._shape(word[:-1]):
            word = word[:-1] + "i"

        # Steps 2 to 4: longer endings, one layer at a time.
        word = self._replace(word, self.STEP_2, 1)
        word = self._replace(word, self.STEP_3, 1)
        if word.endswith(("sion", "tion")):
            word = word[:-3] if self._measure(word[:-3]) > 1 else word
        else:
            word = self._replace(word, self.STEP_4, 2)

        # Step 5: a last e, and a double l.
        if word.endswith("e"):
            stem = word[:-1]
            if self._measure(stem) > 1 or (
                self._measure(stem) == 1 and not self._is_short(stem)
            ):
                word = stem
        if word.endswith("ll") and self._measure(word) > 1:
            word = word[:-1]
        return word

    def _repair(self, stem: str) -> str:
        """Tidy up what is left after -ed or -ing: "hopp" -> "hop", "fil" -> "file"."""
        if stem.endswith(("at", "bl", "iz")):
            return stem + "e"
        double = len(stem) > 1 and stem[-1] == stem[-2] and self._shape(stem)[-1] == "c"
        if double and stem[-1] not in "lsz":
            return stem[:-1]
        if self._measure(stem) == 1 and self._is_short(stem):
            return stem + "e"
        return stem


class Tokenizer:
    """Split a cleaned text into stems and look them up in the vocabulary."""

    SEPARATORS = re.compile(r"[\s@$/#.\-:&*+=\[\]?!(){},'\">_<;%]+")

    def __init__(self, vocabulary: Sequence[str]):
        self.index = {word: i for i, word in enumerate(vocabulary)}
        self.stemmer = PorterStemmer()

    def stems(self, content: str) -> list[str]:
        words = (re.sub("[^a-zA-Z0-9]", "", w) for w in self.SEPARATORS.split(content))
        return [self.stemmer.stem(word) for word in words if word]

    def tokenize(self, content: str) -> list[int]:
        """The positions in the vocabulary, counted from 0. Unknown words are left out."""
        return [self.index[stem] for stem in self.stems(content) if stem in self.index]


def extract_features(tokens: Sequence[int], num_words: int) -> np.ndarray:
    """A vector with a 1 for every vocabulary word that occurs, and 0 elsewhere."""
    features = np.zeros(num_words)
    features[np.asarray(tokens, dtype=int)] = 1
    return features
