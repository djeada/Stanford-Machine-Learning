"""A small but complete photo OCR system for note 18, and its figures (about two minutes).

All photos are synthetic: words drawn with the fonts that come with Matplotlib on
uneven, noisy backgrounds with some boards and posts that are not text.
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter, label
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import itertools

from mlviz import C, save, use_style

FONTS = Path(mpl.get_data_path()) / "fonts/ttf"
FACES = ["DejaVuSans", "DejaVuSans-Bold", "DejaVuSerif", "DejaVuSerif-Bold"]
FACES += ["DejaVuSansMono", "DejaVuSans-Oblique", "STIXGeneral", "STIXGeneralBol"]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ "  # the last means "nothing"
WORDS = """ANTIQUE MALL BAKERY HOTEL OPEN PHARMACY BOOKS COFFEE GARAGE MUSEUM THEATRE EXIT
PIZZA FLOWERS JEWELRY MARKET SCHOOL LIBRARY TICKETS PARKING QUEEN KIOSK VIDEO BANK TAXI
CINEMA GALLERY BICYCLES WINES FISH"""
WORDS = WORDS.split()
SHAPE = (96, 240)
WIN = 28  # side of the window for text detection
H, W = 32, 20  # window for finding the gaps between characters


# ---------------------------------------------------------------- drawing photos


def draw_word(word, face, size):
    """Ink (0 to 1) of a word and the columns at which its characters meet."""
    font = ImageFont.truetype(str(FONTS / f"{face}.ttf"), size)
    left, top, right, bottom = font.getbbox(word)
    image = Image.new("L", (right - left + 4, bottom - top), 0)
    ImageDraw.Draw(image).text((2 - left, -top), word, fill=255, font=font)
    cuts = [2 - left + font.getlength(word[:i]) for i in range(len(word) + 1)]
    cuts[0], cuts[-1] = 2, image.width - 2
    return np.asarray(image) / 255, np.array(cuts)


def background(rng, shape=SHAPE):
    rows, columns = np.mgrid[: shape[0], : shape[1]]
    shade = 0.72 + rng.uniform(-0.2, 0.2) * (columns / shape[1] - 0.5)
    shade = shade + rng.uniform(-0.2, 0.2) * (rows / shape[0] - 0.5)
    return shade + 0.9 * gaussian_filter(rng.normal(size=shape), 5)


def photo(rng, word=None):
    """A gray picture, the word on it, its box and the cuts between the characters."""
    word = word or str(rng.choice(WORDS))
    image = background(rng)
    ink, cuts = draw_word(word, rng.choice(FACES), int(rng.integers(20, 27)))
    h, w = ink.shape
    r, c = rng.integers(8, 88 - h), rng.integers(4, 236 - w)
    image[r : r + h, c : c + w] -= rng.uniform(0.25, 0.5) * ink
    for _ in range(4):  # boards and posts, but not across the word
        a, b = rng.permutation([rng.integers(3, 8), rng.integers(20, 70)])
        y, x = rng.integers(0, 84), rng.integers(0, 220)
        if y + a < r - 3 or y > r + h + 3 or x + b < c - 3 or x > c + w + 3:
            image[y : y + a, x : x + b] -= rng.uniform(0.15, 0.4)
    image = gaussian_filter(image, rng.uniform(0.3, 0.9)) + rng.normal(0, 0.03, SHAPE)
    return np.clip(image, 0, 1), word, (r, c, r + h, c + w), cuts + c


def normalize(patches):
    flat = patches.reshape(len(patches), -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return flat / (flat.std(axis=1, keepdims=True) + 0.02)


def cut_out(image, r, c, h, w):
    """A window that may stick out of the picture; the edge is repeated there."""
    rows = np.clip(np.arange(r, r + h), 0, image.shape[0] - 1)
    columns = np.clip(np.arange(c, c + w), 0, image.shape[1] - 1)
    return image[np.ix_(rows, columns)]


def character(image, center, left, right):
    """The character between two cuts, in the middle of a square of 16 by 16 pixels."""
    left, right = round(left), round(right)
    patch = cut_out(image, center - H // 2, (left + right) // 2 - H // 2, H, H).copy()
    inside = np.arange(H) + (left + right) // 2 - H // 2
    outside = (inside < left) | (inside >= right)
    if outside.any() and not outside.all():
        patch[:, outside] = np.median(patch)
    return patch.reshape(16, 2, 16, 2).mean(axis=(1, 3))


# ---------------------------------------------------------------- training


def training_sets(rng, count):
    text, gap, letter = ([], []), ([], []), ([], [])
    for _ in range(count):
        word = "".join(rng.choice(list(LETTERS[:26]), rng.integers(3, 9)))
        image, word, (r0, c0, r1, c1), cuts = photo(rng, word)
        center = (r0 + r1) // 2
        for _ in range(6):  # text or not?
            inside = rng.random() < 0.4
            r = (
                center - WIN // 2 + rng.integers(-3, 4)
                if inside
                else rng.integers(0, SHAPE[0] - WIN)
            )
            c = (
                rng.integers(c0, max(c1 - WIN, c0 + 1))
                if inside
                else rng.integers(0, SHAPE[1] - WIN)
            )
            off = abs(r + WIN / 2 - center)
            overlap = min(c + WIN, c1) - max(c, c0)
            if off <= 5 and overlap >= WIN * 0.6:
                text[1].append(1)
            elif off >= 14 or overlap <= 4:
                text[1].append(0)
            else:
                continue  # neither one nor the other
            text[0].append(cut_out(image, r, c, WIN, WIN))
        shifted = center + int(rng.integers(-2, 3))
        middles = cuts[:-1] + np.diff(cuts) * rng.uniform(0.25, 0.75, len(word))
        for position, target in [(q, 1) for q in cuts] + [(q, 0) for q in middles]:
            q = round(position + target * rng.uniform(-1, 1))
            gap[0].append(cut_out(image, shifted - H // 2, q - W // 2, H, W))
            gap[1].append(target)
        for name, left, right in zip(word, cuts, cuts[1:]):
            left, right = left + rng.uniform(-1.5, 1.5), right + rng.uniform(-1.5, 1.5)
            letter[0].append(character(image, shifted, left, right))
            letter[1].append(LETTERS.index(name))
        for end, side in ((cuts[0], -1), (cuts[-1], 1)):  # beside the word
            a, b = end + side * rng.uniform(0, 2), end + side * rng.uniform(6, 24)
            letter[0].append(character(image, shifted, min(a, b), max(a, b)))
            letter[1].append(26)
    return [(normalize(np.array(X)), np.array(y)) for X, y in (text, gap, letter)]


def network(units):
    return MLPClassifier(
        units, alpha=1e-2, max_iter=40, early_stopping=True, random_state=0
    )


def train(seed=0, count=2500):
    sets = training_sets(np.random.default_rng(seed), count)
    return [network(60).fit(X, y) for X, y in sets]


# ---------------------------------------------------------------- the pipeline


def text_map(image, detector, stride=4):
    windows = sliding_window_view(image, (WIN, WIN))[::stride, ::stride]
    grid = windows.shape[:2]
    p = detector.predict_proba(normalize(windows.reshape(-1, WIN, WIN)))[:, 1]
    return p.reshape(grid)


def detect(image, detector, stride=4):
    p = text_map(image, detector, stride)
    regions, _ = label(binary_dilation(p > 0.5, np.ones((1, 5))))
    best, box = 0, (34, 60, 62, 180)
    for number, part in enumerate(find_objects(regions), 1):
        inside = (regions[part] == number) & (p[part] > 0.5)
        if inside.sum() > best:
            best = inside.sum()
            r, c = np.nonzero(inside)
            weight = p[part][inside]
            r0 = round(stride * (part[0].start + np.average(r, weights=weight)))
            c0, c1 = (
                stride * (part[1].start + c.min()),
                stride * (part[1].start + c.max()),
            )
            box = (r0, c0, r0 + WIN, c1 + WIN)
    return box


def segment(image, box, splitter):
    r0, c0, r1, c1 = box
    center = (r0 + r1) // 2
    columns = np.arange(c0 - 4, c1 + 5)
    windows = np.array(
        [cut_out(image, center - H // 2, q - W // 2, H, W) for q in columns]
    )
    p = splitter.predict_proba(normalize(windows))[:, 1]
    smooth = np.convolve(np.pad(p, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    cuts = []
    for i in np.argsort(-smooth):
        if smooth[i] < 0.5:
            break
        if all(abs(columns[i] - q) >= 6 for q in cuts):
            cuts.append(int(columns[i]))
    return np.sort(cuts), columns, smooth


def recognize(image, box, cuts, reader):
    center = (box[0] + box[2]) // 2
    pairs = [(a, b) for a, b in itertools.pairwise(cuts) if b - a <= 34]
    if not pairs:
        return ""
    crops = np.array([character(image, center, a, b) for a, b in pairs])
    return "".join(LETTERS[k] for k in reader.predict(normalize(crops))).strip()


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, p in enumerate(a, 1):
        above, row = row, [i]
        for j, q in enumerate(b, 1):
            row.append(min(above[j] + 1, row[-1] + 1, above[j - 1] + (p != q)))
    return row[-1]


def ceiling(models, photos):
    """Share of words read correctly while more and more stages are done by hand."""
    detector, splitter, reader = models
    right, edits = np.zeros(4), np.zeros(4)
    for image, word, true_box, true_cuts in photos:
        box = detect(image, detector)
        center = (true_box[0] + true_box[2]) // 2
        true_box = (center - 14, true_box[1], center + 14, true_box[3])
        texts = [
            recognize(image, box, segment(image, box, splitter)[0], reader),
            recognize(image, true_box, segment(image, true_box, splitter)[0], reader),
            recognize(image, true_box, true_cuts, reader),
            word,
        ]
        right += [t == word for t in texts]
        edits += [edit_distance(word, t) for t in texts]
    return right / len(photos), edits / sum(len(p[1]) for p in photos)


# ---------------------------------------------------------------- figures


def clean_letters():
    """Every letter once in every font, dark gray on light gray."""
    out = []
    for face in FACES:
        for k in range(26):
            ink, cuts = draw_word(LETTERS[k], face, 23)
            page = np.full((60, 80), 0.72)
            r, c = 30 - ink.shape[0] // 2, 40 - ink.shape[1] // 2
            page[r : r + ink.shape[0], c : c + ink.shape[1]] -= 0.4 * ink
            out.append((page, k, (r + r + ink.shape[0]) // 2, cuts + c))
    return out


def noisy_copy(page, center, cuts, rng):
    """The same letter with a little noise in every pixel."""
    page = page + rng.normal(0, 0.03, page.shape)
    return character(page, center, *cuts)


def distorted_copy(page, center, cuts, rng):
    """The same letter as another photo might show it."""
    ink = (0.72 - page) / 0.4
    row, column = rng.integers(0, 20), rng.integers(0, 40)
    scene = (
        background(rng)[row : row + 60, column : column + 80]
        - rng.uniform(0.25, 0.5) * ink
    )
    scene = gaussian_filter(scene, rng.uniform(0.3, 0.9)) + rng.normal(
        0, 0.03, page.shape
    )
    cuts = cuts + rng.uniform(-1.5, 1.5, 2)
    return character(scene, center + int(rng.integers(-2, 3)), *cuts)


def synthesis(copies=(1, 4, 16, 64)):
    """Share of photographed letters read correctly after training on artificial copies."""
    X, y = training_sets(np.random.default_rng(7), 400)[2]
    X, y = X[y < 26], y[y < 26]
    letters, results = clean_letters(), {}
    for make in (noisy_copy, distorted_copy):
        rng = np.random.default_rng(3)
        results[make] = []
        for n in copies:
            sample = [make(p, m, q, rng) for p, _, m, q in letters for _ in range(n)]
            target = [k for _, k, _, _ in letters for _ in range(n)]
            model = MLPClassifier(
                60, alpha=1e-2, max_iter=max(60, 1200 // n), random_state=0
            )
            results[make].append(
                model.fit(normalize(np.array(sample)), target).score(X, y)
            )
    return results


def draw_pipeline(models, seed=4, word="ANTIQUE"):
    image, _, _, _ = photo(np.random.default_rng(seed), word)
    box = detect(image, models[0])
    cuts, columns, p = segment(image, box, models[1])
    pairs = [(q, r) for q, r in itertools.pairwise(cuts) if r - q <= 34]
    fig = plt.figure(figsize=(11, 6.6), layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.9, 1.5, 1])
    a, b = top.subplots(1, 2)
    c = middle.subplots()
    panels = bottom.subplots(1, len(pairs))
    a.imshow(image, cmap="gray", vmin=0, vmax=1)
    a.add_patch(Rectangle((box[1], box[0]), box[3] - box[1], box[2] - box[0], fill=False, ec=C.orange, lw=2))  # fmt: skip
    a.set_title("The picture and the region found")
    b.imshow(text_map(image, models[0]), cmap="gray", vmin=0, vmax=1)
    b.set_title("1. Is there text in this window?")
    strip = cut_out(image, box[0] - 2, columns[0], H, len(columns))
    c.imshow(strip, cmap="gray", vmin=0, vmax=1, extent=(columns[0], columns[-1], 0, 1), aspect="auto")  # fmt: skip
    c.plot(columns, p, color=C.aqua)
    for q in cuts:
        c.axvline(q, color=C.orange, lw=1.5)
    c.set_title("2. Is there a gap here?")
    center = (box[0] + box[2]) // 2
    for ax, (left, right) in zip(panels, pairs):
        ax.imshow(character(image, center, left, right), cmap="gray", vmin=0, vmax=1)
        name = recognize(image, box, [left, right], models[2])
        ax.set_xlabel(name or "–", color=C.orange, fontsize=15)
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
    panels[0].set_title("3. Which character?")
    for ax in (a, b, c):
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
    save(fig, __file__, "18_pipeline.svg")
    print("read:", recognize(image, box, cuts, models[2]))


def draw_patches():
    sets = training_sets(np.random.default_rng(11), 60)
    fig, axes = plt.subplots(3, 1, figsize=(11, 4.6), layout="constrained")
    names = ("Text, or not text", "A gap in the middle, or not", "Letters")
    for ax, (X, y), shape, name in zip(
        axes, sets, ((WIN, WIN), (H, W), (16, 16)), names
    ):
        rng = np.random.default_rng(1)
        groups = (np.flatnonzero(y == 1), np.flatnonzero(y == 0))
        if shape == (16, 16):
            groups = (np.flatnonzero(y < 26),)
        count = {(WIN, WIN): 9, (H, W): 12, (16, 16): 19}[shape]
        rows = []
        for group in groups:
            for i in rng.choice(group, count, replace=False):
                rows += [X[i].reshape(shape), np.full((shape[0], 2), np.nan)]
            rows.append(np.full((shape[0], 8), np.nan))
        ax.imshow(np.hstack(rows), cmap="gray", vmin=-2.5, vmax=2)
        ax.set_title(name)
        ax.set_axis_off()
    save(fig, __file__, "18_patches.svg")


def draw_results(results, small, large, copies=(1, 4, 16, 64)):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for make, color, name in (
        (distorted_copy, C.aqua, "shifted, shaded, blurred"),
        (noisy_copy, C.red, "a little noise in each pixel"),
    ):
        left.plot(208 * np.array(copies), 100 * np.array(results[make]), "o-", color=color, label=name)  # fmt: skip
    left.set(
        title="Artificial copies of 208 clean letters",
        xlabel="training examples (log scale)",
    )
    left.set(xscale="log", ylabel="letters read correctly, percent", ylim=(0, 100))
    left.set_xticks([208 * n for n in copies], [str(208 * n) for n in copies])
    left.minorticks_off()
    left.legend(loc="lower right")
    stages = [
        "the system alone",
        "+ perfect detection",
        "+ perfect cuts",
        "+ perfect reading",
    ]
    for shift, values, color, name in (
        (-0.19, small, C.blue, "2500 training words"),
        (0.19, large, C.orange, "10 000 training words"),
    ):
        bars = right.barh(
            np.arange(4) + shift, 100 * values, 0.36, color=color, label=name
        )
        right.bar_label(bars, fmt="%.0f", padding=3)
    right.set_yticks(range(4), stages)
    right.invert_yaxis()
    right.grid(False)
    right.set(title="Words read correctly, percent", xlim=(0, 112))
    fig.legend(*right.get_legend_handles_labels(), loc="outside lower right", ncols=2)
    save(fig, __file__, "18_results.svg")


if __name__ == "__main__":
    use_style()
    draw_patches()
    results = synthesis()
    print({make.__name__: np.round(v, 3) for make, v in results.items()})
    rng = np.random.default_rng(100)
    photos = [photo(rng) for _ in range(300)]
    small, large = train(0, 2500), train(1, 10_000)
    shares = [ceiling(models, photos) for models in (small, large)]
    print("2500 words: right, character errors", *shares[0])
    print("10 000 words", *shares[1])
    for i, stage in enumerate(("detector", "splitter", "reader")):
        mixed = [large[j] if j == i else small[j] for j in range(3)]
        print("only a better", stage, ceiling(mixed, photos)[0])
    draw_pipeline(large)
    draw_results(results, shares[0][0], shares[1][0])
