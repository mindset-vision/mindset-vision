"""bregman's b's with a simulated ink film.

six copies of one letter lie under a thin film of ink that spreads from short strokes
across each letter and runs between the letters. each layout gives three images:
'occluded' (the film in black), 'parts' (the film in the paper colour, leaving only the
fragments) and 'clean' (no film). the letters are stored outlines, the B fitted to the
figure in bregman (1981), printed with a halftone screen sampled from the same scan.

for training, --clean-only --random-layout places one to six copies anywhere they fit.
each letter gets the same shuffled counts, one of each per six images. for n copies,
draw one rotation per equal interval of the original range and shuffle their order.
"""

import csv
import json
from dataclasses import dataclass, field
from itertools import combinations
from math import ceil, hypot
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, maximum_filter
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from tqdm.auto import tqdm

from mindset.generators._base import GeneratorConfig, generator, register

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "bregman_bs"
LETTERS = "BERPOX"
SIDE = 512  # the frame the method was calibrated on
SEED_STRIDE = 100_000  # layout k uses seed + stride * k; attempts add at most 23207
MAX_INK_ATTEMPTS = 24  # attempt i uses layout seed + i // 4 and ink seed + 1009 * i
MAX_LAYOUT_ATTEMPTS = 40
FRAME_MARGIN = 12
CLEARANCE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

# layout and cuts
HOME = np.array(
    [[0.23, 0.27], [0.64, 0.22], [0.49, 0.48], [0.78, 0.54], [0.24, 0.75], [0.62, 0.80]]
)
FALLBACK_HOME = np.array(
    [[0.22, 0.20], [0.75, 0.22], [0.32, 0.50], [0.72, 0.52], [0.21, 0.80], [0.76, 0.79]]
)
PACKING = 0.30318200832699127
ROTATION_SPREAD = 132.41582362759385
PIECES_PER_LETTER = 5
VISIBLE_FRACTION = 0.5259226027931654
MIN_PIECE = 0.024  # smallest visible piece that counts, as a share of its letter

# ink film
STEPS, DT, THRESHOLD = 110, 0.118, 0.28
LAPLACIAN = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32
)
CONTACT_PEAK = 0.83
POOL_WINDOW = 14  # half the median width of the ink bands in the scan (28.07 px)

# print
CONTOUR_SIGMA = 1.05
SUBPIXELS = 4
SAMPLES_PER_CELL = 24
OUTLINE_WIDTH = 0.90
OUTLINE_CONTRAST = 1.065

CONDITIONS = ("occluded", "parts", "clean")
INK_COLOR = {"occluded": "black", "parts": "white", "clean": "none"}
COLUMNS = [
    "Path",
    "PairID",
    "Condition",
    "InkblotColor",
    "Character",
    "ObjectSpread",
    "MeanObjectDistance",
    "NumObjects",
    "ObjectPositions",
    "ObjectRotations",
    "NumNodes",
    "NumEdges",
    "HasCycle",
    "BlobMinExtent",
    "BlobMaxExtent",
    "BackgroundColor",
    "ObjectColor",
    "Seed",
    "VisibleGlyphFraction",
    "PiecesPerLetter",
]


class Reject(Exception):
    """an attempt failed a check; the next attempt uses the next seeds."""


@dataclass(frozen=True)
class Letter:
    """a stored outline as a signed distance field."""

    sdf: np.ndarray
    origin: tuple[float, float]
    scale: float
    size: tuple[int, int]

    def raster(self, center, angle, shape):
        matrix = cv2.getRotationMatrix2D(self.origin, angle, self.scale)
        matrix[:, 2] += center - self.origin
        patch = cv2.warpAffine(
            self.sdf, matrix, shape[::-1], flags=cv2.INTER_LINEAR, borderValue=-7
        )
        return (patch >= 0).astype(np.uint8)

    def upright(self):
        w, h = self.size
        return self.raster(np.array(self.size) / 2, 0.0, (h, w))


@dataclass(frozen=True)
class Screen:
    """halftone of the scanned print: lattice tile, tone curve and edge profile."""

    tile: np.ndarray
    periods: tuple[int, int]
    pitch: tuple[float, float]
    angle: float
    outline_offsets: np.ndarray
    outline_gray: np.ndarray
    tone: np.ndarray
    rule: tuple[float, float, float]

    def interior(self, shape):
        theta = np.deg2rad(self.angle)
        c, s = np.cos(theta), np.sin(theta)
        y, x = np.ogrid[: shape[0], : shape[1]]
        p, q = self.pitch
        u = ((x * c + y * s) / p % self.periods[0] * SAMPLES_PER_CELL).astype(
            np.float32
        )
        v = ((-x * s + y * c) / q % self.periods[1] * SAMPLES_PER_CELL).astype(
            np.float32
        )
        gray = cv2.remap(self.tile, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
        return self.tone[np.asarray(gray, dtype=np.uint8)].astype(np.uint8)


@dataclass(frozen=True)
class Glyph:
    region: tuple[slice, slice]
    ink: np.ndarray
    transform: np.ndarray


@dataclass(frozen=True)
class Scene:
    """placed letters as the film sees them."""

    glyphs: list[Glyph]
    ink: np.ndarray
    distance: np.ndarray  # to the nearest filled letter outline


@dataclass(frozen=True)
class Cuts:
    """deposits across the letter's strokes and their spread shapes at half size."""

    deposits: list[np.ndarray]
    scoring_masks: np.ndarray
    ink_small: np.ndarray
    counters: int
    pad: int


@dataclass(frozen=True)
class Sample:
    seed: int
    centers: np.ndarray
    angles: np.ndarray
    masks: np.ndarray
    ink: np.ndarray | None = None
    cuts: int | None = None


def load_assets():
    with np.load(ASSETS / "letters.npz") as a:
        letters = {
            k: Letter(
                a[f"{k}_sdf"],
                tuple(a[f"{k}_origin"].tolist()),
                float(a[f"{k}_scale"]),
                tuple(a[f"{k}_size"].tolist()),
            )
            for k in LETTERS
        }
    with np.load(ASSETS / "screen.npz") as s:
        screen = Screen(
            s["tile"],
            tuple(s["periods"].tolist()),
            tuple(s["pitch"].tolist()),
            float(s["angle"]),
            s["outline_offsets"],
            s["outline_gray"],
            s["tone"],
            tuple(s["rule"].tolist()),
        )
    return letters, screen


# layout


def filled_outline(ink):
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return np.asarray(
        cv2.drawContours(np.zeros_like(ink), contours, -1, 1, -1), dtype=np.uint8
    )


def warp(mask, matrix):
    return np.asarray(
        cv2.warpAffine(mask, matrix, (SIDE, SIDE), flags=cv2.INTER_NEAREST),
        dtype=np.uint8,
    )


def place(ink, seed, centers, angles):
    """jitter each letter until it is 7 px from the others and 12 px from the frame."""
    rng = np.random.default_rng(seed)
    height, width = ink.shape
    envelope = filled_outline(ink)
    exclusion = np.zeros((SIDE, SIDE), np.uint8)
    poses = []
    for point, angle in zip(SIDE * centers, angles, strict=True):
        blocked = np.asarray(cv2.dilate(exclusion, CLEARANCE), dtype=np.uint8)
        for attempt in range(450):
            jitter = 0.095 if attempt >= 150 else 0.052
            cx, cy = point + rng.uniform(-jitter * SIDE, jitter * SIDE, size=2)
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(angle), 1)
            matrix[:, 2] += (
                np.asarray((float(cx), float(cy))) - np.asarray((width, height)) / 2
            )
            outline = warp(envelope, matrix)
            x, y, w, h = cv2.boundingRect(warp(ink, matrix))
            if min(x, y, SIDE - x - w, SIDE - y - h) < FRAME_MARGIN or np.any(
                outline & blocked
            ):
                continue
            exclusion |= outline
            poses.append((float(cx), float(cy), float(angle)))
            break
        else:
            return None
    return np.array([p[:2] for p in poses]), np.array([p[2] for p in poses])


def layout(ink, seed):
    """six poses: the home layout scaled to the packing, rotations with a fixed span."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    for k in range(44):
        home = HOME if k < 20 else FALLBACK_HOME
        centered = home - home.mean(axis=0)
        centers = 0.5 + centered * (
            PACKING / np.sqrt(np.mean(np.sum(centered * centered, axis=1)))
        )
        angles = np.sort(rng.uniform(0.0, 1.0, 6))
        angles = (angles - angles[0]) / (angles[-1] - angles[0]) - 0.5
        rng.shuffle(angles)
        phase = 0.0 if k < 20 else float(rng.uniform(-90.0, 90.0))
        poses = place(ink, seed + 37 * k, centers, angles * ROTATION_SPREAD + phase)
        if poses is not None:
            return poses
    raise Reject("no layout keeps the letters apart")


def place_letters(letter, upright, seed):
    centers, angles = layout(upright, seed)
    masks = np.stack(
        [
            letter.raster(c, float(a), (SIDE, SIDE))
            for c, a in zip(centers, angles, strict=True)
        ]
    )
    x, y, w, h = cv2.boundingRect(np.bitwise_or.reduce(masks, axis=0))
    if (
        np.any(masks.sum(axis=0) > 1)
        or min(x, y, SIDE - x - w, SIDE - y - h) < FRAME_MARGIN
    ):
        raise Reject("letters overlap or come within 12 px of the frame")
    return centers, angles, masks


def scene(letter, masks, centers, angles):
    width, height = letter.size
    origin = (width / 2, height / 2)
    glyphs = []
    for mask, center, angle in zip(masks, centers, angles, strict=True):
        x, y, w, h = cv2.boundingRect(mask)
        region = slice(y, y + h), slice(x, x + w)
        transform = cv2.getRotationMatrix2D(origin, float(angle), 1.0)
        transform[:, 2] += center - origin
        glyphs.append(Glyph(region, mask[region], transform))
    envelopes = np.stack([filled_outline(mask) for mask in masks])
    distance = cv2.distanceTransform(1 - envelopes.max(axis=0), cv2.DIST_L2, 5)
    return Scene(glyphs, np.bitwise_or.reduce(masks, axis=0), distance)


# ink film


def advance(height):
    """let the film flow; deeper film flows faster than a shallow rim."""
    height = height.copy()
    for _ in range(STEPS):
        height += DT * cv2.filter2D(
            height * height, -1, LAPLACIAN, borderType=cv2.BORDER_REPLICATE
        )
    return height


def final_mask(state):
    return (state >= THRESHOLD).astype(np.uint8)


def lay_ink(mass, centers, radii, rng):
    """deposit a trace as gaussian reservoirs; overlaps refill rather than stack."""
    if not len(centers):
        return
    heights = rng.uniform(0.75, 0.91, len(centers))
    height, width = mass.shape
    for (x, y), radius, peak in zip(centers, radii, heights, strict=True):
        sigma = max(1.5, 0.75 * radius)
        footprint = int(np.ceil(2.5 * sigma))
        x0, x1 = max(0, int(x) - footprint), min(width, int(x) + footprint + 1)
        y0, y1 = max(0, int(y) - footprint), min(height, int(y) + footprint + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        xx = (np.arange(x0, x1, dtype=np.float32) - x) ** 2
        yy = (np.arange(y0, y1, dtype=np.float32) - y) ** 2
        contact = (peak * np.exp(-(yy[:, None] + xx) / (2 * sigma * sigma))).astype(
            np.float32
        )
        target = mass[y0:y1, x0:x1]
        np.maximum(target, contact, out=target)


def sample_trace(points):
    """evenly sample and gently round a polyline, keeping both endpoints."""
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.linspace(0.0, length[-1], max(4, int(length[-1] / 4.0) + 1))
    dense = np.column_stack(
        [np.interp(t, length, points[:, axis]) for axis in range(2)]
    )
    result = gaussian_filter1d(dense, 0.95, axis=0)
    result[[0, -1]] = dense[[0, -1]]
    return result


def chords(ink, rng):
    """short cuts across the strokes, normal to the skeleton."""
    core = cv2.ximgproc.thinning(np.pad(ink, 1) * 255)[1:-1, 1:-1] != 0
    points = np.column_stack(np.nonzero(core))[:, ::-1]
    height, width = ink.shape
    tree = KDTree(points)
    chosen, output = [], []
    for point in points[::2]:
        if chosen and np.min(np.linalg.norm(np.asarray(chosen) - point, axis=1)) < max(
            6.0, height * 0.052
        ):
            continue
        neighbors = points[tree.query_ball_point(point, height * 0.075)]
        if len(neighbors) < 5:
            continue
        _, _, vectors = np.linalg.svd(
            neighbors - neighbors.mean(axis=0), full_matrices=False
        )
        normal = vectors[1] + rng.uniform(-0.76, 0.76) * vectors[0]
        normal /= np.linalg.norm(normal)
        middle = height // 3
        q = point + np.arange(-middle, middle + 1)[:, None] * normal
        xs, ys = np.rint(q).astype(int).T
        live = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        live[live] = ink[ys[live], xs[live]] != 0
        before, after = np.flatnonzero(~live[:middle]), np.flatnonzero(
            ~live[middle + 1 :]
        )
        if not len(before) or not len(after):
            continue
        ends = q[[before[-1], middle + 1 + after[0]]]
        if np.linalg.norm(ends[1] - ends[0]) > height * 0.31:
            continue
        chosen.append(point)
        output.append((point, ends))
    if not output:
        raise ValueError("letter has no skeleton crossings")
    return output


def cut_library(ink, seed):
    """four sizes of deposit on every chord, spread once on the upright letter."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    h, w = ink.shape
    pad = ceil(0.34 * h + 8)
    deposits, masks = [], []
    for center, (first, last) in chords(ink, rng):
        direction = (last - first) / np.linalg.norm(last - first)
        branches = (first - h * 0.07 * direction, last + h * 0.07 * direction)
        for scale in (0.63, 1.0, 1.56, 2.15):
            wet = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
            radius = h * 0.057 * scale
            for p, q in [(first, last), *((center, end) for end in branches)]:
                xy = sample_trace(np.vstack((p, q)))
                lay_ink(wet, xy + pad, radius * rng.uniform(0.73, 1.26, len(xy)), rng)
            spread = advance(wet)[pad : pad + h, pad : pad + w]
            masks.append(final_mask(spread)[::2, ::2])
            deposits.append(wet)
    counters = cv2.connectedComponents(1 - np.pad(ink, 1), connectivity=4)[0] - 2
    return Cuts(deposits, np.stack(masks), ink[::2, ::2], counters, pad)


def choose_cuts(cuts, rng):
    """pick the cuts closest to the target pieces and visible share, at half size."""
    bank = cuts.scoring_masks
    glyph = cuts.ink_small
    total = glyph.sum()
    n = PIECES_PER_LETTER + cuts.counters - 1
    best, recipe = np.inf, None
    for k in range(126):
        num = min(len(bank) // 4, max(1, n + int(rng.integers(-1, 2))))
        choices = rng.choice(
            len(bank) // 4, size=num, replace=False
        ) * 4 + rng.integers(0, 4, size=num)
        visible = glyph & (1 - np.bitwise_or.reduce(bank[choices], axis=0))
        stats = cv2.connectedComponentsWithStats(visible)[2]
        shares = stats[1:, cv2.CC_STAT_AREA] / total
        material = shares[shares >= MIN_PIECE]
        cost = (
            0.65 * abs(len(material) - PIECES_PER_LETTER)
            + 4.8 * abs(material.sum() - VISIBLE_FRACTION)
            + 4.5 * np.maximum(0.0, 0.032 - material).sum()
            + 3.8 * np.maximum(0.0, material - 0.22).sum()
        )
        if cost < best:
            best, recipe = cost, choices
        if k >= 30 and best < 0.045:
            break
    assert recipe is not None
    return recipe


def place_film(scene, patches, pad):
    """rotate each letter's spread film into place; it barely wets the other letters."""
    field = np.zeros(scene.ink.shape, np.float32)
    for glyph, local in zip(scene.glyphs, patches, strict=True):
        transform = glyph.transform.copy()
        transform[:, 2] -= transform[:, :2] @ np.array([pad, pad])
        painted = np.asarray(
            cv2.warpAffine(local, transform, field.shape[::-1], flags=cv2.INTER_LINEAR)
        )
        foreign = scene.ink.copy()
        foreign[glyph.region] &= 1 - glyph.ink
        painted[foreign != 0] *= 0.18
        np.maximum(field, painted, out=field)
    return field


def quadratic(a, b, bend):
    delta = b - a
    n = max(3, int(np.linalg.norm(delta) / 2.5) + 2)
    t = np.linspace(0.0, 1.0, n)[:, None]
    handle = bend * np.array([-delta[1], delta[0]])
    return (1 - t) * a + t * b + 2 * (1 - t) * t * handle


def bridge(scene, a, b):
    """the gently curved connector that stays clear of the letters and the frame."""
    paths = [
        quadratic(a, b, bend) for bend in (0.0, -0.17, 0.17, -0.34, 0.34, -0.52, 0.52)
    ]
    costs = []
    for path in paths:
        x, y = np.rint(path).astype(int).T
        height, width = scene.ink.shape
        on_canvas = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        distance = np.zeros(len(path), dtype=float)
        distance[on_canvas] = scene.distance[y[on_canvas], x[on_canvas]]
        margin = np.minimum.reduce((x, y, width - 1 - x, height - 1 - y))
        costs.append(
            np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            + 1.8 * np.maximum(0, 18 - distance).sum()
            + 1.5 * np.maximum(0, 23 - margin).sum()
        )
    index = int(np.argmin(costs))
    return float(costs[index]), paths[index]


def connect_film(scene, field, rng):
    """join wet regions along the cheapest bridges (a tree plus up to two loops)."""
    mask = final_mask(field)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    sides = np.asarray(cv2.erode(mask, np.ones((5, 5), np.uint8)), dtype=np.uint8)
    yy, xx = np.indices(mask.shape)
    margin = np.minimum.reduce((xx, yy, mask.shape[1] - 1 - xx, mask.shape[0] - 1 - yy))
    ports = {}
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < 14:
            continue
        eligible = (
            (labels == label) & (sides != 0) & (scene.distance >= 4) & (margin >= 9)
        )
        points = np.column_stack(np.nonzero(eligible))[:, ::-1]
        if not len(points):
            points = np.column_stack(np.nonzero(labels == label))[:, ::-1]
        ports[label] = points[:: max(1, len(points) // 220)]
    candidates = []
    for a, b in combinations(ports, 2):
        first, second = ports[a], ports[b]
        distances = cdist(first, second, metric="sqeuclidean")
        i, j = np.unravel_index(np.argmin(distances), distances.shape)
        cost, points = bridge(scene, first[i], second[j])
        candidates.append((cost, a, b, points))
    parents = list(range(n))
    deposited = np.zeros_like(field)
    loops = 2
    for _, a, b, path in sorted(candidates, key=lambda candidate: candidate[0]):
        if parents[a] == parents[b]:
            if not loops or rng.random() >= 0.18:
                continue
            loops -= 1
        else:
            previous = parents[b]
            parents = [parents[a] if k == previous else k for k in parents]
        samples = path[::3]
        if np.linalg.norm(path[-1] - samples[-1]) > 1:
            samples = np.vstack((samples, path[-1]))
        # slower strokes between letters leave deeper pools
        mid = np.sin(np.linspace(0.0, np.pi, len(samples)))
        variation = rng.uniform(0.0, 13.0) * mid**2
        clearance = np.minimum.reduce(
            (
                samples[:, 0],
                samples[:, 1],
                field.shape[1] - 1 - samples[:, 0],
                field.shape[0] - 1 - samples[:, 1],
            )
        )
        radii = np.minimum(1.38 * (8.0 + variation), np.maximum(3.0, 0.75 * clearance))
        lay_ink(deposited, samples, radii, rng)
    # the bridges spread without washing over the dry parts of the letters
    uptake = np.where((scene.ink != 0) & (field < THRESHOLD), 0.13, 1.0).astype(
        np.float32
    )
    return np.maximum(field, advance(deposited * uptake))


def ink_film(scene, cuts, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    choices = [choose_cuts(cuts, rng) for _ in scene.glyphs]
    patches = (
        advance(np.maximum.reduce([cuts.deposits[i] for i in choice]))
        for choice in choices
    )
    film = connect_film(scene, place_film(scene, patches, cuts.pad), rng)
    # the blank margin absorbs any ink that reaches it
    y, x = (np.arange(length) for length in film.shape)
    ry, rx = (np.clip(np.minimum(axis, axis[::-1]) / 10.0, 0.0, 1.0) for axis in (y, x))
    film *= np.minimum(ry[:, None], rx[None, :])
    return final_mask(film), sum(len(choice) for choice in choices)


# pooling: where the film pools wide next to a fork, the paper takes up part of the ink


def depth_squared(mask):
    # integer squared distances (opencv's float32 square root can be one ulp off)
    cv = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]
    return np.rint(cv.astype(np.float64) ** 2)


def depth(mask):
    """euclidean distance to the nearest dry pixel or the frame."""
    return np.sqrt(depth_squared(mask))


def centerline(ink):
    smooth = (cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 2.0) >= 0.5).astype(
        np.uint8
    )
    return (cv2.ximgproc.thinning(np.pad(smooth, 1) * 255)[1:-1, 1:-1] != 0) & (
        ink != 0
    )


def radius_squared(variance, added_variance):
    """squared radius at which a settled gaussian source crosses the ink threshold."""
    spread = variance + added_variance
    peak = CONTACT_PEAK * variance / spread
    return 2 * spread * np.log(peak / THRESHOLD)


def calibrated_variance(radius_sq, added_variance):
    lo = np.full(
        radius_sq.shape, added_variance * THRESHOLD / (CONTACT_PEAK - THRESHOLD)
    )
    hi = radius_sq + 2 * added_variance + 1
    while np.any(radius_squared(hi, added_variance) < radius_sq):
        hi *= 2
    for _ in range(52):
        mid = (lo + hi) / 2
        below = radius_squared(mid, added_variance) < radius_sq
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def nonredundant_centers(mask, radius):
    """drop sources whose disk lies inside a nearby larger one."""
    size_y, size_x = mask.shape
    pad = 2
    values = np.pad(radius, pad)
    keep = mask.astype(bool)
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            if dx or dy:
                neighbor = values[
                    pad + dy : pad + dy + size_y, pad + dx : pad + dx + size_x
                ]
                keep &= neighbor - radius <= hypot(dx, dy) + 1e-9
    return np.argwhere(keep)


@dataclass(frozen=True)
class Contacts:
    """gaussian ink sources whose settled footprints rebuild the film exactly."""

    centers_yx: np.ndarray
    variance: np.ndarray
    bank_id: np.ndarray
    added_variance: float
    shape: tuple[int, int]

    @classmethod
    def fit(cls, ink):
        # halfway between two squared lattice distances, so every dry site stays dry
        edge_sq = np.maximum(0.0, depth_squared(ink) - 0.5)
        centers = nonredundant_centers(ink, np.sqrt(edge_sq))
        radius_sq, ids = np.unique(edge_sq[tuple(centers.T)], return_inverse=True)
        added = 4 * THRESHOLD * DT * STEPS
        fit = cls(centers, calibrated_variance(radius_sq, added), ids, added, ink.shape)
        if not np.array_equal(fit.settle(np.zeros(len(ids)))[0], ink):
            raise ValueError("the sources do not rebuild the film")
        return fit

    def settle(self, exposure):
        """spread each source with a local loss to the paper, then read the ink."""
        v = self.variance[self.bank_id]
        contours = (
            radius_squared(v, self.added_variance)
            - 2 * (v + self.added_variance) * exposure
        )
        lattice = np.floor(contours).astype(np.int32)
        reach = int(np.sqrt(lattice.max(initial=0)))
        h, w = self.shape
        field = np.zeros((h + 2 * reach, w + 2 * reach), np.uint8)
        stamps = {}
        for value in np.unique(lattice):
            if value >= 0:
                r = int(np.sqrt(value))
                axis = np.arange(-r, r + 1, dtype=np.int32) ** 2
                stamps[value] = (r, axis[:, None] + axis <= value)
        for (y, x), key in zip(self.centers_yx, lattice, strict=True):
            if key in stamps:
                r, above = stamps[key]
                yy, xx = y + reach, x + reach
                field[yy - r : yy + r + 1, xx - r : xx + r + 1] |= above
        inner = field[reach : reach + h, reach : reach + w]
        return inner.copy(), int(field.sum() - inner.sum())


def forks(line):
    pad = np.pad(line, 1)
    h, w = line.shape
    near = {
        (dy, dx): pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    }
    degree = np.zeros(line.shape, np.uint8)
    for (dy, dx), hit in near.items():
        if dy or dx:
            degree += hit & ~(near[dy, 0] | near[0, dx]) if dy and dx else hit
    return np.argwhere(line & (degree >= 3))


def detect_pools(ink):
    """the widest separated sites on the centerline, each flagged if next to a fork."""
    line = centerline(ink)
    diameter = 2 * depth(ink)
    cutoff = float(np.quantile(diameter[line], 0.90))
    ridge = np.where(line, diameter, 0.0)
    moving = maximum_filter(ridge, size=2 * POOL_WINDOW + 1, mode="constant")
    ys, xs = np.nonzero(line & (ridge >= cutoff) & (ridge == moving))
    order = np.lexsort((xs, ys, -ridge[ys, xs]))
    fork_yx = forks(line)
    pools = []
    for index in order:
        y, x = int(ys[index]), int(xs[index])
        if any(np.hypot(px - x, py - y) < 0.83 * width for px, py, width, _ in pools):
            continue
        gap = (
            float(np.min(np.hypot(fork_yx[:, 0] - y, fork_yx[:, 1] - x)))
            if len(fork_yx)
            else None
        )
        pools.append(
            (x, y, float(ridge[y, x]), gap is not None and gap <= ridge[y, x] / 2)
        )
    if not pools:
        raise ValueError("no wide site on the film")
    return pools, line, diameter


def paper_uptake(contacts, pools, target_width):
    """loss to the paper around wide pools by a fork, down to the target width."""
    y, x = contacts.centers_yx.T
    exposure = np.zeros(len(y))
    for px, py, width, near_fork in pools:
        if near_fork:
            r = width / 2
            r2 = r * r - 0.5
            v = float(calibrated_variance(np.array([r2]), contacts.added_variance)[0])
            loss = max(
                0.0,
                (r2 - ((target_width / 2) ** 2 - 0.5))
                / (2 * (v + contacts.added_variance)),
            )
            dist = np.hypot(x - px, y - py) / r
            phase = np.clip((dist - 1.0) / 0.65, 0.0, 1.0)
            taper = 0.5 * (1 + np.cos(np.pi * phase))
            exposure = np.maximum(exposure, loss * taper)
    return exposure


def feeder_reserve(contacts, ink, probes, widths):
    """keep an untreated source under each narrow or typical cross-section."""
    raw = cv2.ximgproc.thinning(np.pad(ink, 1) * 255)[1:-1, 1:-1] != 0
    sites = (raw | probes) & (widths <= np.median(widths[probes]))
    yx = contacts.centers_yx
    radii = np.sqrt(np.maximum(0.0, widths**2 / 4 - 0.5))
    bank_radius = radii[tuple(yx.T)]
    lookup = np.full(ink.shape, -1, np.int32)
    lookup[tuple(yx.T)] = np.arange(len(yx))
    owners = lookup[sites]
    protected = np.zeros(len(yx), bool)
    protected[owners[owners >= 0]] = True
    tree = KDTree(yx)
    reach = bank_radius.max()
    for point in np.argwhere(sites & (lookup == -1)):
        r = radii[tuple(point)]
        ids = np.asarray(tree.query_ball_point(point, reach - r + 1e-7), dtype=np.intp)
        gap = np.linalg.norm(yx[ids] - point, axis=1)
        eligible = ids[bank_radius[ids] + 1e-8 >= gap + r]
        if not len(eligible):
            raise ValueError(f"no source can supply the feeder at y,x={point.tolist()}")
        best = np.lexsort((eligible, bank_radius[eligible]))[0]
        protected[eligible[best]] = True
    return protected, sites


def pool(film):
    try:
        pools, line, diam0 = detect_pools(film)
        target = float(np.quantile(diam0[line], 0.75))
        bank = Contacts.fit(film)
        dose = paper_uptake(bank, pools, target)
        reserved, feeders = feeder_reserve(bank, film, line, diam0)
    except ValueError as exc:
        raise Reject(f"pooling: {exc}") from exc
    dose[reserved] = 0.0
    zero, spill0 = bank.settle(np.zeros_like(dose))
    if not np.array_equal(zero, film):
        raise Reject("the sources do not rebuild the film")
    ink, spill1 = bank.settle(dose)
    if spill0 or spill1 or np.any(ink > zero) or np.array_equal(ink, zero):
        raise Reject("ink outside the frame, new wet pixels or no pooling")
    diam1 = 2 * depth(ink)
    if not np.array_equal(diam0[feeders], diam1[feeders]):
        raise Reject("a feeder changed width")
    if np.any(diam1[line] == 0) or cv2.connectedComponents(ink, connectivity=8)[0] != 2:
        raise Reject("pooling cut the film")
    return ink


# sampling, print and annotation


def sample_inked(letter, seed):
    upright = letter.upright()
    cuts = cut_library(upright, seed)
    for j in range(MAX_INK_ATTEMPTS // 4):
        try:
            centers, angles, masks = place_letters(letter, upright, seed + j)
        except Reject:
            continue
        film_scene = scene(letter, masks, centers, angles)
        for i in range(4 * j, 4 * j + 4):
            try:
                film, chosen = ink_film(film_scene, cuts, seed + 1009 * i)
                return Sample(seed, centers, angles, masks, pool(film), chosen)
            except Reject:
                continue
    raise RuntimeError(
        f"no accepted film for seed {seed} in {MAX_INK_ATTEMPTS} attempts"
    )


def sample_clean(letter, seed):
    upright = letter.upright()
    for i in range(MAX_LAYOUT_ATTEMPTS):
        try:
            return Sample(seed, *place_letters(letter, upright, seed + i))
        except Reject:
            continue
    raise RuntimeError(f"no layout for seed {seed} in {MAX_LAYOUT_ATTEMPTS} attempts")


def valid_positions(occupied, outline):
    """Return the top-left pixel (row, column) of every legal placement."""
    inner = slice(FRAME_MARGIN, -FRAME_MARGIN)
    blocked = cv2.dilate(occupied, CLEARANCE)[inner, inner]
    # Binary correlation counts overlapping pixels, up to floating-point error.
    overlap = cv2.matchTemplate(blocked, outline, cv2.TM_CCORR)
    return np.argwhere(overlap < 0.5) + FRAME_MARGIN


def sample_random_clean(letter, seed, count):
    """Draw uniformly among legal positions. If stuck, retry the same count and angles."""
    rng = np.random.default_rng(seed)
    origin = np.full(2, SIDE // 2)
    # Cover the range without fixing the extreme angles or forbidding close pairs.
    fractions = (np.arange(count) + rng.random(count)) / count
    angles = (fractions - 0.5) * ROTATION_SPREAD
    rng.shuffle(angles)
    glyphs = [letter.raster(origin, a, (SIDE, SIDE)) for a in angles]
    for _ in range(MAX_LAYOUT_ATTEMPTS):
        occupied = np.zeros((SIDE, SIDE), np.uint8)
        masks = np.zeros((count, SIDE, SIDE), np.uint8)
        centers = []
        for glyph, mask in zip(glyphs, masks, strict=True):
            x, y, w, h = cv2.boundingRect(glyph)
            tile = glyph[y : y + h, x : x + w]
            outline = filled_outline(tile)
            positions = valid_positions(occupied, outline)
            if not positions.size:
                break
            top, left = positions[rng.integers(len(positions))]
            region = np.s_[top : top + h, left : left + w]
            occupied[region] |= outline
            mask[region] = tile
            centers.append(origin + (left - x, top - y))
        else:
            return Sample(seed, np.array(centers), angles, masks)
    raise RuntimeError(f"could not place {count} letters for seed {seed}")


def clean_print(screen, support):
    """print with the scanned halftone and a soft, subpixel-sampled outline."""
    inner = cv2.distanceTransform(support, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outer = cv2.distanceTransform(1 - support, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    signed = inner - outer - np.where(support, 0.5, -0.5).astype(np.float32)
    smoothed = cv2.GaussianBlur(signed, (0, 0), CONTOUR_SIGMA)
    shape = (support.shape[1] * SUBPIXELS, support.shape[0] * SUBPIXELS)
    level = cv2.resize(smoothed, shape, interpolation=cv2.INTER_LINEAR)
    stipple = screen.interior(support.shape)
    gray = np.asarray(
        cv2.resize(stipple, shape, interpolation=cv2.INTER_CUBIC), dtype=np.uint8
    )
    shift, spread, contrast = screen.rule
    raw = np.interp(
        (level - shift) / (spread * OUTLINE_WIDTH),
        screen.outline_offsets,
        screen.outline_gray,
    )
    outline = 255 - contrast * OUTLINE_CONTRAST * (255 - raw)
    blend = np.clip((5.0 - level) / 1.7, 0.0, 1.0)
    fine = np.where(
        level >= 0,
        np.clip(np.minimum(gray, outline * blend + 255 * (1 - blend)), 0.0, 255.0),
        255.0,
    )
    curved = cv2.resize(
        np.rint(fine).astype(np.uint8),
        support.shape[::-1],
        interpolation=cv2.INTER_AREA,
    )
    # away from an edge the scanned lattice is unchanged
    return np.asarray(np.where(inner > 5.5, stipple, curved), dtype=np.uint8)


def render(screen, sample):
    glyph = np.bitwise_or.reduce(sample.masks, axis=0)
    images = {"clean": clean_print(screen, glyph)}
    if sample.ink is not None:
        parts = clean_print(screen, glyph & (1 - sample.ink))
        images |= {
            "parts": parts,
            "occluded": np.where(sample.ink, 0, parts).astype(np.uint8),
        }
    return images


def pieces_per_letter(masks, ink):
    pieces = []
    for m in masks:
        _, _, stats, _ = cv2.connectedComponentsWithStats(m & (1 - ink), connectivity=8)
        pieces.append(int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= MIN_PIECE * m.sum())))
    return pieces


def annotation(sample, *, random_layout=False):
    centroids = []
    for m in sample.masks:
        mom = cv2.moments(m, binaryImage=True)
        centroids.append((mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]))
    centroids = np.asarray(centroids)
    n = len(centroids)
    gaps = [
        float(np.hypot(*(centroids[i] - centroids[j])))
        for i in range(n)
        for j in range(i + 1, n)
    ]
    row = {
        "ObjectSpread": "" if random_layout else round(PACKING, 4),
        "MeanObjectDistance": round(float(np.mean(gaps)), 2) if gaps else "",
        "NumObjects": n,
        "ObjectPositions": json.dumps(
            [[round(float(x), 2), round(float(y), 2)] for x, y in sample.centers]
        ),
        "ObjectRotations": json.dumps([round(float(a), 2) for a in sample.angles]),
        "Seed": sample.seed,
    }
    if sample.ink is None:
        return row
    ink = sample.ink
    holes = cv2.connectedComponents(1 - np.pad(ink, 1), connectivity=4)[0] - 2
    radius = depth(ink)[centerline(ink)]
    glyph = np.bitwise_or.reduce(sample.masks, axis=0)
    hidden = int((glyph & ink).sum())
    return row | {
        "NumNodes": sample.cuts,
        "HasCycle": bool(holes > 0),
        "BlobMinExtent": round(float(np.quantile(radius, 0.10)), 2),
        "BlobMaxExtent": round(float(np.quantile(radius, 0.90)), 2),
        "VisibleGlyphFraction": round(1 - hidden / int(glyph.sum()), 4),
        "PiecesPerLetter": json.dumps(pieces_per_letter(sample.masks, ink)),
    }


@dataclass
class BregmanBsConfig(GeneratorConfig):
    """config for bregman's b's with a simulated ink film."""

    canvas_size: tuple[int, int] = field(
        default_factory=lambda: (512, 512),
        metadata={
            "min": 128,
            "max": 1024,
            "step": 32,
            "label": "canvas size (drawn at 512 x 512, then resized)",
        },
    )
    background_color: list[int] = field(
        default_factory=lambda: [255, 255, 255],
        metadata={"label": "paper color (RGB)"},
    )
    letters: str = field(
        default=LETTERS,
        metadata={"label": f"letters to draw, from {LETTERS}"},
    )
    num_samples: int = field(
        default=20,
        metadata={"min": 1, "max": 10000, "label": "layouts per letter"},
    )
    clean_only: bool = field(
        default=False,
        metadata={"label": "whole letters only, without ink (fast, e.g. for training)"},
    )
    seed: int = field(
        default=0,
        metadata={
            "label": f"seed of the first layout (layout k uses seed + {SEED_STRIDE} k)"
        },
    )
    output_folder: str = field(
        default="data/shape_recognition/bregman_bs",
        metadata={"label": "output folder"},
    )
    random_layout: bool = field(
        default=False,
        metadata={"label": "random positions and 1 to 6 copies (clean only)"},
    )

    def __post_init__(self):
        if self.random_layout and not self.clean_only:
            raise ValueError("random_layout requires clean_only=True")
        self.letters = str(self.letters).upper()
        if (
            not self.letters
            or not set(self.letters) <= set(LETTERS)
            or len(set(self.letters)) != len(self.letters)
        ):
            raise ValueError(
                f"letters must be distinct letters from {LETTERS}, got {self.letters!r}"
            )
        if self.num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {self.num_samples}")


def save(image, path, config):
    size = tuple(config.canvas_size)
    if size != (SIDE, SIDE):
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    paper = np.asarray(config.background_color, dtype=float) / 255
    Image.fromarray(np.rint(image[..., None] * paper).astype(np.uint8)).save(path)


@register("bregman_bs", "shape_recognition")
@generator(BregmanBsConfig)
def generate_all(config: BregmanBsConfig):
    """generate occluded, parts and clean images (or clean images only)."""
    output_folder = Path(config.output_folder)
    letters, screen = load_assets()
    sample = sample_clean if config.clean_only else sample_inked
    conditions = ("clean",) if config.clean_only else CONDITIONS
    counts = None
    if config.random_layout:
        # Share the count schedule across letters, independently of placement retries.
        rng = np.random.default_rng([config.seed, 1])
        sizes = np.arange(1, len(HOME) + 1)
        counts = np.concatenate(
            [rng.permutation(sizes) for _ in range(0, config.num_samples, len(sizes))]
        )

    with open(output_folder / "annotation.csv", "w", newline="") as annfile:
        writer = csv.DictWriter(annfile, fieldnames=COLUMNS, restval="")
        writer.writeheader()

        for index, char in enumerate(config.letters):
            for k in tqdm(range(config.num_samples), desc=f"letter {char}"):
                seed = config.seed + SEED_STRIDE * k
                if counts is not None:
                    s = sample_random_clean(letters[char], seed, counts[k])
                    layout_tag = f"count{counts[k]}"
                else:
                    s = sample(letters[char], seed)
                    layout_tag = f"spread{PACKING:.2f}"
                images = render(screen, s)
                pair_id = index * config.num_samples + k
                stem = f"pair_{pair_id:04d}_char_{char}_{layout_tag}"
                common = {
                    "PairID": pair_id,
                    "Character": char,
                    "BackgroundColor": str(config.background_color),
                    "ObjectColor": "halftone",
                    **annotation(s, random_layout=config.random_layout),
                }
                for condition in conditions:
                    name = f"{stem}_{condition}.png"
                    save(images[condition], output_folder / name, config)
                    writer.writerow(
                        {
                            "Path": name,
                            "Condition": condition,
                            "InkblotColor": INK_COLOR[condition],
                            **common,
                        }
                    )

    return str(output_folder)
