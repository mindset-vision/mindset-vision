"""smoke test for the bregman_bs generator."""

import csv
import json

import cv2
import numpy as np
from PIL import Image


def test_generate_bregman_bs(tmp_path):
    """one layout gives three images; 'occluded' is 'parts' with the ink in black."""
    from mindset.generators.shape_recognition.bregman_bs import (
        BregmanBsConfig,
        generate_all,
    )

    out = tmp_path / "bregman_bs"
    generate_all(BregmanBsConfig(letters="E", num_samples=1, output_folder=str(out)))

    with open(out / "annotation.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["Condition"] for r in rows] == ["occluded", "parts", "clean"]
    assert {r["PairID"] for r in rows} == {"0"}

    occluded, parts, clean = (np.asarray(Image.open(out / r["Path"])) for r in rows)
    assert occluded.shape == parts.shape == clean.shape == (512, 512, 3)
    assert (occluded <= parts).all() and (occluded < parts).any()
    assert 0 < float(rows[0]["VisibleGlyphFraction"]) < 1


def test_random_clean_layouts(tmp_path):
    """each class gets the same counts and one rotation per equal angle interval."""
    from mindset.generators.shape_recognition.bregman_bs import (
        ROTATION_SPREAD,
        BregmanBsConfig,
        generate_all,
    )

    out = tmp_path / "letters"
    config = BregmanBsConfig(
        letters="BE",
        num_samples=6,
        clean_only=True,
        random_layout=True,
        output_folder=str(out),
    )
    generate_all(config)
    with (out / "annotation.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    counts = [int(row["NumObjects"]) for row in rows]
    assert sorted(counts[:6]) == list(range(1, 7))
    assert counts[6:] == counts[:6]
    for row, count in zip(rows, counts, strict=True):
        assert row["Condition"] == "clean"
        assert len(json.loads(row["ObjectPositions"])) == count
        angles = np.sort(json.loads(row["ObjectRotations"]))
        edges = np.linspace(-0.5, 0.5, count + 1) * ROTATION_SPREAD
        # The annotation rounds degrees to two decimal places.
        assert len(angles) == count
        assert (angles >= edges[:-1] - 0.005).all()
        assert (angles <= edges[1:] + 0.005).all()
        assert (row["MeanObjectDistance"] == "") == (count == 1)
        with Image.open(out / row["Path"]) as image:
            ink = np.asarray(image.convert("L")) < 255
        assert cv2.connectedComponents(ink.astype(np.uint8))[0] - 1 == count
