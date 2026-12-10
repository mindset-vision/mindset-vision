"""smoke test for the bregman_bs generator."""

import csv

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
