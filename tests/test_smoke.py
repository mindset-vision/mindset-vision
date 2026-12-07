"""fast smoke tests for mindset-vision package."""
import shutil
from pathlib import Path


def test_package_imports():
    """verify core modules import correctly."""
    from mindset.utils import DEFAULTS
    assert "canvas_size" in DEFAULTS

    from mindset.drawing.base import DrawStimuli
    assert DrawStimuli is not None


def test_generator_registry():
    """verify all 37 generators register via auto-discovery."""
    from mindset.cli import _load_registry
    from mindset.generators import list_generators

    registry = _load_registry()
    assert len(registry) == 37

    cats = list_generators()
    assert len(cats["visual_illusions"]) == 10
    assert len(cats["low_mid_vision"]) == 10
    assert len(cats["shape_recognition"]) == 17


def test_generate_composite_textures(tmp_path):
    """smoke test: generate a small composite_textures dataset."""
    from mindset.generators.shape_recognition.composite_textures import generate_all

    out = tmp_path / "composite-textures-smoke"

    result = generate_all(
        fg_texture_mode="lines",
        bg_texture_mode="dots",
        output_folder=str(out),
    )

    assert Path(result).exists()
    assert (out / "annotation.csv").exists()
    assert len(list(out.rglob("*.png"))) > 0





def test_generate_ebbinghaus():
    """smoke test: generate a small ebbinghaus dataset."""
    from mindset.generators.visual_illusions.ebbinghaus import generate_all

    out = Path("/tmp/mindset_ci_ebbinghaus")
    if out.exists():
        shutil.rmtree(out)

    result = generate_all(
        num_samples_scrambled=2,
        num_samples_illusory=1,
        output_folder=str(out),
    )

    assert Path(result).exists()
    assert (out / "annotation.csv").exists()
    assert len(list(out.rglob("*.png"))) >= 3
    shutil.rmtree(out)


def test_generate_ponzo_random_target_lines(tmp_path):
    """smoke test: generate ponzo scrambled samples with random targets."""
    from mindset.generators.visual_illusions.ponzo import generate_all

    out = tmp_path / "ponzo-random-target-lines"

    result = generate_all(
        num_samples_scrambled=1,
        num_samples_illusory=1,
        rnd_target_lines=True,
        output_folder=str(out),
    )

    assert Path(result).exists()
    assert (out / "annotation.csv").exists()
    assert len(list(out.rglob("*.png"))) == 3


def test_cli_entry_point():
    """verify the CLI entry point is callable."""
    from mindset.cli import main
    assert callable(main)


def test_cli_parse_generator_args():
    """verify CLI generator arguments are dynamically parsed without skipping base fields."""
    from mindset.cli import _parse_generator_args
    from mindset.generators.low_mid_vision.amodal_completion import AmodalCompletionConfig

    args = ["--num-samples", "2", "--canvas-size", "256", "256", "-o", "/tmp/test_out"]
    parsed = _parse_generator_args(AmodalCompletionConfig, args)

    assert parsed["num_samples"] == 2
    assert parsed["canvas_size"] == [256, 256]
    assert parsed["output_folder"] == "/tmp/test_out"



def test_generate_relational_vs_coordinate(tmp_path):
    """smoke test: generate a small relational vs coordinate dataset."""
    from mindset.generators.low_mid_vision.relational_vs_coordinate import generate_all

    out = tmp_path / "relational-vs-coordinate-smoke"

    result = generate_all(
        num_samples=2,
        output_folder=str(out),
    )

    assert Path(result).exists()
    assert (out / "annotation.csv").exists()
    # 2 samples * 3 conditions (basis, coord change, relation change) = 6 images
    assert len(list(out.rglob("*.png"))) == 6


def test_generate_manipulated_textures(tmp_path):
    """smoke test: generate a small manipulated_textures dataset."""
    from mindset.generators.shape_recognition.manipulated_textures import generate_all

    out = tmp_path / "manipulated-textures-smoke"

    result = generate_all(
        texture_mode="lines",
        output_folder=str(out),
    )

    assert Path(result).exists()
    assert (out / "annotation.csv").exists()
    assert len(list(out.rglob("*.png"))) > 0


def test_generate_manipulated_outlines(tmp_path):
    """smoke test: generate a small manipulated_outlines dataset."""
    from mindset.generators.shape_recognition.manipulated_outlines import generate_all

    out = tmp_path / "manipulated-outlines-smoke"

    result = generate_all(
        outline_mode="dotted",
        output_folder=str(out),
    )

    assert Path(result).exists()
    assert (out / "annotation.csv").exists()
    assert len(list(out.rglob("*.png"))) > 0


def test_manipulated_outlines_canvas_scaling():
    """verify shapes scale with canvas size by default, by ratio, or by explicit int."""
    from mindset.generators.shape_recognition.manipulated_outlines import DrawManipulatedOutline

    # Default None -> 0.9 ratio
    ds_default = DrawManipulatedOutline(canvas_size=(400, 400))
    assert ds_default.obj_longest_side == 360

    # Float ratio in (0.0, 1.0)
    ds_ratio = DrawManipulatedOutline(canvas_size=(400, 400), obj_longest_side=0.75)
    assert ds_ratio.obj_longest_side == 300

    # Explicit int pixel value
    ds_int = DrawManipulatedOutline(canvas_size=(400, 400), obj_longest_side=250)
    assert ds_int.obj_longest_side == 250


def test_manipulated_outlines_mode_validation(tmp_path):
    """verify dashed outlines render and unrecognized outline modes raise ValueError."""
    import numpy as np
    import pytest
    import mindset
    from mindset.generators.shape_recognition.manipulated_outlines import (
        DrawManipulatedOutline,
        ManipulatedOutlinesConfig,
        generate_all,
    )

    sample_img = next(
        (Path(mindset.__file__).parent / "assets" / "linedrawings" / "normal").rglob("*.png")
    )
    ds = DrawManipulatedOutline(
        canvas_size=(256, 256),
        background=(0, 0, 0),
        outline_mode="dashed",
        outline_scale=8.0,
        outline_distance=8.0,
        fill_interior=False,
    )
    arr = np.array(ds.generate_image(sample_img))
    assert np.any(arr[:, :, :3] != 0)

    with pytest.raises(ValueError, match="Unrecognized outline_mode"):
        DrawManipulatedOutline(outline_mode="segmented")

    with pytest.raises(ValueError, match="Unrecognized outline_mode"):
        ManipulatedOutlinesConfig(outline_mode=["solid", "segmented"])

    out = tmp_path / "invalid-outline-mode"
    with pytest.raises(ValueError, match="Unrecognized outline_mode"):
        generate_all(outline_mode=["solid", "segmented"], output_folder=str(out))
    assert not out.exists()



