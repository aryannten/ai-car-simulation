"""Tests for :mod:`neatcar.assets`.

Two properties matter here, and both were prototype bugs:

* **Polarity.** Bright is wall, dark is road. The prototype's ``track.py`` carried two
  contradictory comments about which way round it was.
* **Thresholding happens before resampling.** The prototype ran ``smoothscale`` on the
  border PNG, which interpolates and yields grey pixels whose wall/road classification
  then depends on the scale factor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neatcar.assets import (
    AssetError,
    load_bool_mask,
    load_rgb,
    load_rgba,
    resample_bool_nearest,
)
from neatcar.config import Config
from tests.conftest import requires_bundled_assets, ring_wall_mask, write_mask_png

# -- polarity ------------------------------------------------------------------------------


def test_bright_is_wall_and_dark_is_road(tmp_path: Path) -> None:
    grid = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    path = tmp_path / "mask.png"
    Image.fromarray(grid, mode="L").save(path)

    wall = load_bool_mask(path)
    assert wall.tolist() == [[False, True], [True, False]]


def test_threshold_is_exclusive_at_the_boundary(tmp_path: Path) -> None:
    """``> threshold`` means a pixel exactly at the threshold is road, not wall."""
    grid = np.array([[127, 128, 129]], dtype=np.uint8)
    path = tmp_path / "mask.png"
    Image.fromarray(grid, mode="L").save(path)

    assert load_bool_mask(path, threshold=128).ravel().tolist() == [False, False, True]


def test_threshold_is_configurable(tmp_path: Path) -> None:
    grid = np.array([[10, 100, 200]], dtype=np.uint8)
    path = tmp_path / "mask.png"
    Image.fromarray(grid, mode="L").save(path)

    assert load_bool_mask(path, threshold=50).ravel().tolist() == [False, True, True]
    assert load_bool_mask(path, threshold=150).ravel().tolist() == [False, False, True]


def test_colour_masks_use_the_channel_maximum(tmp_path: Path) -> None:
    """A saturated blue is wall even though its luminance average would be dark.

    Taking the max over channels rather than a weighted luminance keeps the reading
    independent of channel weights, which matters because the mask is authored as pure
    black and white but may be saved as RGB.
    """
    rgb = np.array([[[0, 0, 255], [0, 0, 0]]], dtype=np.uint8)
    path = tmp_path / "mask.png"
    Image.fromarray(rgb, mode="RGB").save(path)

    assert load_bool_mask(path).ravel().tolist() == [True, False]


# -- threshold before resample ------------------------------------------------------------


def test_resampling_a_mask_yields_only_booleans(tmp_path: Path) -> None:
    """The whole reason ``smoothscale`` was dropped: no half-wall pixels, ever."""
    path = write_mask_png(ring_wall_mask(size=240), tmp_path / "border.png")
    wall = load_bool_mask(path, size=(97, 61))

    assert wall.dtype == np.bool_
    assert set(np.unique(wall).tolist()) <= {True, False}
    assert wall.shape == (61, 97)


def test_resampling_only_reproduces_values_present_in_the_source() -> None:
    mask = np.array([[True, False], [False, True]])
    resampled = resample_bool_nearest(mask, (7, 5))
    assert resampled.shape == (5, 7)
    assert set(np.unique(resampled).tolist()) <= {True, False}


def test_resampling_to_the_same_size_is_a_no_op() -> None:
    mask = ring_wall_mask(size=32)
    assert resample_bool_nearest(mask, (32, 32)) is mask


def test_resampling_is_deterministic() -> None:
    mask = ring_wall_mask(size=64)
    first = resample_bool_nearest(mask, (23, 19))
    second = resample_bool_nearest(mask, (23, 19))
    assert np.array_equal(first, second)


def test_resampling_preserves_corner_pixels() -> None:
    """Nearest-neighbour index arithmetic must not shift the image origin."""
    mask = np.zeros((10, 10), dtype=bool)
    mask[0, 0] = True
    upscaled = resample_bool_nearest(mask, (20, 20))
    assert upscaled[0, 0]
    assert upscaled[0, 1]  # the corner pixel now covers a 2x2 block
    assert not upscaled[5, 5]


def test_downscaling_a_ring_keeps_a_plausible_wall_fraction() -> None:
    mask = ring_wall_mask(size=240)
    small = resample_bool_nearest(mask, (60, 60))
    assert small.mean() == pytest.approx(mask.mean(), abs=0.02)


# -- degenerate masks ----------------------------------------------------------------------


def test_all_wall_mask_is_rejected(tmp_path: Path) -> None:
    """A mask with no road is almost always inverted polarity, so say so."""
    path = tmp_path / "solid.png"
    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8), mode="L").save(path)
    with pytest.raises(AssetError, match="no drivable road"):
        load_bool_mask(path)


def test_all_road_mask_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.png"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8), mode="L").save(path)
    with pytest.raises(AssetError, match="no drivable road"):
        load_bool_mask(path)


def test_missing_file_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(AssetError, match="asset not found"):
        load_bool_mask(tmp_path / "absent.png")


def test_undecodable_file_is_reported_as_an_asset_error(tmp_path: Path) -> None:
    path = tmp_path / "not-an-image.png"
    path.write_bytes(b"this is not a PNG")
    with pytest.raises(AssetError):
        load_bool_mask(path)


# -- rgb / rgba ----------------------------------------------------------------------------


def test_load_rgb_shape_and_dtype(tmp_path: Path) -> None:
    path = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((7, 11, 3), dtype=np.uint8), mode="RGB").save(path)
    array = load_rgb(path)
    assert array.shape == (7, 11, 3)
    assert array.dtype == np.uint8


def test_load_rgb_resizes_to_width_height(tmp_path: Path) -> None:
    path = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((7, 11, 3), dtype=np.uint8), mode="RGB").save(path)
    assert load_rgb(path, size=(20, 30)).shape == (30, 20, 3)


def test_load_rgba_keeps_the_alpha_channel(tmp_path: Path) -> None:
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[..., 3] = 128
    path = tmp_path / "rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(path)

    loaded = load_rgba(path)
    assert loaded.shape == (4, 4, 4)
    assert (loaded[..., 3] == 128).all()


def test_load_rgb_flattens_alpha_away(tmp_path: Path) -> None:
    path = tmp_path / "rgba.png"
    Image.fromarray(np.zeros((4, 4, 4), dtype=np.uint8), mode="RGBA").save(path)
    assert load_rgb(path).shape == (4, 4, 3)


# -- the bundled asset ---------------------------------------------------------------------


def test_bundled_border_mask_polarity() -> None:
    """The claim in ``load_bool_mask``'s docstring, checked against the real file.

    A thin road ribbon on a large grass field means most of the image is wall. If this
    ever inverts, every car spawns inside a wall and training silently scores zero.
    """
    config = Config.default()
    requires_bundled_assets(config)

    wall = load_bool_mask(
        config.resolve(config.track.border_image),
        threshold=config.track.wall_threshold,
        size=(config.track.width, config.track.height),
    )
    assert 0.5 < wall.mean() < 0.8, "expected mostly-wall; the mask may be inverted"
    assert set(np.unique(wall).tolist()) <= {True, False}
