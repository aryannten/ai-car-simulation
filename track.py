"""Compatibility shim for the prototype's ``track`` module. Use :mod:`neatcar.track`.

The prototype's ``Track`` did its work in the constructor, using pygame to load images and
``smoothscale`` to resize the border mask -- which anti-aliases, producing grey pixels that
then need re-thresholding, so some wall pixels were only half wall.
:meth:`neatcar.track.Track.from_config` thresholds first and nearest-neighbour resamples the
boolean array, and loads images through Pillow so no display is required.

It also derives geometry the prototype did not have: an exact Euclidean distance transform
for clearance, a geodesic progress field cut at the start line, and a centreline traced
along it. That is what replaced measuring progress as an angle about the image centre --
which is only meaningful for a ring track centred in frame, and this track's inner island
is off-centre.

=====================================  ================================================
prototype                              replacement
=====================================  ================================================
``Track(surface_path, border_path)``   :meth:`neatcar.track.Track.from_config`
``track.border_mask``                  ``track.wall`` (boolean, ``True`` = wall)
``track.get_start_position()``         ``track.start`` (position *and* tangent heading)
n/a                                    ``track.progress_at``, ``track.clearance_at``
=====================================  ================================================
"""

from __future__ import annotations

from typing import Any

from neatcar.track import StartPose, Track

__all__ = ["StartPose", "Track"]

_MOVED = {
    "border_mask": "Track.wall",
    "get_start_position": "Track.start",
    "TRACK_WIDTH": "config.track.width",
    "TRACK_HEIGHT": "config.track.height",
}


def __getattr__(name: str) -> Any:
    if name in _MOVED:
        raise ImportError(
            f"'track.{name}' was removed in the rebuild; use {_MOVED[name]}. "
            f"See the module docstring in track.py for the full mapping."
        )
    raise AttributeError(f"module 'track' has no attribute {name!r}")
