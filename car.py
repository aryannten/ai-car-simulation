"""Compatibility shim for the prototype's ``car`` module. Use :mod:`neatcar.car`.

The prototype's ``Car`` class is gone rather than wrapped, and that is deliberate: it
held one Python object per car with scalar per-frame physics and interpreted ray-casting
loops. :mod:`neatcar.car` replaces it with a single :class:`~neatcar.car.CarState` holding
``(N,)`` arrays for the whole fleet, stepped by free functions in one numpy pass.

Translating old code:

=====================================  ================================================
prototype                              replacement
=====================================  ================================================
``car = Car(x, y)``                    :meth:`neatcar.car.CarState.spawn`
``car.update(steer, throttle)``        :meth:`neatcar.car.CarState.advance` (batched)
``car.cast_sensors(track)``            :func:`neatcar.car.observe` (batched)
``car.check_collision(track)``         :func:`neatcar.car.collides` (batched)
``car.fitness``                        :class:`neatcar.fitness.FitnessTracker`
=====================================  ================================================

Importing a removed name raises :class:`ImportError` with that table rather than an
opaque ``AttributeError`` three frames deeper.
"""

from __future__ import annotations

from typing import Any

from neatcar.car import *  # noqa: F403
from neatcar.car import CarState, collides, observe

__all__ = ["CarState", "collides", "observe"]

_MOVED = {
    "Car": "neatcar.car.CarState (batched over the whole fleet)",
    "RADAR_MAX": "config.sensors.max_range_px",
    "MAX_SPEED": "config.car.max_speed_px_s",
}


def __getattr__(name: str) -> Any:
    if name in _MOVED:
        raise ImportError(
            f"'car.{name}' was removed in the rebuild; use {_MOVED[name]}. "
            f"See the module docstring in car.py for the full mapping."
        )
    raise AttributeError(f"module 'car' has no attribute {name!r}")
