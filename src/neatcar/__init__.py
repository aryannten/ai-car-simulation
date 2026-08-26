"""Self-driving car simulation trained with NEAT.

The simulation core (:mod:`neatcar.track`, :mod:`neatcar.car`,
:mod:`neatcar.simulation`) depends only on NumPy and Pillow, so headless
training runs on machines with no display. ``pygame`` is imported lazily and
only by :mod:`neatcar.render`.
"""

from neatcar.config import CarConfig, Config, FitnessConfig, SensorConfig, SimConfig

__all__ = [
    "CarConfig",
    "Config",
    "FitnessConfig",
    "SensorConfig",
    "SimConfig",
    "__version__",
]

__version__ = "1.0.0"
