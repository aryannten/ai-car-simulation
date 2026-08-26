"""Pygame rendering. The only module that touches SDL.

``import pygame`` happens inside :meth:`Renderer.open`, never at module scope, so this
module is importable on a machine with no video device and ``import neatcar.render`` does
not pull SDL into a ``ProcessPoolExecutor`` worker. The prototype called ``pygame.init()``
and ``set_mode()`` at import time, which meant importing it opened a window.

Rendering is strictly read-only with respect to the simulation: it takes a
:class:`~neatcar.simulation.Simulation` and draws it. It never advances anything, so a bug
here cannot change a training result.

Cars are drawn as rotated quads built from the *same* offsets
:func:`neatcar.car.collides` probes, so what you see is the actual collision footprint
rather than a sprite that merely resembles it. The sprite, when one loads, is blitted
underneath as decoration.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from neatcar.config import Config
from neatcar.simulation import Simulation
from neatcar.track import Track

if TYPE_CHECKING:  # pragma: no cover - typing only
    pass

__all__ = ["RenderError", "Renderer", "ViewCommand"]

logger = logging.getLogger(__name__)

ROAD_COLOUR = (34, 36, 40)
WALL_COLOUR = (22, 84, 48)
CENTRELINE_COLOUR = (64, 124, 176)
CAR_COLOUR = (198, 200, 208)
LEADER_COLOUR = (255, 196, 64)
SENSOR_COLOUR = (96, 204, 144)
SENSOR_HIT_COLOUR = (232, 96, 96)
HUD_BG = (10, 10, 12)
HUD_FG = (234, 234, 240)
HUD_DIM = (150, 152, 160)
_HUD_WIDTH = 250


class RenderError(RuntimeError):
    """Raised when the display cannot be created."""


@dataclass(slots=True)
class ViewCommand:
    """What the user asked for during the last :meth:`Renderer.pump`.

    Returned rather than acted on, because the renderer does not own the loop it draws
    for: training treats ``restart`` as "abandon this generation", replay treats it as
    "run the same genome again".
    """

    quit: bool = False
    restart: bool = False

    def __bool__(self) -> bool:
        return self.quit or self.restart


@dataclass(slots=True)
class Renderer:
    """Draws a live simulation.

    Usage is ``with Renderer(config) as r:`` then :meth:`draw` once per simulation step.
    :meth:`pump` must be called each frame or the window will stop responding.
    """

    config: Config
    show_sensors: bool | None = None
    show_centreline: bool | None = None
    #: Skip the frame-rate cap and draw every Nth frame. Training is far faster than
    #: 60 fps, and watching it at 60 fps wastes most of the speedup.
    fast: bool = False
    paused: bool = False

    _pg: Any = field(default=None, repr=False)
    _screen: Any = field(default=None, repr=False)
    _clock: Any = field(default=None, repr=False)
    _font: Any = field(default=None, repr=False)
    _background: Any = field(default=None, repr=False)
    _sprite: Any = field(default=None, repr=False)
    _hud_origin: tuple[int, int] = (10, 10)
    _frame: int = 0

    def __post_init__(self) -> None:
        render = self.config.render
        if self.show_sensors is None:
            self.show_sensors = render.show_sensors
        if self.show_centreline is None:
            self.show_centreline = render.show_centreline

    # -- lifecycle ---------------------------------------------------------------

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def open(self, track: Track) -> None:
        """Create the window and pre-render everything static.

        The track background is rasterised once into a surface; redrawing a
        1200x800 mask per frame would dominate the frame budget.
        """
        try:
            import pygame
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise RenderError(
                'pygame is required for rendering; install it with pip install "neatcar[render]"'
            ) from error

        self._pg = pygame
        pygame.init()
        pygame.display.set_caption("neatcar")
        try:
            self._screen = pygame.display.set_mode((track.width, track.height))
        except pygame.error as error:  # pragma: no cover - depends on the environment
            raise RenderError(
                f"could not open a {track.width}x{track.height} window: {error}"
            ) from error
        self._clock = pygame.time.Clock()
        self._font = pygame.font.Font(None, self.config.render.hud_font_size)
        self._background = self._build_background(track)
        self._sprite = self._load_sprite()
        self._hud_origin = self._pick_hud_corner(track)

    def close(self) -> None:
        """Tear down the display. Safe to call twice."""
        if self._pg is not None:
            self._pg.quit()
            self._pg = None
            self._screen = None

    # -- static surfaces ---------------------------------------------------------

    def _build_background(self, track: Track) -> Any:
        """Rasterise the track once.

        Uses the artwork when it was loaded, otherwise falls back to a two-tone render of
        the wall mask -- which is also the honest view, since the mask is what the car
        actually collides with.
        """
        pygame = self._pg
        if track.surface is not None:
            rgb = np.ascontiguousarray(track.surface)
        else:
            rgb = np.empty((track.height, track.width, 3), dtype=np.uint8)
            rgb[track.wall] = WALL_COLOUR
            rgb[~track.wall] = ROAD_COLOUR
        # make_surface wants (width, height, 3); our arrays are [y, x] per CLAUDE.md.
        return pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))

    def _load_sprite(self) -> Any:
        """Load the car sprite, normalised to point along +x, or ``None`` to draw quads.

        The art points *up*; headings treat 0 as +x. Reconciling the two once here rather
        than per-frame in :meth:`_draw_cars` is what makes the scale unambiguous: after the
        rotation the sprite's long axis is x, so it scales to ``(length_px, width_px)``.
        Applying the offset at draw time instead -- which is the obvious thing to write --
        scales a portrait image to landscape dimensions and squashes the car.
        """
        pygame = self._pg
        path = self.config.resolve(self.config.render.car_image)
        if not path.is_file():
            logger.info("car sprite %s not found; drawing collision quads instead", path)
            return None
        try:
            image = pygame.image.load(str(path)).convert_alpha()
        except Exception as error:  # pragma: no cover - corrupt asset
            logger.warning("could not load car sprite %s: %s", path, error)
            return None

        offset = self.config.render.sprite_forward_offset_deg
        if offset:
            image = pygame.transform.rotate(image, offset)
        car = self.config.car
        return pygame.transform.smoothscale(image, (int(car.length_px), int(car.width_px)))

    def _pick_hud_corner(self, track: Track) -> tuple[int, int]:
        """Choose the corner with the least road, so the panel does not hide the cars.

        A hardcoded top-left panel sits directly on the racing line of this track, and a
        HUD that occludes the thing you opened the window to watch is worse than one in an
        unexpected corner. Decided once at open, from the wall mask.
        """
        pad, box_w, box_h = 10, _HUD_WIDTH + 20, 200
        height, width = track.wall.shape
        box_w, box_h = min(box_w, width), min(box_h, height)
        corners = {
            (pad, pad): track.wall[:box_h, :box_w],
            (width - box_w - pad, pad): track.wall[:box_h, width - box_w :],
            (pad, height - box_h - pad): track.wall[height - box_h :, :box_w],
            (width - box_w - pad, height - box_h - pad): track.wall[
                height - box_h :, width - box_w :
            ],
        }
        # True means wall, which is grass here, so the emptiest corner has the most wall.
        return max(corners, key=lambda origin: float(corners[origin].mean()))

    # -- per-frame ---------------------------------------------------------------

    def pump(self) -> ViewCommand:
        """Process the event queue and return what the user asked for.

        Keys: ``ESC``/``Q`` quit, ``R`` restart, ``SPACE`` pause, ``F`` fast-forward,
        ``S`` sensors, ``C`` centreline.
        """
        command = ViewCommand()
        if self._pg is None:
            return command
        pygame = self._pg
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                command.quit = True
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    command.quit = True
                elif event.key == pygame.K_r:
                    command.restart = True
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_f:
                    self.fast = not self.fast
                elif event.key == pygame.K_s:
                    self.show_sensors = not self.show_sensors
                elif event.key == pygame.K_c:
                    self.show_centreline = not self.show_centreline
        return command

    def draw(self, simulation: Simulation, status: dict[str, Any] | None = None) -> None:
        """Draw one frame of *simulation*, with optional HUD fields.

        In fast mode only every 8th frame is presented. The simulation still steps every
        frame; this drops *drawing*, not physics, so fast mode cannot change the outcome.
        """
        self._frame += 1
        if self._pg is None or self._screen is None:
            return
        if self.fast and self._frame % 8 != 0:
            return

        pygame = self._pg
        screen = self._screen
        screen.blit(self._background, (0, 0))

        if self.show_centreline:
            self._draw_centreline(simulation.track)

        state = simulation.state
        if state is not None:
            leader = self._draw_cars(simulation)
            if self.show_sensors and leader is not None:
                self._draw_sensors(simulation, leader)

        self._draw_hud(simulation, status or {})
        pygame.display.flip()
        if not self.fast:
            self._clock.tick(self.config.render.fps)

    def _draw_centreline(self, track: Track) -> None:
        pygame = self._pg
        points = [(float(x), float(y)) for x, y in track.centreline]
        if len(points) > 2:
            pygame.draw.lines(self._screen, CENTRELINE_COLOUR, True, points, 1)

    def _draw_cars(self, simulation: Simulation) -> int | None:
        """Draw living cars, highlighting the leader. Returns the leader's index."""
        pygame = self._pg
        state = simulation.state
        assert state is not None
        alive = np.flatnonzero(state.alive)
        if len(alive) == 0:
            return None

        tracker = simulation.fitness
        leader = int(alive[int(np.argmax(tracker.high_water[alive]))]) if tracker else int(alive[0])

        # Cap the draw count: a 1000-car population is a rendering problem, not a
        # simulation one, and the leader must always be visible. It is drawn *last* rather
        # than in index order, because at the start of a generation the whole population
        # spawns on the same pixel and whichever car has the highest index would otherwise
        # paint over the highlight.
        limit = self.config.render.max_cars_drawn
        others = alive[alive != leader]
        drawn = np.append(others[: max(limit - 1, 0)], leader)

        half_l = self.config.car.length_px / 2.0
        half_w = self.config.car.width_px / 2.0
        corners = np.array(
            [(half_l, -half_w), (half_l, half_w), (-half_l, half_w), (-half_l, -half_w)]
        )
        for index in drawn:
            x = float(state.x[index])
            y = float(state.y[index])
            heading = float(state.heading[index])
            colour = LEADER_COLOUR if index == leader else CAR_COLOUR

            if self._sprite is not None:
                # The sprite already points along +x (see _load_sprite), and pygame rotates
                # counter-clockwise on screen just as our headings do -- the y flip is
                # applied when the state advances, not here -- so the heading passes
                # straight through.
                rotated = pygame.transform.rotate(self._sprite, math.degrees(heading))
                self._screen.blit(rotated, rotated.get_rect(center=(x, y)))
                if index == leader:
                    pygame.draw.circle(self._screen, LEADER_COLOUR, (int(x), int(y)), 12, 1)
            else:
                cos_h, sin_h = math.cos(heading), math.sin(heading)
                quad = [
                    (
                        x + along * cos_h + across * -sin_h,
                        # Minus on both sin terms: screen y grows downwards.
                        y - along * sin_h - across * cos_h,
                    )
                    for along, across in corners
                ]
                pygame.draw.polygon(self._screen, colour, quad)
        return leader

    def _draw_sensors(self, simulation: Simulation, car: int) -> None:
        """Draw the leader's rays at their measured lengths."""
        pygame = self._pg
        state = simulation.state
        assert state is not None
        sensors = self.config.sensors
        index = np.array([car])
        distances = simulation.observations(index)[0, : len(sensors.angles_deg)]

        x, y = float(state.x[car]), float(state.y[car])
        heading = float(state.heading[car])
        for angle_deg, normalised in zip(sensors.angles_deg, distances, strict=True):
            theta = heading + math.radians(angle_deg)
            length = float(normalised) * sensors.max_range_px
            end = (x + math.cos(theta) * length, y - math.sin(theta) * length)
            hit = normalised < 0.999
            pygame.draw.line(
                self._screen, SENSOR_HIT_COLOUR if hit else SENSOR_COLOUR, (x, y), end, 1
            )

    def _draw_hud(self, simulation: Simulation, status: dict[str, Any]) -> None:
        pygame = self._pg
        state = simulation.state
        fields: list[tuple[str, str]] = [(str(k), str(v)) for k, v in status.items()]
        if state is not None:
            tracker = simulation.fitness
            fields.append(("alive", f"{state.num_alive}/{len(state)}"))
            fields.append(("step", str(simulation.step_index)))
            if tracker is not None:
                fields.append(("best laps", f"{float(tracker.high_water.max()):.3f}"))
        if self.paused:
            fields.append(("", "PAUSED"))
        if self.fast:
            fields.append(("", "FAST"))

        line_height = self.config.render.hud_font_size
        panel = pygame.Surface((_HUD_WIDTH, line_height * len(fields) + 12), pygame.SRCALPHA)
        panel.fill((*HUD_BG, 205))
        for row, (label, value) in enumerate(fields):
            text = f"{label}: {value}" if label else value
            colour = HUD_FG if label else HUD_DIM
            panel.blit(self._font.render(text, True, colour), (8, 6 + row * line_height))
        self._screen.blit(panel, self._hud_origin)
