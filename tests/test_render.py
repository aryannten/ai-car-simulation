"""Tests for :mod:`neatcar.render`.

``CLAUDE.md`` names this module and :mod:`neatcar.training` as the two least-verified parts
of the rebuild, and it is the harder of the two to check by reading: a renderer that is
subtly wrong still produces a window that looks broadly right.

So the assertions here are pixel-level and geometric rather than "it did not raise":

* **The transpose.** Arrays are ``[y, x]``; ``pygame.surfarray.make_surface`` wants
  ``(width, height, 3)``. Getting it backwards on a square track is invisible, which is why
  every fixture here is 300x200 -- the wrong transpose produces a 200x300 surface and the
  test fails on the first assertion.
* **The sprite orientation.** :meth:`Renderer._load_sprite` rotates *then* scales, and its
  docstring explains why the obvious order squashes the car.
  :func:`test_a_nose_up_sprite_ends_up_pointing_along_plus_x` is that explanation as an
  assertion.
* **Read-only rendering.** The module's contract is that a bug here cannot change a
  training result. :func:`test_drawing_never_touches_the_simulation` snapshots every
  mutable array either side of a frame.
* **The event handling**, which is the only part a user interacts with directly and is not
  reachable from any other test.

Everything runs under ``SDL_VIDEODRIVER=dummy``, which is also how CI runs it: no video
device, no window, real SDL surfaces.

The corridor road sits at y 90..109 while the HUD panel occupies the top ~70 rows, so
pixel assertions about cars and rays are never fighting the translucent panel for the same
pixel. That is deliberate -- an earlier draft put the road at y=40 and the HUD blended over
every car it was trying to find.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neatcar.config import Config, PathConfig, RenderConfig, SensorConfig
from neatcar.simulation import Simulation
from neatcar.track import Track
from tests.conftest import corridor_track, corridor_wall_mask

pygame = pytest.importorskip("pygame", reason="rendering needs pygame-ce")

from neatcar.render import (  # noqa: E402
    CAR_COLOUR,
    CENTRELINE_COLOUR,
    LEADER_COLOUR,
    ROAD_COLOUR,
    SENSOR_COLOUR,
    SENSOR_HIT_COLOUR,
    WALL_COLOUR,
    Renderer,
    ViewCommand,
)

pytestmark = pytest.mark.render

#: Corridor geometry. Wide and short, so a transposed surface is the wrong shape, and with
#: the road low enough that the HUD panel cannot overlap it.
WIDTH, HEIGHT = 300, 200
ROAD_TOP, ROAD_BOTTOM = 90, 110
MIDLINE = 100.0


# -- fixtures ---------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def headless_sdl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the dummy video driver.

    Set per test rather than once per session because :meth:`Renderer.close` calls
    ``pygame.quit()``, so the driver is re-selected on the next ``open``.
    """
    monkeypatch.setitem(os.environ, "SDL_VIDEODRIVER", "dummy")
    monkeypatch.setitem(os.environ, "SDL_AUDIODRIVER", "dummy")


@pytest.fixture
def render_config(tmp_path: Path) -> Config:
    """A config with no car sprite, so cars are drawn as collision quads.

    Quads are the interesting case: they are built from the same half-extents
    :func:`neatcar.car.collides` probes, so what is drawn is the real footprint and its
    geometry is checkable. ``fps`` is raised so the frame-rate cap does not make the suite
    sleep through its own assertions.
    """
    return Config(
        paths=PathConfig(root=str(tmp_path)),
        render=RenderConfig(car_image="no-sprite.png", hud_font_size=16, fps=480),
    )


@pytest.fixture
def wall() -> np.ndarray:
    return corridor_wall_mask(height=HEIGHT, width=WIDTH, top=ROAD_TOP, bottom=ROAD_BOTTOM)


@pytest.fixture
def track(wall: np.ndarray) -> Track:
    return corridor_track(wall, midline_y=MIDLINE)


@pytest.fixture
def renderer(render_config: Config, track: Track) -> Iterator[Renderer]:
    with Renderer(render_config) as instance:
        instance.open(track)
        pygame.event.clear()
        yield instance


@pytest.fixture
def simulation(render_config: Config, track: Track) -> Simulation:
    """Three cars strung out along the corridor, one step in.

    Spawn jitter defaults to zero, so ``reset`` puts all three on the same pixel; they are
    moved 90px apart afterwards -- three times the car's length -- so that a pixel
    assertion about one car cannot be satisfied by another drawn on top of it.
    """
    sim = Simulation.create(render_config, track)
    sim.reset(3)
    state = sim.state
    assert state is not None
    state.x[:] = [60.0, 150.0, 240.0]
    state.y[:] = MIDLINE
    sim.step(np.zeros((3, 2)))
    return sim


def press(key: int) -> None:
    """Queue a key-down event for the next :meth:`Renderer.pump`."""
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))


def has_colour(surface: object, colour: tuple[int, int, int]) -> bool:
    """True when any pixel of *surface* is exactly *colour*.

    Exact rather than nearest, because every colour asserted here is drawn opaque by
    ``pygame.draw`` -- a near-miss would mean something blended over it, which is the bug.
    """
    pixels = pygame.surfarray.array3d(surface)
    return bool((pixels == np.array(colour)).all(axis=2).any())


# -- construction without a window -------------------------------------------------------------


def test_a_renderer_is_inert_until_it_is_opened(
    render_config: Config, simulation: Simulation
) -> None:
    """Constructing one must not touch SDL.

    ``neatcar.cli`` builds a renderer before anything is known to work, and every method
    has to tolerate being called on it -- ``pygame.init()`` at construction time would
    reintroduce prototype defect 4 one level down.
    """
    instance = Renderer(render_config)
    assert instance.pump() == ViewCommand()
    instance.draw(simulation)  # a no-op, not an AttributeError on a None screen
    instance.close()  # safe with nothing open
    instance.close()  # and safe twice


def test_a_closed_renderer_goes_back_to_being_inert(
    renderer: Renderer, simulation: Simulation
) -> None:
    """The window can close while the training loop is still running its last generation."""
    renderer.close()
    assert renderer._screen is None
    assert renderer.pump() == ViewCommand()
    renderer.draw(simulation)


def test_overlay_flags_default_from_the_config_but_can_be_overridden(tmp_path: Path) -> None:
    config = Config(
        paths=PathConfig(root=str(tmp_path)),
        render=RenderConfig(show_sensors=True, show_centreline=True),
    )
    assert Renderer(config).show_sensors is True
    assert Renderer(config).show_centreline is True
    # An explicit False must survive __post_init__'s None-filling, or the flag is
    # write-only from the CLI's point of view.
    assert Renderer(config, show_sensors=False).show_sensors is False


def test_a_view_command_is_falsey_when_nothing_was_asked_for() -> None:
    """Callers write ``if command:``, so the empty case has to be false."""
    assert not ViewCommand()
    assert ViewCommand(quit=True)
    assert ViewCommand(restart=True)


# -- the window and its static surfaces --------------------------------------------------------


def test_the_window_matches_the_track_dimensions(renderer: Renderer, track: Track) -> None:
    """The corridor is 300 wide by 200 tall; a transposed surface would be 200x300."""
    assert (track.width, track.height) == (WIDTH, HEIGHT)
    assert renderer._screen.get_size() == (WIDTH, HEIGHT)
    assert renderer._background.get_size() == (WIDTH, HEIGHT)


def test_the_fallback_background_is_the_wall_mask_itself(renderer: Renderer, track: Track) -> None:
    """With no artwork the honest view is the mask, because the mask is what cars hit.

    Sampling a road *and* a wall pixel at known coordinates is what pins down the ``[y, x]``
    to ``(x, y)`` conversion: the road runs y 90..109, so (150, 100) is road and (150, 5) is
    wall. Swap the axes and both samples land in the wall.
    """
    assert not track.wall[100, 150]
    assert track.wall[5, 150]

    assert renderer._background.get_at((150, 100))[:3] == ROAD_COLOUR
    assert renderer._background.get_at((150, 5))[:3] == WALL_COLOUR


def test_the_artwork_is_used_when_the_track_carries_one(
    render_config: Config, track: Track
) -> None:
    """``Track.surface`` is the rendering-only field, and the only user of it is here.

    The fill is asymmetric left-to-right, so a transposed blit would put the red on the top
    half instead of the left half and both assertions would fail.
    """
    surface = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    surface[:, : WIDTH // 2] = (200, 30, 30)
    surface[:, WIDTH // 2 :] = (30, 30, 200)

    with Renderer(render_config) as instance:
        instance.open(replace(track, surface=surface))
        assert instance._background.get_size() == (WIDTH, HEIGHT)
        assert instance._background.get_at((10, 100))[:3] == (200, 30, 30)
        assert instance._background.get_at((290, 100))[:3] == (30, 30, 200)


def test_a_missing_sprite_falls_back_to_quads(
    render_config: Config, track: Track, caplog: pytest.LogCaptureFixture
) -> None:
    """A checkout with no assets still renders; it just draws the collision footprint."""
    with (
        caplog.at_level(logging.INFO, logger="neatcar.render"),
        Renderer(render_config) as instance,
    ):
        instance.open(track)
        assert instance._sprite is None
    assert "drawing collision quads instead" in caplog.text


def test_a_nose_up_sprite_ends_up_pointing_along_plus_x(
    render_config: Config, track: Track, tmp_path: Path
) -> None:
    """The rotate-then-scale order, which the method's docstring calls out as the easy bug.

    The art points *up*, so it is 12 wide by 24 tall with its nose in the top half.
    ``sprite_forward_offset_deg`` is -90, a clockwise quarter turn, which puts the nose at
    +x -- and *then* scaling to ``(length_px, width_px)`` means what it says. Scaling first
    squashes a portrait image into landscape dimensions before turning it, so the car ends
    up 12x24 and drawn across its own direction of travel.

    Checked two ways, because the size alone would pass either order: the sprite is
    landscape, *and* its opaque half is the ``+x`` half.
    """
    portrait = Image.new("RGBA", (12, 24), (0, 0, 0, 0))
    portrait.paste((220, 40, 40, 255), (0, 0, 12, 12))  # the nose, at the top
    portrait.save(tmp_path / "car.png")
    config = replace(render_config, render=replace(render_config.render, car_image="car.png"))
    car = config.car

    with Renderer(config) as instance:
        instance.open(track)
        sprite = instance._sprite
        assert sprite is not None
        assert sprite.get_size() == (int(car.length_px), int(car.width_px)) == (24, 12)
        alpha = pygame.surfarray.array_alpha(sprite)  # indexed [x, y]

    assert alpha[12:, :].mean() > 200.0, "the nose is not on the +x side"
    assert alpha[:12, :].mean() < 55.0, "the tail is not transparent"


def test_a_corrupt_sprite_is_survivable(
    render_config: Config, track: Track, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A bad asset must degrade to quads, not take the window down with it."""
    (tmp_path / "car.png").write_bytes(b"this is not a PNG")
    config = replace(render_config, render=replace(render_config.render, car_image="car.png"))

    with caplog.at_level(logging.WARNING, logger="neatcar.render"), Renderer(config) as instance:
        instance.open(track)
        assert instance._sprite is None
    assert "could not load car sprite" in caplog.text


def test_the_hud_goes_in_the_emptiest_corner(render_config: Config) -> None:
    """A hardcoded top-left panel sits on this project's real racing line.

    Wall means grass, so the corner with the most wall is the one with the least to hide.
    Here the only road is carved out of the top-left, which is therefore the one corner the
    panel must not choose.
    """
    wall = np.ones((400, 400), dtype=bool)
    wall[20:60, 20:120] = False

    with Renderer(render_config) as instance:
        instance.open(corridor_track(wall, midline_y=40.0))
        assert instance._hud_origin != (10, 10)


# -- events ------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", [pygame.K_ESCAPE, pygame.K_q])
def test_escape_and_q_ask_to_quit(renderer: Renderer, key: int) -> None:
    press(key)
    assert renderer.pump().quit is True


def test_the_window_close_button_asks_to_quit(renderer: Renderer) -> None:
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    assert renderer.pump().quit is True


def test_r_asks_for_a_restart_without_quitting(renderer: Renderer) -> None:
    """Training reads this as "abandon this generation", replay as "run it again" -- which
    is why ``pump`` reports the request instead of acting on it."""
    press(pygame.K_r)
    command = renderer.pump()
    assert command.restart is True
    assert command.quit is False


@pytest.mark.parametrize("attribute, key", [("paused", pygame.K_SPACE), ("fast", pygame.K_f)])
def test_space_and_f_toggle_rather_than_latch(renderer: Renderer, attribute: str, key: int) -> None:
    assert getattr(renderer, attribute) is False
    press(key)
    renderer.pump()
    assert getattr(renderer, attribute) is True
    press(key)
    renderer.pump()
    assert getattr(renderer, attribute) is False


@pytest.mark.parametrize(
    "attribute, key", [("show_sensors", pygame.K_s), ("show_centreline", pygame.K_c)]
)
def test_s_and_c_toggle_the_overlays(renderer: Renderer, attribute: str, key: int) -> None:
    before = getattr(renderer, attribute)
    press(key)
    renderer.pump()
    assert getattr(renderer, attribute) is not before


def test_an_empty_queue_asks_for_nothing(renderer: Renderer) -> None:
    pygame.event.clear()
    assert renderer.pump() == ViewCommand()


def test_a_toggle_is_not_reported_as_a_command(renderer: Renderer) -> None:
    """Pausing must not read as a quit, or the loop would exit on SPACE."""
    press(pygame.K_SPACE)
    assert not renderer.pump()


# -- drawing -----------------------------------------------------------------------------------


def test_drawing_never_touches_the_simulation(renderer: Renderer, simulation: Simulation) -> None:
    """The module's central claim: a rendering bug cannot change a training result.

    Both overlays are on, so the sensor path -- which calls ``simulation.observations`` --
    is included. That call is the one plausible route from drawing back into the core.
    """
    renderer.show_sensors = True
    renderer.show_centreline = True
    state = simulation.state
    tracker = simulation.fitness
    assert state is not None and tracker is not None and simulation.reasons is not None

    names = ("x", "y", "heading", "speed", "alive", "crashed", "steps", "distance_px", "speed_sum")
    before = {name: getattr(state, name).copy() for name in names}
    before["high_water"] = tracker.high_water.copy()
    before["reasons"] = simulation.reasons.copy()
    step_index = simulation.step_index

    renderer.draw(simulation, {"gen": 1})

    after: dict[str, np.ndarray] = {name: getattr(state, name) for name in names}
    after["high_water"] = tracker.high_water
    after["reasons"] = simulation.reasons
    for name, original in before.items():
        assert np.array_equal(after[name], original), f"draw() mutated {name}"
    assert simulation.step_index == step_index


def test_a_frame_draws_the_leader_in_its_own_colour(
    renderer: Renderer, simulation: Simulation
) -> None:
    """The highlight is how you tell which car is winning, so it has to reach the screen."""
    renderer.draw(simulation)
    assert has_colour(renderer._screen, LEADER_COLOUR), "no leader-coloured pixel"
    assert has_colour(renderer._screen, CAR_COLOUR), "no follower-coloured pixel"


def test_the_leader_is_drawn_on_top_of_the_cars_it_overlaps(
    renderer: Renderer, simulation: Simulation
) -> None:
    """Every generation begins with the whole population on one pixel.

    Drawing in index order means the highest-indexed car paints over the highlight, so for
    the first few seconds of every generation you cannot see which car is leading -- the
    period you most want to. Two cars are stacked here deliberately, with the leader the
    *lower* index, which is the case index order gets wrong.
    """
    state = simulation.state
    tracker = simulation.fitness
    assert state is not None and tracker is not None
    state.x[1] = state.x[0]
    tracker.high_water[:] = [0.9, 0.5, 0.1]

    assert renderer._draw_cars(simulation) == 0
    assert renderer._screen.get_at((int(state.x[0]), int(MIDLINE)))[:3] == LEADER_COLOUR


def test_the_leader_is_the_car_with_the_most_progress(
    renderer: Renderer, simulation: Simulation
) -> None:
    """Chosen by high-water mark, not by index, or the highlight would be arbitrary."""
    tracker = simulation.fitness
    assert tracker is not None
    tracker.high_water[:] = [0.1, 0.9, 0.4]
    assert renderer._draw_cars(simulation) == 1


def test_a_retired_car_is_never_the_leader(renderer: Renderer, simulation: Simulation) -> None:
    """Otherwise the highlight parks on a wreck for the rest of the episode."""
    state = simulation.state
    tracker = simulation.fitness
    assert state is not None and tracker is not None
    tracker.high_water[:] = [0.1, 0.9, 0.4]
    state.alive[1] = False

    assert renderer._draw_cars(simulation) == 2


def test_an_empty_fleet_draws_nothing_and_says_so(
    renderer: Renderer, simulation: Simulation
) -> None:
    """The last frame of every episode: everything retired, and the window still presents."""
    state = simulation.state
    assert state is not None
    state.alive[:] = False

    assert renderer._draw_cars(simulation) is None
    renderer.draw(simulation)  # the HUD frame still goes out
    assert not has_colour(renderer._screen, LEADER_COLOUR)


def test_the_leader_survives_the_draw_cap(render_config: Config, track: Track) -> None:
    """A thousand-car population is a rendering problem, not a simulation one -- but
    capping the draw count must not hide the one car you opened the window to watch."""
    config = replace(render_config, render=replace(render_config.render, max_cars_drawn=2))
    simulation = Simulation.create(config, track)
    simulation.reset(8)
    simulation.step(np.zeros((8, 2)))
    tracker = simulation.fitness
    assert tracker is not None
    tracker.high_water[:] = 0.0
    tracker.high_water[7] = 1.0  # the leader sits outside the first two drawn

    with Renderer(config) as instance:
        instance.open(track)
        assert instance._draw_cars(simulation) == 7
        assert has_colour(instance._screen, LEADER_COLOUR)


def test_the_centreline_overlay_is_off_by_default_and_visible_when_on(
    renderer: Renderer, simulation: Simulation
) -> None:
    renderer.show_centreline = False
    renderer.draw(simulation)
    assert not has_colour(renderer._screen, CENTRELINE_COLOUR)

    renderer.show_centreline = True
    renderer.draw(simulation)
    assert has_colour(renderer._screen, CENTRELINE_COLOUR)


def test_the_sensor_overlay_separates_hits_from_clear_rays(
    render_config: Config, track: Track
) -> None:
    """Rays are drawn from the observation vector, so the overlay *is* the sensor reading.

    The corridor puts a wall 10px below the midline and 11px above it against a 100px
    range, so both side rays are hits and must be drawn in the hit colour -- while the
    forward ray runs the full 100px down an empty corridor and must not be. A single-colour
    overlay would pass a "some ray was drawn" check and tell you nothing.
    """
    config = replace(
        render_config,
        sensors=SensorConfig(angles_deg=(-90.0, 0.0, 90.0), max_range_px=100.0),
    )
    simulation = Simulation.create(config, track)
    simulation.reset(1)
    simulation.step(np.zeros((1, 2)))

    with Renderer(config, show_sensors=True) as instance:
        instance.open(track)
        instance.draw(simulation)
        assert has_colour(instance._screen, SENSOR_HIT_COLOUR), "no ray reported a wall"
        assert has_colour(instance._screen, SENSOR_COLOUR), "no ray ran clear"


def test_the_sensor_overlay_is_skipped_when_nothing_is_alive(
    render_config: Config, track: Track
) -> None:
    """``_draw_sensors`` takes a car index, and there is no car to take one from."""
    simulation = Simulation.create(render_config, track)
    simulation.reset(2)
    state = simulation.state
    assert state is not None
    state.alive[:] = False

    with Renderer(render_config, show_sensors=True) as instance:
        instance.open(track)
        instance.draw(simulation)
        assert not has_colour(instance._screen, SENSOR_COLOUR)
        assert not has_colour(instance._screen, SENSOR_HIT_COLOUR)


def test_fast_mode_drops_frames_but_not_steps(
    renderer: Renderer, simulation: Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Training runs far faster than 60fps, and watching it at 60fps throws that away.

    Fast mode must skip *presenting*, never stepping -- physics is not this module's to
    touch. Sixteen calls at one frame in eight is two flips, and all sixteen counted.
    """
    flips: list[int] = []
    monkeypatch.setattr(pygame.display, "flip", lambda *args: flips.append(1))

    renderer.fast = True
    renderer._frame = 0
    for _ in range(16):
        renderer.draw(simulation)

    assert len(flips) == 2
    assert renderer._frame == 16


def test_normal_mode_presents_every_frame(
    renderer: Renderer, simulation: Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    flips: list[int] = []
    monkeypatch.setattr(pygame.display, "flip", lambda *args: flips.append(1))

    for _ in range(5):
        renderer.draw(simulation)
    assert len(flips) == 5


def test_the_hud_is_drawn_over_the_track(renderer: Renderer, simulation: Simulation) -> None:
    """The panel is translucent, so "drawn" means the pixel changed, not that it is opaque."""
    renderer.draw(simulation)
    x, y = renderer._hud_origin
    inside = (x + 4, y + 4)
    assert renderer._screen.get_at(inside)[:3] != renderer._background.get_at(inside)[:3]


def test_the_hud_takes_caller_supplied_fields(renderer: Renderer, simulation: Simulation) -> None:
    """``neatcar.cli`` passes the generation number and genome path through here; a field
    the panel could not render would raise rather than being quietly dropped."""
    renderer.draw(simulation, {"gen": 12, "genome": "best_genome.pkl"})
    renderer.draw(simulation, {})
    renderer.draw(simulation, None)


def test_the_hud_grows_with_the_paused_and_fast_markers(
    renderer: Renderer, simulation: Simulation
) -> None:
    """A paused window that looks identical to a running one is a support question."""
    renderer.draw(simulation)
    plain = pygame.surfarray.array3d(renderer._screen).copy()

    renderer.paused = True
    renderer.fast = True
    renderer._frame = 7  # so the next fast-mode frame is the one that presents
    renderer.draw(simulation)

    assert not np.array_equal(pygame.surfarray.array3d(renderer._screen), plain)


def test_drawing_before_reset_is_a_no_op(render_config: Config, track: Track) -> None:
    """``Simulation.state`` is None until ``reset``, and the renderer is attached first."""
    simulation = Simulation.create(render_config, track)
    with Renderer(render_config) as instance:
        instance.open(track)
        instance.draw(simulation)  # no fleet yet: background and an empty HUD


# -- geometry ----------------------------------------------------------------------------------


def drawn_extent(surface: object, colour: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Bounding box of *colour* on *surface*, as ``(x_min, x_max, y_min, y_max)``."""
    pixels = pygame.surfarray.array3d(surface)  # (width, height, 3)
    xs, ys = np.nonzero((pixels == np.array(colour)).all(axis=2))
    assert len(xs), "nothing was drawn in that colour"
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def test_a_quad_is_drawn_where_the_car_actually_is(render_config: Config, track: Track) -> None:
    """The quad is the collision footprint, so its extent must be the car's footprint.

    At heading 0 a 24x12 car at (150, 100) covers x 138..162 and y 94..106. Off-by-a-half on
    the half-extents, or centring on a corner rather than the centre, both fail here.
    """
    simulation = Simulation.create(render_config, track)
    simulation.reset(1)
    state = simulation.state
    assert state is not None
    state.x[0], state.y[0], state.heading[0] = 150.0, MIDLINE, 0.0

    with Renderer(render_config) as instance:
        instance.open(track)
        instance._draw_cars(simulation)
        x_min, x_max, y_min, y_max = drawn_extent(instance._screen, LEADER_COLOUR)

    car = render_config.car
    assert x_min == pytest.approx(150 - car.length_px / 2, abs=1)
    assert x_max == pytest.approx(150 + car.length_px / 2, abs=1)
    assert y_min == pytest.approx(MIDLINE - car.width_px / 2, abs=1)
    assert y_max == pytest.approx(MIDLINE + car.width_px / 2, abs=1)


def test_a_rotated_car_is_drawn_facing_the_way_it_moves(
    render_config: Config, track: Track
) -> None:
    """The sign convention, at the one place it is easy to get backwards.

    Screen y grows downwards while headings are maths angles, so a car at +90 degrees points
    *up* the screen and its quad must be tall rather than wide. Drawing it wide would mean
    the picture and the physics disagree about which way the car faces -- exactly the class
    of bug ``CLAUDE.md`` flags about this axis flip.
    """
    simulation = Simulation.create(render_config, track)
    simulation.reset(1)
    state = simulation.state
    assert state is not None
    state.x[0], state.y[0], state.heading[0] = 150.0, MIDLINE, math.pi / 2

    with Renderer(render_config) as instance:
        instance.open(track)
        instance._draw_cars(simulation)
        x_min, x_max, y_min, y_max = drawn_extent(instance._screen, LEADER_COLOUR)

    car = render_config.car
    assert x_max - x_min == pytest.approx(car.width_px, abs=2)
    assert y_max - y_min == pytest.approx(car.length_px, abs=2)


def test_a_car_at_forty_five_degrees_is_drawn_on_the_diagonal(
    render_config: Config, track: Track
) -> None:
    """A quarter turn is symmetric enough to pass a mirrored rotation; 45 degrees is not.

    At +45 degrees the nose is up and to the right, so the topmost row of the quad must sit
    to the right of its bottommost row. Mirror the rotation and the diagonal tilts the other
    way while the bounding box stays identical.
    """
    simulation = Simulation.create(render_config, track)
    simulation.reset(1)
    state = simulation.state
    assert state is not None
    state.x[0], state.y[0], state.heading[0] = 150.0, MIDLINE, math.pi / 4

    with Renderer(render_config) as instance:
        instance.open(track)
        instance._draw_cars(simulation)
        pixels = pygame.surfarray.array3d(instance._screen)

    xs, ys = np.nonzero((pixels == np.array(LEADER_COLOUR)).all(axis=2))
    topmost = xs[ys == ys.min()].mean()
    bottommost = xs[ys == ys.max()].mean()
    assert topmost > bottommost, "the car is tilted the wrong way for a +45 degree heading"
