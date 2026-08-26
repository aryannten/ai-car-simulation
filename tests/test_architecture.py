"""Mechanical enforcement of the dependency ladder in ``CLAUDE.md``.

That rule -- *the simulation core depends only on NumPy and Pillow* -- is the one thing in
this codebase that cannot be checked by reading a diff, because a violation is a single
plausible-looking import line and everything keeps working on the developer's machine. It
only fails later, somewhere expensive:

* headless training on a server with no SDL,
* ``ProcessPoolExecutor`` workers, which would each pay an SDL init,
* CI, which has no video device,
* and the tests themselves, which pass lambdas where NEAT networks go.

So it is tested three ways, because each catches what the others miss:

**Import-time**, in a subprocess, asserting ``sys.modules``. This is the ground truth --
it catches a transitive leak through a module that looks innocent.

**Statically**, over the AST of every file. This catches a violation in a module no test
imports, and catches a *lazy* import inside a function, which ``sys.modules`` cannot see
until that function runs.

**At runtime**, with the forbidden packages sabotaged in ``sys.modules`` and a full episode
driven to completion. This is the one that catches an import buried in a rarely-taken
branch of ``step``.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import neatcar

#: The installed package directory, so the checks run against what is importable rather
#: than against a source tree that may not be the one on ``sys.path``.
PACKAGE = Path(neatcar.__file__).parent

#: Every module in the package, as importable dotted names.
MODULES = sorted(p.stem for p in PACKAGE.glob("*.py") if p.stem != "__init__")

#: Packages the core must not touch, and the modules allowed to mention each *anywhere*,
#: including inside a function body.
#:
#: ``neat`` is a hard install dependency rather than an extra -- ``neatcar train`` is the
#: point of the package -- so this is a rule about *imports*, not about what pip fetches.
#: ``pygame`` and ``matplotlib`` are extras, which
#: :func:`test_the_optional_extras_stay_optional` checks separately.
MAY_MENTION = {
    "neat": {"training", "replay"},
    "pygame": {"render"},
    "matplotlib": {"metrics"},
}

#: The stricter rule: who may import each package at **module scope**, where it becomes a
#: cost paid by every importer. ``render`` and ``metrics`` drop out -- both import their
#: heavy dependency inside the function that needs it, which is what keeps
#: ``import neatcar.render`` free of SDL.
MAY_IMPORT_EAGERLY = {
    "neat": {"training", "replay"},
    "pygame": set(),
    "matplotlib": set(),
}

#: The internal dependency graph, as declared by ``CLAUDE.md``'s ladder. Each module's
#: module-scope ``neatcar`` imports must be a subset of its entry. Written out rather than
#: computed so that adding an edge is a deliberate edit to this table.
LADDER: dict[str, set[str]] = {
    "config": set(),
    "logging_setup": set(),
    "geometry": set(),
    "assets": set(),
    "metrics": set(),
    "track": {"config", "assets", "geometry"},
    "car": {"config", "geometry", "track"},
    "fitness": {"config"},
    "simulation": {"config", "car", "fitness", "track"},
    "evaluators": {"config", "simulation", "track"},
    "render": {"config", "simulation", "track"},
    "training": {"config", "evaluators", "metrics", "simulation", "track"},
    "replay": {"config", "evaluators", "simulation", "track", "training"},
    "cli": {"config", "logging_setup"},
}

#: Modules that make up the core: importable, and runnable, with no NEAT and no pygame.
CORE = ("config", "geometry", "assets", "track", "car", "fitness", "simulation", "evaluators")

#: The glue, which is allowed to reach for the heavy dependencies.
GLUE = ("metrics", "logging_setup", "training", "replay", "render", "cli")


# -- helpers ---------------------------------------------------------------------------------


def run_python(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter.

    A subprocess is not optional here: pytest has already imported half the package, and
    ``tests/conftest.py`` pulls in pygame indirectly on some platforms, so an in-process
    ``sys.modules`` assertion would be meaningless. *cwd* is a scratch directory so the
    repository's root-level compatibility shims cannot shadow anything.
    """
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
    )


def module_ast(name: str) -> ast.Module:
    return ast.parse((PACKAGE / f"{name}.py").read_text(encoding="utf-8"))


def imported_roots(node: ast.AST) -> set[str]:
    """Top-level package names imported by a single import statement."""
    if isinstance(node, ast.Import):
        return {alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        # `from . import x` has no module; relative imports are internal by definition.
        return {node.module.split(".")[0]} if node.module and node.level == 0 else {"neatcar"}
    return set()


def all_imports(name: str) -> set[str]:
    """Every package imported anywhere in a module, including inside functions."""
    return {root for node in ast.walk(module_ast(name)) for root in imported_roots(node)}


def module_scope_imports(name: str) -> set[str]:
    """Packages imported at module scope only -- what ``import`` actually costs."""
    roots: set[str] = set()
    for node in module_ast(name).body:
        roots |= imported_roots(node)
    return roots


def neatcar_submodules(name: str) -> set[str]:
    """``neatcar.x`` submodules a module imports at module scope, as bare names."""
    found: set[str] = set()
    for node in module_ast(name).body:
        if isinstance(node, ast.Import):
            found |= {
                alias.name.split(".", 2)[1]
                for alias in node.names
                if alias.name.startswith("neatcar.")
            }
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("neatcar."):
                found.add(node.module.split(".", 2)[1])
            elif node.module == "neatcar":
                # `from neatcar import geometry` -- the names are the submodules.
                found |= {alias.name for alias in node.names}
    return found & set(MODULES)


# -- import-time: the ground truth ------------------------------------------------------------


@pytest.mark.parametrize("module", CORE)
@pytest.mark.parametrize("heavy", sorted(MAY_MENTION))
def test_importing_a_core_module_pulls_in_nothing_heavy(
    module: str, heavy: str, tmp_path: Path
) -> None:
    """The rule as stated, one cell of the matrix at a time.

    Parametrised rather than looped so a failure names the offending pair instead of
    reporting that "the core is dirty".
    """
    result = run_python(
        f"import neatcar.{module}, sys; assert {heavy!r} not in sys.modules, sorted(sys.modules)",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_importing_the_whole_core_at_once_stays_clean(tmp_path: Path) -> None:
    """The check from the plan, verbatim, because a leak can be an interaction."""
    imports = ", ".join(f"neatcar.{name}" for name in CORE)
    result = run_python(
        f"import {imports}, sys\n"
        "leaked = sorted(n for n in ('pygame', 'neat', 'matplotlib') if n in sys.modules)\n"
        "assert not leaked, leaked\n"
        "print('core clean')\n",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "core clean"


def test_importing_the_package_root_stays_clean(tmp_path: Path) -> None:
    """``neatcar/__init__.py`` re-exports the config types, so it must not widen the graph."""
    result = run_python(
        "import neatcar, sys; assert not {'pygame', 'neat', 'matplotlib'} & set(sys.modules)",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_the_cli_imports_without_neat_or_pygame(tmp_path: Path) -> None:
    """``neatcar --help`` and ``neatcar info`` must work on a bare install.

    Every heavy command imports what it needs inside itself, which is also what makes
    ``tests/test_cli.py``'s argument-guard tests possible.
    """
    result = run_python(
        "import neatcar.cli, sys; assert not {'pygame', 'neat', 'matplotlib'} & set(sys.modules)",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_the_renderer_does_not_import_pygame_until_it_is_used(tmp_path: Path) -> None:
    """``render.py`` is the only module allowed to touch pygame, and only lazily.

    Otherwise ``import neatcar.render`` from a headless worker would initialise SDL, which
    is the cost the whole ladder exists to avoid.
    """
    result = run_python(
        "import neatcar.render, sys; assert 'pygame' not in sys.modules, 'render imported SDL'",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_metrics_does_not_import_matplotlib_until_it_plots(tmp_path: Path) -> None:
    result = run_python(
        "import neatcar.metrics, sys; assert 'matplotlib' not in sys.modules",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


def test_training_is_where_neat_lives(tmp_path: Path) -> None:
    """The positive half of the rule: NEAT is *expected* here, and pygame still is not.

    Without this, deleting the NEAT import from ``training.py`` would make every other
    test in this module pass more easily.
    """
    result = run_python(
        "import neatcar.training, sys\n"
        "assert 'neat' in sys.modules, 'training no longer imports neat'\n"
        "assert 'pygame' not in sys.modules, 'training imported SDL'\n",
        tmp_path,
    )
    assert result.returncode == 0, result.stderr


# -- statically: what sys.modules cannot see --------------------------------------------------


@pytest.mark.parametrize("heavy", sorted(MAY_MENTION))
def test_only_the_permitted_modules_mention_a_heavy_dependency(heavy: str) -> None:
    """Catches a *lazy* import, which the subprocess checks cannot see until it runs.

    ``CLAUDE.md`` is explicit that ``simulation.py``, ``car.py``, ``track.py`` and
    ``evaluators.py`` must never import ``neat`` -- not at module scope, and not inside a
    function either. Only whole modules are exempted, never a layer: ``render`` may say
    ``pygame`` because it is the renderer, and nothing else may.
    """
    allowed = MAY_MENTION[heavy]
    offenders = {name for name in MODULES if heavy in all_imports(name)}
    assert offenders <= allowed, f"{heavy} imported by {sorted(offenders - allowed)}"


@pytest.mark.parametrize("heavy", sorted(MAY_IMPORT_EAGERLY))
def test_a_heavy_dependency_is_never_imported_at_module_scope(heavy: str) -> None:
    """The static twin of the subprocess checks, and stricter than the mention rule.

    ``render`` and ``metrics`` are permitted to *name* pygame and matplotlib, but only from
    inside the function that needs them -- a module-scope import there would make
    ``import neatcar.render`` initialise SDL, which is the cost every worker process would
    then pay. This catches that regression from the AST alone, so it fails in a checkout
    where pygame is not even installed.
    """
    allowed = MAY_IMPORT_EAGERLY[heavy]
    offenders = {name for name in MODULES if heavy in module_scope_imports(name)}
    assert offenders <= allowed, f"{heavy} eagerly imported by {sorted(offenders - allowed)}"


@pytest.mark.parametrize("module", MODULES)
def test_a_module_only_imports_what_the_ladder_allows(module: str) -> None:
    """The internal graph, checked against the declared table."""
    assert module in LADDER, f"{module} is not in the declared ladder"
    actual = neatcar_submodules(module)
    assert actual <= LADDER[module], f"{module} newly imports {sorted(actual - LADDER[module])}"


def test_the_ladder_has_no_cycles() -> None:
    """A cycle would make the layering decorative, and import order load-bearing.

    Checked against the declared table by repeatedly stripping modules whose dependencies
    are already accounted for; anything left over is in a cycle.
    """
    remaining = {name: set(deps) for name, deps in LADDER.items()}
    placed: set[str] = set()
    while remaining:
        ready = {name for name, deps in remaining.items() if deps <= placed}
        assert ready, f"cyclic or unresolvable: {sorted(remaining)}"
        placed |= ready
        remaining = {n: d for n, d in remaining.items() if n not in ready}
    assert placed == set(LADDER)


@pytest.mark.parametrize("module", CORE)
def test_the_core_never_imports_the_glue(module: str) -> None:
    """Upward edges are how a core module ends up needing NEAT by accident."""
    upward = all_imports(module) & {f"neatcar.{name}" for name in GLUE}
    reached = neatcar_submodules(module) & set(GLUE)
    assert not upward and not reached, f"{module} reaches up to {sorted(reached | upward)}"


def test_no_module_builds_anything_at_import_time() -> None:
    """Prototype defect 4: ``import main`` opened a window.

    ``pygame.init()``, ``set_mode()`` and a ``Track`` were all constructed at module scope,
    so importing the module was a side effect. The replacement rule from ``CLAUDE.md`` is
    "nothing mutable at module scope"; this checks the specific shapes that caused it.
    """
    forbidden = {"Track", "Simulation", "Renderer", "Config", "init", "set_mode", "mkdir"}
    for name in MODULES:
        for node in module_ast(name).body:
            if not isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign)):
                continue
            for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
                called = getattr(call.func, "id", None) or getattr(call.func, "attr", None)
                assert called not in forbidden, f"{name} calls {called}() at import time"


def test_only_the_cli_prints() -> None:
    """``CLAUDE.md``: no ``print()`` in library code, because a library writing to stdout
    corrupts ``neatcar info > config.toml`` and is invisible to logging configuration."""
    printers = {name for name in MODULES if _counts_prints(name)}
    assert printers == {"cli"}


def _counts_prints(name: str) -> int:
    return sum(
        1
        for node in ast.walk(module_ast(name))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "print"
    )


@pytest.mark.parametrize("module", MODULES)
def test_every_module_declares_its_public_surface(module: str) -> None:
    """``__all__`` is what makes "public" reviewable, and star-imports predictable."""
    imported = __import__(f"neatcar.{module}", fromlist=["__all__"])
    exported = getattr(imported, "__all__", None)
    assert exported, f"neatcar.{module} has no __all__"
    for name in exported:
        assert hasattr(imported, name), f"neatcar.{module}.__all__ names missing {name}"


# -- at runtime: the branch nothing imported ---------------------------------------------------


def test_a_full_episode_runs_with_neat_and_pygame_sabotaged(tmp_path: Path) -> None:
    """The strongest form of the rule: not just importable without them, but *runnable*.

    A lazy ``import neat`` inside a rarely-taken branch of ``step`` would pass every check
    above. Here the two packages are poisoned in ``sys.modules`` before the core is
    touched, so reaching for either raises, and then a real episode is driven to
    completion with a plain lambda where an evolved network would go.

    That the policy is a lambda is the point of :mod:`neatcar.evaluators` existing.
    """
    script = """
import sys, types

# A module object that raises on any attribute access, so `import neat` succeeds at the
# import statement and then fails the moment anything is used. Poisoning sys.modules is
# more faithful than blocking the finder: it also catches a module that imports neat
# defensively inside a try/except ImportError.
class Poisoned(types.ModuleType):
    def __getattr__(self, name):
        raise AssertionError(f"the core touched {self.__name__}.{name}")

for name in ("neat", "pygame", "matplotlib"):
    sys.modules[name] = Poisoned(name)

import math

import numpy as np
from PIL import Image

from neatcar.config import Config, PathConfig, SimConfig, TrackConfig
from neatcar.evaluators import evaluate_policies
from neatcar.track import Track

root = sys.argv[1] if len(sys.argv) > 1 else "."

size, centre, inner, outer = 240, 119.5, 60.0, 90.0
ys, xs = np.mgrid[0:size, 0:size]
radius = np.hypot(xs - centre, ys - centre)
wall = ~((radius >= inner) & (radius <= outer))
Image.fromarray(np.where(wall, 255, 0).astype(np.uint8), mode="L").save(root + "/border.png")

config = Config(
    paths=PathConfig(root=root),
    track=TrackConfig(
        surface_image="no-surface.png",
        border_image="border.png",
        width=size,
        height=size,
        centreline_bands=120,
        cache_dir=".cache",
    ),
    sim=SimConfig(max_steps=1500, max_steps_per_car=1500),
)

RIGHT, RIGHT_45, LEFT_45, LEFT, SPEED = 0, 1, 3, 4, 5

def follower(obs):
    steering = (obs[LEFT_45] - obs[RIGHT_45]) * 8.0 + (obs[LEFT] - obs[RIGHT]) * 10.0
    return steering, (0.5 - obs[SPEED]) * 5.0

result = evaluate_policies([follower], config, track=Track.from_config(config))
assert result.best_fitness > 4000.0, result.best_fitness
print(f"lapped clean: {result.best_fitness:.1f}")
"""
    result = run_python(script.replace("sys.argv[1]", repr(tmp_path.as_posix())), tmp_path)
    assert result.returncode == 0, result.stderr
    assert "lapped clean" in result.stdout


# -- packaging ---------------------------------------------------------------------------------


def repo_pyproject() -> dict[str, object] | None:
    """The repository's ``pyproject.toml``, or ``None`` when running against a wheel."""
    for candidate in (PACKAGE.parents[2], Path.cwd()):
        path = candidate / "pyproject.toml"
        if path.is_file():
            return tomllib.loads(path.read_text(encoding="utf-8"))
    return None


def test_the_optional_extras_stay_optional() -> None:
    """The packaging expression of the same rule.

    ``pip install neatcar`` on a headless training box must not drag in SDL or a plotting
    stack. Both live in extras; ``neat`` is deliberately a base dependency because
    training is the package's reason to exist.
    """
    project = repo_pyproject()
    if project is None:
        pytest.skip("not running from a source checkout")

    base = " ".join(project["project"]["dependencies"])  # type: ignore[index,call-overload]
    assert "pygame" not in base
    assert "matplotlib" not in base
    assert "numpy" in base and "pillow" in base

    extras = project["project"]["optional-dependencies"]  # type: ignore[index]
    assert any("pygame" in spec for spec in extras["render"])  # type: ignore[index]
    assert any("matplotlib" in spec for spec in extras["plots"])  # type: ignore[index]


def test_the_package_ships_its_type_marker() -> None:
    """``py.typed`` is what makes the annotations visible to a consumer's type checker."""
    assert (PACKAGE / "py.typed").is_file()

    project = repo_pyproject()
    if project is None:
        pytest.skip("not running from a source checkout")
    package_data = project["tool"]["setuptools"]["package-data"]  # type: ignore[index]
    assert "py.typed" in package_data["neatcar"]  # type: ignore[index]
