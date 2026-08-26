"""Compatibility shim. Use ``neatcar`` instead.

``python main.py`` keeps working -- it delegates to :func:`neatcar.cli.main` -- so old
notes, scripts and muscle memory do not break. Everything the prototype had in this file
now lives in the package:

===========================  ==============================================
prototype                    replacement
===========================  ==============================================
``eval_genomes``             :func:`neatcar.evaluators.run_episode`
``run_neat``                 :func:`neatcar.training.train`
module-scope ``pygame.init`` :meth:`neatcar.render.Renderer.open`
module-scope ``Track(...)``  :meth:`neatcar.track.Track.from_config`
===========================  ==============================================

The prototype ran ``pygame.init()``, ``set_mode()`` and built a ``Track`` at import
time, so merely importing it opened a window. This file has no import-time side effects.
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from neatcar.cli import main

    # No arguments means what `python main.py` used to mean: train with a window.
    sys.exit(main(sys.argv[1:] or ["train"]))
