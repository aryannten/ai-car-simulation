"""Compatibility shim. Use ``neatcar replay`` instead.

``python replay.py`` still works; it forwards to :func:`neatcar.cli.main`. The real
implementation is :func:`neatcar.replay.replay`.

Note that genomes saved by the prototype declare 5 inputs, while the default sensor
configuration now produces 6 (five rays plus normalised speed). :func:`neatcar.replay.load_genome`
detects that and explains it rather than failing inside the network. Those genomes were
trained under the old ``abs(angular_progress)`` fitness, which scored driving backwards
just as highly as driving forwards, so retraining is the right answer anyway.
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from neatcar.cli import main

    sys.exit(main(["replay", *sys.argv[1:]]))
