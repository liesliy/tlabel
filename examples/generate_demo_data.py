"""Regenerate the example datasets shipped in ``examples/data/``.

The example files are produced by the library itself, not hand-assembled, so
they cannot drift away from the current spec version: whatever ``tlabel.demo()``
produces and ``export()`` writes is by definition what the spec says.

Run from the repository root:

    python examples/generate_demo_data.py
"""

from pathlib import Path

import tlabel

OUT = Path(__file__).parent / "data"

#: filename -> built-in demo key passed to tlabel.demo()
DEMOS = {
    "demo_gelsight.json": "gelsight",
    "demo_paxini.json": "paxini",
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for filename, sensor in DEMOS.items():
        data = tlabel.demo(sensor)
        path = OUT / filename
        data.export(str(path))
        print(f"{filename}: {len(data.frames)} frames  (tlabel.demo({sensor!r}))")


if __name__ == "__main__":
    main()
