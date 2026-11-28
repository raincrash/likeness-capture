"""Copy the ICT-FaceKit files from a likeness checkout into this package.

likeness is the single source of the converted ICT model (its tools/convert_ict.py writes public/ict/). This
package bundles a copy so Python users don't need Node; run this after likeness regenerates the files:

    uv run python scripts/sync_ict.py ../likeness
"""

import shutil
import sys
from pathlib import Path

FILES = ("ict.json", "ict.bin", "ict-landmarks.json", "ict-landmarks.bin", "LICENSE-ICT-FaceKit")
DEST = Path(__file__).resolve().parents[1] / "src" / "likeness_capture" / "assets" / "ict"


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "../likeness") / "public" / "ict"
    for name in FILES:
        shutil.copy2(src / name, DEST / name)
        print(f"{src / name} -> {DEST / name}")


if __name__ == "__main__":
    main()
