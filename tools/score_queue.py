"""Command-line interface to the same scorer used in the analytic example."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cracktwin.scoring import main

if __name__ == "__main__":
    main()
