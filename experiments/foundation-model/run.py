from __future__ import annotations

import json
from pathlib import Path

from autoace.pipeline import Approach, analyze_file


def run(path: Path):
    pred, meta = analyze_file(path, approach=Approach.FOUNDATION)
    return pred, meta


if __name__ == "__main__":
    import sys

    p = Path(sys.argv[1])
    pred, meta = run(p)
    print(json.dumps({"prediction": pred.model_dump(), "meta": meta}, indent=2))
