"""`python -m benchmarks.adversarial`: var/bench/*.jsonl from the test split."""

import argparse
import logging
from pathlib import Path

from benchmarks.adversarial.generate import DEFAULT_GOLDEN, DEFAULT_OUT, generate
from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.adversarial", description=__doc__)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    generate(args.processed, args.data_manifest, args.out, args.golden)


if __name__ == "__main__":
    main()
