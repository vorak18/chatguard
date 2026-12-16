import argparse
import json
import logging
from pathlib import Path

from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED
from ml.data.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.data", description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("var/data/raw/dataset.txt"))
    parser.add_argument("--deobf", type=Path, required=True, help="binary built from ./cmd/deobf")
    parser.add_argument("--out", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    manifest = run_pipeline(
        raw_path=args.raw,
        deobf_binary=args.deobf,
        out_dir=args.out,
        manifest_path=args.manifest,
        seed=args.seed,
    )
    print(json.dumps({"dedup": manifest["dedup"], "splits": manifest["splits"]}, indent=2))


if __name__ == "__main__":
    main()
