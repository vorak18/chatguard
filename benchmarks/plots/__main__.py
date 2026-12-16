"""`python -m benchmarks.plots`: redraws docs/img from the newest report."""

import argparse
import json
import logging
from pathlib import Path

from benchmarks.plots.render import render
from benchmarks.report import RESULTS


def newest_report(results_dir: Path) -> Path:
    reports = list(results_dir.glob("report-*.json"))
    if not reports:
        raise FileNotFoundError(f"no report-*.json in {results_dir}: run the bench targets first")
    return max(reports, key=lambda path: str(json.loads(path.read_text(encoding="utf-8"))["generated_at"]))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.plots", description=__doc__)
    parser.add_argument("--report", type=Path, help="default: the newest one in benchmarks/results")
    parser.add_argument("--out", type=Path, default=Path("docs/img"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = args.report or newest_report(RESULTS)
    intervals = report.with_name(report.name.replace("report-", "intervals-"))
    for path in render(report, intervals, args.out):
        logging.getLogger("benchmarks.plots").info("wrote %s", path)


if __name__ == "__main__":
    main()
