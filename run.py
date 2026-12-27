"""Reproduce one or more numerical experiments from Section 5 or the A/B appendix."""

import argparse
import os
import time
from importlib import import_module
from pathlib import Path

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SECTIONS = {
    "5.1": "radius",
    "5.2": "estimation",
    "5.3": "conditioning",
    "5.4": "sensitivity",
    "5.5": "hyperspectral",
    "5.6": "portfolio",
    "ab": "ab",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sections",
        nargs="*",
        metavar="SECTION",
        help="Choose from " + ", ".join(SECTIONS) + ". Default: all experiments.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="CPU workers (default: up to 4)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs",
        help="Destination for generated tables and figures",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data",
        help="Root of the input data for Sections 5.5 and 5.6",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    selected = args.sections or SECTIONS
    if any(section not in SECTIONS for section in selected):
        parser.error("Choose sections from " + ", ".join(SECTIONS))
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
    inputs = {}
    if "5.5" in selected:
        from experiments.hyperspectral import CROPS

        inputs["5.5"] = [args.data / "hyperspectral" / (s + ".mat") for s in CROPS]
    if "5.6" in selected:
        from experiments.portfolio import FILE

        inputs["5.6"] = [args.data / FILE]
    for section in selected:
        for file in inputs.get(section, []):
            if not file.is_file():
                parser.error(f"Missing input {file} for Section {section}. See data/README.md.")
    args.output.mkdir(parents=True, exist_ok=True)
    for section in dict.fromkeys(selected):
        start = time.perf_counter()
        name = SECTIONS[section]
        label = "A/B appendix" if section == "ab" else f"Section {section} — {name}"
        print(label, flush=True)
        module = import_module("experiments." + name)
        with threadpool_limits(limits=1, user_api="blas"):
            if section in inputs:
                module.run(args.output, args.data)
            else:
                module.run(args.output, args.jobs)
        print(f"  Finished in {time.perf_counter() - start:.1f} s", flush=True)
    print(f"Output directory: {args.output.resolve()}")


if __name__ == "__main__":
    main()
