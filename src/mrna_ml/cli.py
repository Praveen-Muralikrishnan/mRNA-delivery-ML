"""Command-line interface; paths in JSON configs are relative to that config."""
import argparse
from pathlib import Path

import pandas as pd

from .data import as_tasks, file_hash, read_source_table
from .features import add_rdkit_features
from .workflows import run_config, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Adapt original CSVs without changing them")
    prepare.add_argument("--optimem", required=True, type=Path)
    prepare.add_argument("--serum", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    run = commands.add_parser("run", help="Execute a JSON-configured modeling workflow")
    run.add_argument("config", type=Path)
    chem = commands.add_parser("chemistry", help="Add RDKit features using an explicit amine/SMILES mapping")
    chem.add_argument("--data", required=True, type=Path)
    chem.add_argument("--mapping", required=True, type=Path)
    chem.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        print(run_config(args.config))
    elif args.command == "prepare":
        if args.output.exists():
            parser.error("Output directory already exists; choose a new location")
        opt, serum = read_source_table(args.optimem, "optimem"), read_source_table(args.serum, "serum")
        args.output.mkdir(parents=True)
        opt.to_csv(args.output / "optimem.csv", index=False)
        serum.to_csv(args.output / "serum.csv", index=False)
        tasks = as_tasks(opt, serum)
        tasks.to_csv(args.output / "tasks.csv", index=False)
        write_json(args.output / "provenance.json", {"inputs": {
            "optimem": {"path": str(args.optimem.resolve()), "sha256": file_hash(args.optimem)},
            "serum": {"path": str(args.serum.resolve()), "sha256": file_hash(args.serum)}},
            "rows": {"optimem": len(opt), "serum": len(serum), "tasks": len(tasks)},
            "response_policy": "no clipping or imputation; in-vivo task uses natural log"})
        print(args.output)
    else:
        if args.output.exists():
            parser.error("Output already exists")
        result = add_rdkit_features(pd.read_csv(args.data), pd.read_csv(args.mapping))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
