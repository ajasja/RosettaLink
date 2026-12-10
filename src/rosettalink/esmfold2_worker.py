# @file esmfold2_worker.py
# @brief Folds the records of a fasta file with ESMFold2 and writes one
#        prediction and one confidence file per diffusion sample.
#
# Run by the ESMFold2 mover when its tag or the configuration file gives it a
# run_command, so esm need not be installed alongside PyRosetta. The mover
# invokes this file by absolute path and reads the files it leaves in the
# working directory.
#
# Chains of a record are separated by colons in the fasta and folded as one
# complex, one protein entry per chain.
#
# Writes prediction_<record>_<sample>.pdb (or .cif) and
# confidence_<record>_<sample>.json into the current directory.
#
# Hugging Face settings such as HF_HUB_CACHE and HF_HUB_OFFLINE are taken
# from the environment, which run_command can set.
#
#   python esmfold2_worker.py --fasta_file input.fasta --model biohub/ESMFold2-Fast

import argparse
import sys
from pathlib import Path

# Lets this file import rosettalink when it is run by path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rosettalink.esmfold2_runtime import load_model
from rosettalink.esmfold2_runtime import parse_fold_kwargs
from rosettalink.esmfold2_runtime import as_samples
from rosettalink.esmfold2_runtime import fold
from rosettalink.esmfold2_runtime import write_samples
from rosettalink.utils import parse_fasta_records


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fasta_file", required=True,
        help="Fasta file to fold. Chains of one record are separated by colons.")
    parser.add_argument(
        "--model", default="biohub/ESMFold2-Fast",
        help="Huggingface repo id or local directory holding the weights.")
    parser.add_argument(
        "--device", default="cuda",
        help="Device to fold on.")
    parser.add_argument("--num_loops", type=int, default=10)
    parser.add_argument("--num_sampling_steps", type=int, default=100)
    parser.add_argument("--num_diffusion_samples", type=int, default=1)
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed. Left unset, the esm default applies.")
    parser.add_argument(
        "--fold_kwargs", default="",
        help="NAME=VALUE,NAME=VALUE passed straight to the esm fold call, "
             "overriding the options above.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    records = parse_fasta_records(args.fasta_file)
    if not records:
        raise SystemExit(f"No records found in {args.fasta_file}")

    options = {
        "num_loops": args.num_loops,
        "num_sampling_steps": args.num_sampling_steps,
        "num_diffusion_samples": args.num_diffusion_samples,
    }
    if args.seed is not None:
        options["seed"] = args.seed
    if args.fold_kwargs:
        options.update(parse_fold_kwargs(args.fold_kwargs))

    log = sys.stdout.write
    model = load_model(args.model, args.device, log)

    for record_id, sequences in records:
        chains = [
            {"id": chr(ord("A") + index), "sequence": sequence}
            for index, sequence in enumerate(sequences)
        ]
        log(f"Folding {record_id} ({len(chains)} chain(s)) with {options}\n")
        samples = as_samples(fold(model, chains, options))
        write_samples(model, samples, record_id, log)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
