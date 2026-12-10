"""Stands in for esmfold2_worker.py. Writes one prediction and one confidence
file per fasta record per sample, copying the structure named by the
STUB_STRUCTURE environment variable."""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--fasta_file", required=True)
parser.add_argument("--num_diffusion_samples", type=int, default=1)
args, _ = parser.parse_known_args()

structure = Path(os.environ["STUB_STRUCTURE"]).read_text()
stems = [
    line[1:].strip()
    for line in Path(args.fasta_file).read_text().splitlines()
    if line.startswith(">")
]

for stem in stems:
    for sample in range(args.num_diffusion_samples):
        Path(f"prediction_{stem}_{sample}.pdb").write_text(structure)
        Path(f"confidence_{stem}_{sample}.json").write_text(
            json.dumps({"plddt": 0.9, "ptm": 0.8})
        )
