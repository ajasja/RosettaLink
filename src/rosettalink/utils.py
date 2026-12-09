import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

# pyrosetta is imported inside the functions that need it, so this module can
# be imported - and its configuration, pose-buffer, work_dir and fasta helpers
# tested - in an environment without PyRosetta.


def run_and_log(command, tracer_info, tracer_error):
    """Runs a command using os.system and also logs the command before running using print

    Logs and skips the command while the work_dir() block in progress is
    reusing finished output."""
    if reusing_finished_output:
        tracer_info << (
            f"{SENTINEL_NAME} is present in {os.getcwd()}, reusing that output "
            f"instead of running: {command} \n"
        ) and tracer_info.flush()
        return
    tracer_info << f"Running command: {command} \n" and tracer_info.flush()
    stat = os.system(command)
    wife = os.WIFEXITED(stat)
    exitCode = os.waitstatus_to_exitcode(stat)
    tracer_info << f"Command exited with status {stat} and WIFEXITED {wife}. Exit code: {exitCode} \n" and tracer_info.flush()
    if exitCode != 0:
        tracer_error << f" There was an error running the command. We consider it fatal to prevent any file loss. Check the logs and contact the developer. \n" and tracer_error.flush()
        dodatek = ""

        raise Exception(f" Command exited with exit code {exitCode}\n\n{dodatek}")

def setup_tracer(mover_name):
    from pyrosetta.rosetta.basic import Tracer, TracerPriority

    new_tracer_fatal = Tracer(mover_name, TracerPriority.t_fatal)
    new_tracer_error = Tracer(mover_name, TracerPriority.t_error)
    new_tracer_warning = Tracer(mover_name, TracerPriority.t_warning)
    new_tracer_info = Tracer(mover_name, TracerPriority.t_info)
    new_tracer_debug = Tracer(mover_name, TracerPriority.t_debug)
    new_tracer_trace = Tracer(mover_name, TracerPriority.t_trace)
    return new_tracer_fatal, new_tracer_error, new_tracer_warning, new_tracer_info, new_tracer_debug, new_tracer_trace


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Name of the configuration file looked for when no path is given.
CONFIG_FILENAME = "rosettalink.config.yaml"

# Contents of the loaded configuration file. One key per mover name, each
# holding that mover's settings:
#
#   RFdiffusion:
#     run_command: singularity run --nv /path/to/rfdiffusion.sif
#   ColabFold:
#     run_command: colabfold_batch
#
# Populated by load_configuration(), which rosettalink.init() calls. Mutated
# in place, so `from rosettalink.utils import configuration` stays valid.
configuration = {}


def config_search_paths(config=None):
    """Paths load_configuration() looks at, in order. With config given that
    is the only path; otherwise the current directory is tried before
    ~/.rosettalink/."""
    if config:
        return [Path(config)]
    return [
        Path.cwd() / CONFIG_FILENAME,
        Path.home() / ".rosettalink" / CONFIG_FILENAME,
    ]


def load_configuration(config=None):
    """Loads a configuration file into `configuration` and returns the path it
    came from together with every path looked at, so a caller reporting that
    none was found does not walk them a second time.

    Raises FileNotFoundError when config names a file that does not exist, so
    a mistyped path is reported rather than silently ignored."""
    import yaml

    paths = config_search_paths(config)
    for path in paths:
        if not path.is_file():
            continue
        with open(path) as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise RuntimeError(
                f"{path} must hold a mapping of mover name to settings, got {type(loaded).__name__}"
            )
        configuration.clear()
        configuration.update(loaded)
        return str(path), paths

    if config:
        raise FileNotFoundError(f"Configuration file not found: {config}")
    configuration.clear()
    return None, paths


def mover_configuration(mover_name):
    """Settings of one mover from the loaded configuration, as a dict. Empty
    when the file has no section for it."""
    section = configuration.get(mover_name)
    return section if isinstance(section, dict) else {}


def get_run_command(mover_name, run_command=""):
    """The command prefix that reaches the external program of mover_name.

    The value given on the tag wins; otherwise it comes from the run_command
    key of that mover's section in the configuration file. Raises naming both
    when neither is set."""
    if run_command:
        return run_command

    from_config = mover_configuration(mover_name).get("run_command", "")
    if from_config:
        return from_config

    searched = ", ".join(str(path) for path in config_search_paths())
    raise RuntimeError(
        f"No run_command for {mover_name}. Either set run_command on the tag:\n"
        f'    <{mover_name} name="..." run_command="..." />\n'
        f"or add a section to {CONFIG_FILENAME}:\n"
        f"    {mover_name}:\n"
        f"      run_command: ...\n"
        f"Configuration searched: {searched}"
    )


def parse_fasta_records(fasta_path, chain_separator=":"):
    """Reads a fasta into [(record_id, [sequence, ...]), ...]. One record is
    one model, and its sequence is split on chain_separator into chains, so
    "SEQA:SEQB" is a two chain complex.

    record_id is the first whitespace-delimited token of the header with
    anything outside letters, digits, dash and underscore replaced, and a
    suffix added if two records would otherwise share a name, so it is safe
    to use in a file name."""
    records = []
    used_ids = {}
    header = None
    chunks = []

    def flush():
        if header is None:
            return
        chains = [
            part for part in "".join(chunks).replace(" ", "").split(chain_separator) if part
        ]
        if not chains:
            return
        record_id = header
        if record_id in used_ids:
            used_ids[record_id] += 1
            record_id = f"{record_id}_{used_ids[record_id]}"
        else:
            used_ids[record_id] = 1
        records.append((record_id, chains))

    with open(fasta_path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                name = line[1:].split()[0] if line[1:].split() else f"seq_{len(records) + 1}"
                header = re.sub(r"[^A-Za-z0-9_-]", "_", name)
                chunks = []
            else:
                chunks.append(line)
    flush()

    if not records:
        raise RuntimeError(f"No sequences found in {fasta_path}")
    return records


def pose_chain_sequences(pose):
    """Sequences of the pose, one per chain, in pose order. Used to build the
    input of a structure predictor, so that a complex is folded as a complex
    rather than as one fused polypeptide."""
    return [chain.sequence() for chain in pose.split_by_chain()]


def carry_over(new_pose, input_pose, resnums=None):
    """Puts the reslabels and extra scores of input_pose onto new_pose.

    A pose read back from an external program carries neither, so a stage
    reads them off the pose it was handed. resnums gives, for each position of
    new_pose in order, the residue of input_pose it came from; without it the
    two are matched one to one. Call it before the mover sets its own scores,
    which otherwise lose to the ones carried over."""
    from pyrosetta.rosetta.core.pose import getPoseExtraFloatScores
    from pyrosetta.rosetta.core.pose import getPoseExtraStringScores
    from pyrosetta.rosetta.core.pose import setPoseExtraScore

    pdb_info_old = input_pose.pdb_info()
    pdb_info_new = new_pose.pdb_info()
    if pdb_info_old is not None and pdb_info_new is not None:
        if resnums is None:
            resnums = range(
                1, min(input_pose.total_residue(), new_pose.total_residue()) + 1
            )
        for position, resnum in enumerate(list(resnums)[: new_pose.total_residue()], 1):
            for reslabel in pdb_info_old.get_reslabels(resnum):
                pdb_info_new.add_reslabel(position, reslabel)

    for scores in (
        getPoseExtraFloatScores(input_pose),
        getPoseExtraStringScores(input_pose),
    ):
        for name, value in scores.items():
            setPoseExtraScore(new_pose, name, value)


def drain_additional_output(mover):
    """Collects every pose a one-to-many mover produced beyond the one
    already sitting in the pose apply() was given.

    Mover::get_additional_output() returns a single pose per call and None
    once there are none left, so it has to be called in a loop rather than
    wrapped in list(...)."""
    poses = []
    while True:
        extra_pose = mover.get_additional_output()
        if extra_pose is None:
            break
        poses.append(extra_pose)
    return poses


# Short names accepted by the atoms="..." attribute of an <RMSD> tag, mapped
# onto the core::scoring::rmsd_atoms enum values they stand for.
RMSD_ATOM_SETS = {
    "ca": "rmsd_protein_bb_ca",                          # alpha carbons only
    "bb": "rmsd_protein_bb_heavy",                       # N, CA, C
    "bb_o": "rmsd_protein_bb_heavy_including_O",         # N, CA, C, O
    "heavy": "rmsd_all_heavy",                           # backbone + sidechains, no hydrogens
    "all": "rmsd_all",                                   # every atom, hydrogens included
    "sc": "rmsd_sc",                                     # sidechains only
    "sc_heavy": "rmsd_sc_heavy",                         # sidechains only, no hydrogens
}


def resolve_rmsd_atoms(atoms):
    """Turns the atoms="..." value of an <RMSD> tag into an rmsd_atoms enum
    value for RMSDMetric::set_rmsd_type().

    Accepts the short names in RMSD_ATOM_SETS ("ca", "heavy", ...) or a
    core::scoring::rmsd_atoms name ("rmsd_protein_bb_ca", ...) directly. The
    chosen atom set governs the superposition as well as the measurement."""
    import pyrosetta

    rmsd_atoms = pyrosetta.rosetta.core.scoring.rmsd_atoms
    requested = atoms.strip()
    enum_name = RMSD_ATOM_SETS.get(requested.lower(), requested)
    if not hasattr(rmsd_atoms, enum_name):
        raise ValueError(
            f'Unknown atoms="{atoms}". Use one of {sorted(RMSD_ATOM_SETS)} '
            f"or a core::scoring::rmsd_atoms name."
        )
    return getattr(rmsd_atoms, enum_name)


def superimpose(moved, fixed):
    """Rotation and translation placing `moved` onto `fixed`, two equal length
    arrays of coordinates, as `moved @ rotation + translation`."""
    import numpy as np

    moved_centre = moved.mean(axis=0)
    fixed_centre = fixed.mean(axis=0)
    left, _, right = np.linalg.svd((moved - moved_centre).T @ (fixed - fixed_centre))
    handedness = np.sign(np.linalg.det(left @ right))
    rotation = left @ np.diag([1.0, 1.0, handedness]) @ right
    return rotation, fixed_centre - moved_centre @ rotation


def superimposed_rmsd(moved, fixed):
    """RMSD between two equal length arrays of coordinates, superimposed."""
    import numpy as np

    rotation, translation = superimpose(moved, fixed)
    return float(np.sqrt((((moved @ rotation + translation) - fixed) ** 2).sum(axis=1).mean()))


def match_chains(predicted, reference, kinds):
    """Pairs each chain of a prediction with a chain of the reference.

    `predicted` and `reference` hold one array of CA coordinates per chain,
    chain i of one being the chain of the same name in the other. Chain i of
    the prediction may pair with chain j of the reference only when
    `kinds[i] == kinds[j]` and the two have the same length.

    Each prediction chain that may pair with reference chain 0 is tried as an
    anchor: the prediction is superimposed on reference chain 0 through that
    chain alone, its chains are paired one to one with the reference chains
    so that the summed distance between their centres is least, and the
    pairing is scored by the CA RMSD of the whole complex superimposed.

    Returns the best scoring pairing as a list whose element i is the
    reference chain paired with prediction chain i. The chains as named win
    a tie within rounding, and are returned unchanged when they cannot pair
    as named."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    count = len(reference)
    identity = list(range(count))
    allowed = np.array([
        [kinds[i] == kinds[j] and len(predicted[i]) == len(reference[j]) for j in range(count)]
        for i in range(count)
    ])
    if len(predicted) != count or not allowed.diagonal().all():
        return identity

    whole_prediction = np.concatenate(predicted)
    predicted_centres = np.array([chain.mean(axis=0) for chain in predicted])
    reference_centres = np.array([chain.mean(axis=0) for chain in reference])

    def score(order):
        return superimposed_rmsd(whole_prediction, np.concatenate([reference[j] for j in order]))

    best, best_score = identity, score(identity)
    for anchor in np.flatnonzero(allowed[:, 0]):
        rotation, translation = superimpose(predicted[anchor], reference[0])
        centres = predicted_centres @ rotation + translation
        distances = np.linalg.norm(centres[:, None] - reference_centres[None], axis=2)
        _, order = linear_sum_assignment(np.where(allowed, distances, np.inf))
        order = order.tolist()
        order_score = score(order)
        if order_score < best_score and not np.isclose(order_score, best_score):
            best, best_score = order, order_score
    return best


# Directory a relative work_dir is kept under. rosetta_link_scripts sets it
# to the run's output directory; without it a relative work_dir lands in the
# directory the run started from.
output_root = None


def set_output_root(path):
    """Sets the directory relative work_dir attributes are kept under."""
    global output_root
    output_root = Path(path).absolute() if path else None


def resolve_work_dir(work_dir_):
    """Where a work_dir attribute ends up: as given when absolute, under
    output_root when one is set, and relative to the current directory
    otherwise."""
    if not work_dir_:
        return None
    path = Path(work_dir_)
    if path.is_absolute():
        return path
    if output_root is not None:
        return output_root / path
    return path.absolute()


# Written into a work_dir when its work_dir() block exits without raising.
# Delete it to make that stage run again.
SENTINEL_NAME = "rosettalink.finished.ok"

# Work dirs finished in this process. Their sentinels are not honoured.
finished_work_dirs = set()

# True while a work_dir() block is reusing the output already in its work dir.
reusing_finished_output = False


def is_reusing_finished_output():
    """Whether the work_dir() block in progress is reusing finished output."""
    return reusing_finished_output


def forget_finished_work_dirs():
    finished_work_dirs.clear()


@contextmanager
def work_dir(work_dir_=None, tracer_debug=None):
        """Directory the wrapped program runs in, entered with os.chdir.

        A work_dir is used as given; without one a temporary directory is used
        and removed on exit. Exiting a work_dir without raising writes
        SENTINEL_NAME into it. A work_dir carrying a SENTINEL_NAME from an
        earlier process is reused: run_and_log() skips its command."""
        global reusing_finished_output
        original_cwd = os.getcwd()
        work_dir_ = resolve_work_dir(work_dir_)
        temp_dir = None

        if work_dir_ is None:
            temp_dir = tempfile.TemporaryDirectory()
            run_dir = Path(temp_dir.name)
            if tracer_debug:
                tracer_debug << f"Using temporary directory: {run_dir} \n" and tracer_debug.flush()
        else:
            run_dir = Path(work_dir_)
            os.makedirs(run_dir, exist_ok=True)
            if tracer_debug:
                tracer_debug << f"Using working directory: {run_dir} \n" and tracer_debug.flush()

        reusing = (
            temp_dir is None
            and (run_dir / SENTINEL_NAME).is_file()
            and str(run_dir) not in finished_work_dirs
        )
        if reusing and tracer_debug:
            tracer_debug << (
                f"Found {SENTINEL_NAME} in {run_dir}, reusing the output of the "
                f"earlier run \n"
            ) and tracer_debug.flush()

        outer_reusing = reusing_finished_output
        reusing_finished_output = reusing
        os.chdir(run_dir)
        try:
            yield run_dir
        except BaseException:
            raise
        else:
            if temp_dir is None:
                (run_dir / SENTINEL_NAME).write_text("")
                finished_work_dirs.add(str(run_dir))
        finally:
            reusing_finished_output = outer_reusing
            os.chdir(original_cwd)
            try:
                if temp_dir:
                    temp_dir.cleanup()
                    if tracer_debug:
                        tracer_debug << f"Cleaned up temporary directory {run_dir} \n" and tracer_debug.flush()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Alignments
# --------------------------------------------------------------------------- #


def read_a3m(text):
    """Records of an a3m, as (query_sequence, [(header, sequence), ...]).

    Accepts a file opening with a ColabFold "#<lengths>\t<counts>" cardinality
    line and one starting at the query record. Sequences keep their lowercase
    insertion characters.
    """
    records = []
    header = None
    parts = []
    for line in text.splitlines():
        line = line.rstrip()
        if header is None and (not line.strip() or line.startswith("#")):
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(parts)))
            header = line
            parts = []
        elif header is not None:
            parts.append(line.strip())
    if header is not None:
        records.append((header, "".join(parts)))
    if not records:
        raise ValueError("no sequences found in alignment")
    return records[0][1], records[1:]


def without_insertions(sequence):
    """An a3m sequence with its lowercase insertion columns removed, which
    leaves one character per column of the query."""
    return "".join(character for character in sequence if not character.islower())


def build_partial_a3m(chain_sequences, chain_alignments, chain_covered):
    """An a3m for one complex, pairing each chain with the alignment covering
    it and gapping every residue the alignments do not cover.

    chain_sequences  one sequence per chain, in chain order
    chain_alignments one a3m text per chain, or None for a chain folded from
                     its sequence alone
    chain_covered    per chain, the positions within that chain the alignment
                     covers, 0 based and ascending; None means every position

    Raises ValueError when an alignment's query length does not match the
    number of positions it is said to cover, which otherwise silently shifts
    every hit against the sequence.
    """
    lengths = [len(sequence) for sequence in chain_sequences]
    total = sum(lengths)
    offsets = []
    running = 0
    for length in lengths:
        offsets.append(running)
        running += length

    lines = [
        "#" + ",".join(str(length) for length in lengths)
        + "\t" + ",".join("1" for _ in lengths),
        ">" + "\t".join(chain_letter(index) for index in range(len(chain_sequences))),
        "".join(chain_sequences),
    ]

    # Each chain on its own, gapped outside its span, which is what makes
    # colabfold treat the record as a complex rather than one long chain.
    for index, sequence in enumerate(chain_sequences):
        before = "-" * offsets[index]
        after = "-" * (total - offsets[index] - lengths[index])
        lines.append(">" + chain_letter(index))
        lines.append(before + sequence + after)

    for index, alignment in enumerate(chain_alignments):
        if not alignment:
            continue
        covered = chain_covered[index]
        if covered is None:
            covered = list(range(lengths[index]))
        query, hits = read_a3m(alignment)
        query = without_insertions(query)
        if len(query) != len(covered):
            raise ValueError(
                f"the alignment for chain {chain_letter(index)} has {len(query)} "
                f"query columns but covers {len(covered)} residues of that chain"
            )
        positions = [offsets[index] + position for position in covered]
        for header, hit in hits:
            hit = without_insertions(hit)
            row = ["-"] * total
            for column, position in enumerate(positions):
                if column < len(hit):
                    row[position] = hit[column]
            lines.append(header)
            lines.append("".join(row))

    return "\n".join(lines) + "\n"


def chain_letter(index):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return letters[index % len(letters)]


# ipSAE, the interface score of R. Dunbrack, biorxiv 2025.02.10.637595,
# following the reference implementation at github.com/DunbrackLab/IPSAE,
# which is under the MIT licence. These give its ipsae_d0res variant, the
# one that paper reports as ipSAE.
IPSAE_PAE_CUTOFF = 15.0


def pae_matrix(pae):
    """The predicted aligned error as a square residue by residue array of
    floats, with any leading length one axis dropped. Raises when the input
    is not such a matrix, e.g. a per residue vector."""
    import numpy as np

    matrix = np.squeeze(np.asarray(pae, dtype=float))
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Predicted aligned error is not a square residue by residue "
            f"matrix: shape {np.asarray(pae).shape}")
    return matrix


def _ipsae_d0(contacts):
    """The d0 of Yang and Skolnick for a count of contacting residues,
    floored at a count of 26 and at a value of 1.0."""
    import numpy as np

    count = np.maximum(26.0, np.asarray(contacts, dtype=float))
    return np.maximum(1.0, 1.24 * (count - 15.0) ** (1.0 / 3.0) - 1.8)


def ipsae_asym(pae, aligned, scored, pae_cutoff=IPSAE_PAE_CUTOFF):
    """ipSAE of the residues in scored measured from the residues in
    aligned, which differs from the same pair taken the other way round.

    pae is the predicted aligned error matrix in Angstrom, pae[i][j] the
    error at residue j when the structure is aligned on residue i. aligned
    and scored hold 0 based indices into it. Each aligned residue scores the
    residues of scored that are under pae_cutoff from it, normalised by how
    many those are; the value is the best any one aligned residue reaches,
    and 0.0 when no pair is under the cutoff."""
    import numpy as np

    matrix = pae_matrix(pae)
    rows = np.asarray(list(aligned), dtype=int)
    columns = np.asarray(list(scored), dtype=int)
    if rows.size == 0 or columns.size == 0:
        return 0.0

    block = matrix[np.ix_(rows, columns)]
    under_cutoff = block < pae_cutoff
    contacts = under_cutoff.sum(axis=1)

    scaled = 1.0 / (1.0 + (block / _ipsae_d0(contacts)[:, None]) ** 2.0)
    totals = np.where(under_cutoff, scaled, 0.0).sum(axis=1)
    per_residue = np.divide(totals, contacts,
                            out=np.zeros_like(totals), where=contacts > 0)
    return float(per_residue.max())


def ipsae(pae, group_a, group_b, pae_cutoff=IPSAE_PAE_CUTOFF):
    """The larger of the two directions of ipsae_asym, which is the value
    the reference implementation reports for a pair of chains."""
    return max(ipsae_asym(pae, group_a, group_b, pae_cutoff),
               ipsae_asym(pae, group_b, group_a, pae_cutoff))
