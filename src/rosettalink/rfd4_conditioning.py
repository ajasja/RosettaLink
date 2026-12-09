# @file rfd4_conditioning.py
# @brief Reslabels from the conditioning RFD4-Proteina records in an mmCIF.
#
# rfd4 writes its conditioning as extra _atom_site columns named
# <prefix>_<name>_<n_body>_<level>, so the suffix says whether a column holds
# one value per residue or one per atom. Imports no pyrosetta: the labels are
# derived from text and handed to the mover as residue numbers.

import re
from pathlib import Path

# Suffixes the column name ends in, by the level the condition is declared at.
ATOM_LEVEL = "_1_atom"
RESIDUE_LEVEL = "_1_residue"
TOKEN_LEVEL = "_1_token"

BACKBONE_ATOMS = ("N", "CA", "C", "O")

# Values meaning nothing was conditioned. Each rfd4 condition declares its own
# through mask_from_annotation(); these are the values those tests use.
UNSET_VALUES = frozenset({"", ".", "?", "-1", "<M>", "False", "false",
                          "nan", "NaN", "NONE"})

# Conditions whose unset value is 0 rather than one of the above. Every rfd4
# enum counts 0 as unspecified, while CoordinateGroup counts 0 as group zero
# and -1 as free, so this cannot be read off the value alone.
UNSET_BY_NAME = {
    "secondary-structure": ("0",),
    "rasa-binned": ("0",),
    "hbond": ("0",),
    "pication": ("0",),
    "saltbridge": ("0",),
    "metal-coord": ("0",),
    "basepair": ("0",),
    "na-ss-state": ("0",),
}

# Columns carrying coordinate conditioning, whichever the run used.
COORDINATE_NAMES = ("coordinate", "CoordinateGroup",
                    "src-coordinate-conditioned-region")

# Label stamped for each condition, without prefix_name. A name absent here
# is labelled under its own name with punctuation turned into underscores.
LABEL_NAMES = {
    "sequence": "sequence_held",
    "index": "index_held",
    "n-terminus": "n_terminus",
    "c-terminus": "c_terminus",
    "secondary-structure": "secondary_structure",
    "cath-label": "cath_label",
    "na-ss-state": "na_ss_state",
    "rasa-binned": "rasa",
    "metal-coord": "metal_coord",
    "InternalCoordinate": "internal_coordinate",
    "ChainCentroid": "chain_centroid",
    "index-group": "index_group",
    "src-component": "carried_over",
    "src-index-group": "index_group_source",
    "is-unindexed-insertion": "unindexed_insertion",
    "coords-with-insertion": "coords_with_insertion",
}

# Conditions whose value is stamped as a second label, <label>_<value>. Add a
# name here to label its values as well as its presence.
VALUE_LABELS = {
    "secondary-structure": {"1": "H", "2": "E", "3": "L"},
}

# Columns that are not conditioning.
STRUCTURE_COLUMNS = ("label_asym_id", "label_seq_id", "label_atom_id",
                     "label_comp_id", "type_symbol")


def condition_name(column):
    """The condition name and level suffix inside a generated column name, or
    (None, None) for a column that is not conditioning."""
    for prefix in ("condition_", "annotation_"):
        if not column.startswith(prefix):
            continue
        rest = column[len(prefix):]
        for suffix in (ATOM_LEVEL, RESIDUE_LEVEL, TOKEN_LEVEL):
            if rest.endswith(suffix):
                return rest[: -len(suffix)], suffix
    return None, None


def is_held(name, value):
    """Whether one recorded value means the named condition applies here."""
    return value not in UNSET_VALUES and value not in UNSET_BY_NAME.get(name, ())


def label_for(name):
    """The reslabel a condition is stamped under.

    Every unified sequence token has a probability condition of its own; they
    share one label rather than stamping twenty-five."""
    if name.startswith("sequence-probability-"):
        return "sequence_probability"
    return LABEL_NAMES.get(name, re.sub(r"[^0-9A-Za-z]+", "_", name))


def read_residues(path):
    """Every residue of one mmCIF in file order, each carrying its atoms.

    Residues are numbered from 1 in that order, which is the order
    pose_from_file reads them in."""
    lines = Path(path).read_text().splitlines()
    columns = [line.split(".", 1)[1].strip()
               for line in lines if line.startswith("_atom_site.")]
    index = {column: position for position, column in enumerate(columns)}

    missing = [column for column in STRUCTURE_COLUMNS if column not in index]
    if missing:
        raise Exception(
            f"{path} has no {', '.join(missing)} column(s), so its residues "
            f"cannot be read")

    residues, current = [], None
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        fields = line.split()
        if len(fields) < len(columns):
            continue
        key = (fields[index["label_asym_id"]], fields[index["label_seq_id"]])
        if current is None or current["key"] != key:
            current = {"key": key, "chain": key[0], "atoms": []}
            residues.append(current)
        current["atoms"].append(fields)
    return columns, index, residues


def _group(residue, index, names, warnings):
    """Whether every atom of a named group carries held coordinates.

    Coordinates are held atom by atom, so a kept backbone shows as all four of
    its atoms held; a residue holding only some of them is held neither way
    and is reported."""
    backbone, sidechain = [], []
    for fields in residue["atoms"]:
        if fields[index["type_symbol"]] == "H":
            continue
        held = any(is_held(condition_name(column)[0], fields[index[column]])
                   for column in names if column in index)
        if fields[index["label_atom_id"]] in BACKBONE_ATOMS:
            backbone.append(held)
        else:
            sidechain.append(held)

    whole_backbone = len(backbone) == len(BACKBONE_ATOMS) and all(backbone)
    if any(backbone) and not whole_backbone:
        warnings.append(
            f"{residue['chain']}{residue['key'][1]} holds "
            f"{sum(backbone)} of {len(backbone)} backbone atom(s)")

    # A residue with no sidechain atoms, glycine among them, carries no
    # sidechain label.
    whole_sidechain = bool(sidechain) and all(sidechain)
    return whole_backbone, whole_sidechain


def labels(path):
    """Every reslabel one rfd4 structure earns, as residue numbers from 1.

    Returns the labels and the residues that could not be read cleanly."""
    columns, index, residues = read_residues(path)
    warnings = []

    coordinate_columns = [column for column in columns
                          if condition_name(column)[0] in COORDINATE_NAMES]
    atomized = index.get("atomize")

    found = {}

    def add(label, resnum):
        found.setdefault(label, set()).add(resnum)

    backbone_held, chains = {}, {}
    for resnum, residue in enumerate(residues, 1):
        add("all", resnum)
        chains.setdefault(residue["chain"], []).append(resnum)

        first = residue["atoms"][0]
        if atomized is not None and first[atomized] in ("True", "true"):
            # An atomized residue is tokenized atom by atom and has no
            # backbone to group.
            backbone_held[resnum] = False
            continue

        whole_backbone, whole_sidechain = _group(
            residue, index, coordinate_columns, warnings)
        backbone_held[resnum] = whole_backbone
        if whole_backbone:
            add("backbone_coordinates_held", resnum)
        if whole_sidechain:
            add("sidechain_coordinates_held", resnum)

        for column in columns:
            name, level = condition_name(column)
            if name is None or name in COORDINATE_NAMES:
                continue
            label = label_for(name)
            if level == RESIDUE_LEVEL:
                value = first[index[column]]
                held = is_held(name, value)
            else:
                # Every other atom level condition is declared on particular
                # atoms, a hotspot or one donor of a hydrogen bond, so the
                # residue carries it when any of its atoms does.
                values = [fields[index[column]] for fields in residue["atoms"]
                          if is_held(name, fields[index[column]])]
                held, value = bool(values), values[0] if values else None
            if not held:
                continue
            add(label, resnum)
            if name in VALUE_LABELS and value in VALUE_LABELS[name]:
                add(f"{label}_{VALUE_LABELS[name][value]}", resnum)

    sequence_held = found.get("sequence_held", set())
    for resnum, residue in enumerate(residues, 1):
        if not backbone_held[resnum]:
            add("new_backbone", resnum)
            continue
        if resnum not in sequence_held:
            add("hidden_sidechains", resnum)
        if all(backbone_held[other] for other in chains[residue["chain"]]):
            add("fixed", resnum)
        else:
            add("motif", resnum)

    return {label: sorted(resnums) for label, resnums in found.items()}, warnings
