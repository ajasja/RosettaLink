"""Reslabels derived from rfd4's conditioning columns.

Runs without PyRosetta: the deriver reads mmCIF text and returns residue
numbers.
"""

from rosettalink import rfd4_conditioning

BACKBONE = ("N", "CA", "C", "O")
SIDECHAIN = ("CB", "CG")


def write_cif(path, residues, extra_columns=()):
	"""One mmCIF holding the given residues.

	Each residue is (chain, seq_id, comp_id, backbone_held, sidechain_held,
	sequence, extra) where extra gives a value per column of extra_columns,
	either one value for the residue or a dict keyed by atom name.
	"""
	columns = ["group_PDB", "type_symbol", "label_atom_id", "label_comp_id",
	           "label_asym_id", "label_seq_id", "atomize",
	           "condition_sequence_1_residue",
	           "condition_CoordinateGroup_1_atom"]
	columns.extend(extra_columns)

	lines = ["data_test", "loop_"]
	lines += [f"_atom_site.{column}" for column in columns]
	for chain, seq_id, comp, backbone, sidechain, sequence, extra in residues:
		atoms = list(BACKBONE) + ([] if comp == "GLY" else list(SIDECHAIN))
		for atom in atoms:
			held = backbone if atom in BACKBONE else sidechain
			row = ["ATOM", atom[0], atom, comp, chain, str(seq_id), "False",
			       sequence, "0" if held else "-1"]
			for column in extra_columns:
				value = extra.get(column, ".")
				row.append(value.get(atom, ".") if isinstance(value, dict) else value)
			lines.append(" ".join(row))
	lines.append("#")
	path.write_text("\n".join(lines) + "\n")
	return path


def residue(chain, seq_id, comp="ALA", backbone=False, sidechain=False,
            sequence="<M>", **extra):
	return (chain, seq_id, comp, backbone, sidechain, sequence, extra)


def test_a_wholly_kept_chain_is_fixed(tmp_path):
	"""A binder run: the target chain is kept whole, the binder is new."""
	cif = write_cif(tmp_path / "binder.cif", [
		residue("B", 1, backbone=True, sidechain=True, sequence="ALA"),
		residue("B", 2, backbone=True, sidechain=True, sequence="ALA"),
		residue("A", 1),
		residue("A", 2),
	])
	found, warnings = rfd4_conditioning.labels(cif)

	assert found["all"] == [1, 2, 3, 4]
	assert found["fixed"] == [1, 2]
	assert "motif" not in found
	assert found["new_backbone"] == [3, 4]
	assert found["backbone_coordinates_held"] == [1, 2]
	assert found["sidechain_coordinates_held"] == [1, 2]
	assert found["sequence_held"] == [1, 2]
	assert "hidden_sidechains" not in found
	assert not warnings


def test_a_chain_holding_part_of_itself_is_a_motif(tmp_path):
	"""A motif scaffold: kept residues sit in a chain that also has new ones."""
	cif = write_cif(tmp_path / "motif.cif", [
		residue("B", 1),
		residue("B", 2, backbone=True, sidechain=True, sequence="ALA"),
		residue("B", 3),
	])
	found, _ = rfd4_conditioning.labels(cif)

	assert found["motif"] == [2]
	assert "fixed" not in found
	assert found["new_backbone"] == [1, 3]


def test_a_held_backbone_with_a_free_sequence_hides_its_sidechain(tmp_path):
	"""Inverse folding: coordinates held, identity resampled."""
	cif = write_cif(tmp_path / "inverse.cif", [
		residue("B", 1, backbone=True, sidechain=True),
		residue("B", 2, backbone=True, sidechain=True),
	])
	found, _ = rfd4_conditioning.labels(cif)

	assert found["hidden_sidechains"] == [1, 2]
	assert "sequence_held" not in found
	assert found["fixed"] == [1, 2]


def test_glycine_carries_no_sidechain_label(tmp_path):
	"""Glycine has no sidechain atoms to hold, so the label stays off it."""
	cif = write_cif(tmp_path / "gly.cif", [
		residue("A", 1, comp="GLY", backbone=True),
		residue("A", 2, comp="GLY"),
	])
	found, _ = rfd4_conditioning.labels(cif)

	assert "sidechain_coordinates_held" not in found
	assert found["backbone_coordinates_held"] == [1]


def test_a_partly_held_backbone_is_not_held_and_is_reported(tmp_path):
	"""Holding some backbone atoms is neither kept nor built."""
	cif = tmp_path / "partial.cif"
	write_cif(cif, [residue("A", 1, backbone=True)])
	text = cif.read_text().replace(
		"ATOM O O ALA A 1 False <M> 0", "ATOM O O ALA A 1 False <M> -1")
	cif.write_text(text)

	found, warnings = rfd4_conditioning.labels(cif)

	assert "backbone_coordinates_held" not in found
	assert found["new_backbone"] == [1]
	assert len(warnings) == 1 and "A1" in warnings[0]


def test_an_atom_level_condition_needs_only_one_atom(tmp_path):
	"""A hotspot is declared on particular atoms, so any atom carries it."""
	column = "condition_hotspot_1_atom"
	cif = write_cif(tmp_path / "hotspot.cif", [
		residue("A", 1, **{column: {"CG": "True"}}),
		residue("A", 2),
	], extra_columns=(column,))
	found, _ = rfd4_conditioning.labels(cif)

	assert found["hotspot"] == [1]


def test_secondary_structure_is_labelled_by_value_as_well(tmp_path):
	"""Helix and sheet get their own labels beside the plain one."""
	column = "condition_secondary-structure_1_residue"
	cif = write_cif(tmp_path / "ss.cif", [
		residue("A", 1, **{column: "1"}),
		residue("A", 2, **{column: "2"}),
		residue("A", 3, **{column: "0"}),
	], extra_columns=(column,))
	found, _ = rfd4_conditioning.labels(cif)

	assert found["secondary_structure"] == [1, 2]
	assert found["secondary_structure_H"] == [1]
	assert found["secondary_structure_E"] == [2]


def test_fixed_motif_and_new_backbone_partition_every_residue(tmp_path):
	"""The three never overlap and never leave a residue out."""
	cif = write_cif(tmp_path / "partition.cif", [
		residue("B", 1, backbone=True, sidechain=True, sequence="ALA"),
		residue("B", 2, backbone=True, sidechain=True, sequence="ALA"),
		residue("C", 1, backbone=True, sidechain=True, sequence="ALA"),
		residue("C", 2),
		residue("A", 1),
	])
	found, _ = rfd4_conditioning.labels(cif)

	partition = (set(found.get("fixed", ())) | set(found.get("motif", ()))
	             | set(found.get("new_backbone", ())))
	assert partition == set(found["all"])
	assert len(found.get("fixed", ())) + len(found.get("motif", ())) \
	       + len(found.get("new_backbone", ())) == len(found["all"])
	assert found["fixed"] == [1, 2]
	assert found["motif"] == [3]
	assert found["new_backbone"] == [4, 5]


if __name__ == "__main__":
	import sys
	import pytest
	sys.exit(pytest.main([__file__, "-v"]))
