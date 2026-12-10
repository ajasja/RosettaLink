"""Boltz2 and ESMFold2 fold every pose of the step before them.

Both take the poses the previous step produced, fold each as its own entry in
one invocation, and label every prediction against the pose it was folded
from. Pairing a prediction with the wrong input pose carries the wrong
reslabels forward and measures every RMSD against the wrong structure, which
is what these tests catch.

Needs PyRosetta, but neither boltz nor esm: the boltz CLI is replaced by
stubs/boltz.py and ESMFold2's in-process calls are monkeypatched.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("pyrosetta", reason="the integration tests need PyRosetta")

STUBS = Path(__file__).absolute().parent / "stubs"

SEQUENCE = "AAAAAAAAAA"


@pytest.fixture(scope="module")
def rosetta():
	import rosettalink

	rosettalink.init("-mute all")


@pytest.fixture
def labelled_poses(rosetta):
	"""Two poses of equal length, each carrying a reslabel of its own."""
	import pyrosetta

	poses = []
	for label in ("first", "second"):
		pose = pyrosetta.pose_from_sequence(SEQUENCE)
		info = pose.pdb_info()
		for resnum in range(1, pose.total_residue() + 1):
			info.add_reslabel(resnum, label)
		poses.append(pose)
	return poses


@pytest.fixture
def prediction_pdb(rosetta, tmp_path):
	"""The structure every stubbed prediction returns, the same length as the
	input poses so the reslabels carry over onto it."""
	import pyrosetta

	path = tmp_path / "prediction.pdb"
	pyrosetta.pose_from_sequence(SEQUENCE).dump_pdb(str(path))
	return path


def drain(mover, pose):
	"""The primary pose followed by every additional output, in order."""
	poses = [pose]
	while True:
		extra = mover.get_additional_output()
		if extra is None:
			return poses
		poses.append(extra)


def labels_of(pose):
	info = pose.pdb_info()
	return {
		label
		for resnum in range(1, pose.total_residue() + 1)
		for label in info.get_reslabels(resnum)
	}


def test_boltz2_folds_every_input_pose(
	rosetta, labelled_poses, prediction_pdb, previous_step, tmp_path
):
	from rosettalink.movers.Boltz2 import Boltz2

	mover = Boltz2(
		cmd_header=f"{sys.executable} {STUBS / 'boltz.py'} {prediction_pdb}",
		work_dir=str(tmp_path / "boltz"),
	)
	first, second = labelled_poses
	previous = previous_step(mover, second)
	assert previous is not None

	mover.apply(first)

	results = drain(mover, first)
	assert len(results) == 2
	assert [labels_of(result) for result in results] == [{"first"}, {"second"}]


def test_esmfold2_folds_every_input_pose(
	rosetta, labelled_poses, prediction_pdb, previous_step, monkeypatch, tmp_path
):
	from rosettalink import esmfold2_runtime as runtime
	from rosettalink.movers import ESMFold2 as module

	text = prediction_pdb.read_text()
	monkeypatch.setattr(module, "load_model", lambda *args, **kwargs: object())
	monkeypatch.setattr(module, "fold", lambda model, chains, options: chains)
	monkeypatch.setattr(module, "as_samples", lambda result: [result])
	monkeypatch.setattr(runtime, "structure_text", lambda model, sample: (text, ".pdb"))
	monkeypatch.setattr(runtime, "confidence_scores", lambda sample: {"plddt": 0.9})

	mover = module.ESMFold2(work_dir=str(tmp_path / "esm"))
	first, second = labelled_poses
	previous = previous_step(mover, second)
	assert previous is not None

	mover.apply(first)

	results = drain(mover, first)
	assert len(results) == 2
	assert [labels_of(result) for result in results] == [{"first"}, {"second"}]


def ipsae_spec(name):
	"""An ipSAE subtag between the two halves of a ten residue pose."""
	from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector

	return {
		"name": name,
		"first": ResidueIndexSelector("1-5"),
		"second": ResidueIndexSelector("6-10"),
		"pae_cutoff": 15.0,
	}


def reported_ipsae(mover, pose, name):
	from pyrosetta.rosetta.core.pose import getPoseExtraFloatScores

	scores = dict(getPoseExtraFloatScores(pose))
	key = mover.prefix_name_ + name
	assert key in scores, f"{key} missing, the pose carries {sorted(scores)}"
	return scores[key]


def test_boltz2_reports_ipsae(rosetta, labelled_poses, prediction_pdb, tmp_path):
	import numpy as np

	from rosettalink.movers.Boltz2 import Boltz2
	from rosettalink.utils import ipsae

	work = tmp_path / "boltz"
	mover = Boltz2(
		cmd_header=f"{sys.executable} {STUBS / 'boltz.py'} {prediction_pdb}",
		work_dir=str(work),
	)
	mover.ipsae_metrics = [ipsae_spec("ipsae_halves")]

	pose = labelled_poses[0]
	mover.apply(pose)

	written = sorted(work.rglob("pae_*.npz"))
	assert written, "the stub wrote no predicted aligned error"
	with np.load(written[0]) as data:
		matrix = data["pae"]

	expected = ipsae(matrix, range(0, 5), range(5, 10), 15.0)
	assert expected > 0.0
	assert reported_ipsae(mover, pose, "ipsae_halves") == pytest.approx(
		expected, rel=1e-6
	)


def test_esmfold2_reports_ipsae(
	rosetta, labelled_poses, prediction_pdb, monkeypatch, tmp_path
):
	import numpy as np

	from rosettalink import esmfold2_runtime as runtime
	from rosettalink.movers import ESMFold2 as module
	from rosettalink.utils import ipsae

	text = prediction_pdb.read_text()
	positions = np.arange(len(SEQUENCE))
	matrix = 2.0 * np.abs(np.subtract.outer(positions, positions))

	monkeypatch.setattr(module, "load_model", lambda *args, **kwargs: object())
	monkeypatch.setattr(module, "fold", lambda model, chains, options: chains)
	monkeypatch.setattr(module, "as_samples", lambda result: [result])
	monkeypatch.setattr(runtime, "structure_text", lambda model, sample: (text, ".pdb"))
	monkeypatch.setattr(runtime, "confidence_scores", lambda sample: {"plddt": 0.9})
	# Wrapped in a length one axis, which pae_matrix drops.
	monkeypatch.setattr(
		runtime,
		"per_residue_values",
		lambda sample, quantity: [matrix.tolist()] if quantity == "pae" else None,
	)

	mover = module.ESMFold2(work_dir=str(tmp_path / "esm"))
	mover.ipsae_metrics = [ipsae_spec("ipsae_halves")]

	pose = labelled_poses[0]
	mover.apply(pose)

	expected = ipsae(matrix, range(0, 5), range(5, 10), 15.0)
	assert expected > 0.0
	assert reported_ipsae(mover, pose, "ipsae_halves") == pytest.approx(
		expected, rel=1e-6
	)


def test_esmfold2_folds_through_the_worker(
	rosetta, labelled_poses, prediction_pdb, previous_step, monkeypatch, tmp_path
):
	"""With run_command set, every input pose is folded by the worker script
	rather than in process, and the poses still carry their own reslabels."""
	import sys
	from pathlib import Path

	from rosettalink.movers import ESMFold2 as module

	stub = Path(__file__).parent / "stubs" / "esmfold2_worker.py"
	monkeypatch.setattr(module, "WORKER_SCRIPT", stub)
	monkeypatch.setenv("STUB_STRUCTURE", str(prediction_pdb))

	mover = module.ESMFold2(
		run_command=sys.executable, work_dir=str(tmp_path / "esm")
	)
	first, second = labelled_poses
	previous = previous_step(mover, second)
	assert previous is not None

	mover.apply(first)

	results = drain(mover, first)
	assert len(results) == 2
	assert [labels_of(result) for result in results] == [{"first"}, {"second"}]
	assert (tmp_path / "esm" / "input.fasta").is_file()
