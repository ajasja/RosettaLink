# @file movers/ESMFold2.py
# @brief Rosetta mover to run ESMFold2 (structure prediction), as an
#        alternative to the ColabFold and Boltz2 movers.
#
# run_command is the whole command prefix that reaches the worker script
# esmfold2_worker.py, so esm need not be installed alongside PyRosetta:
#
#   run_command="/path/to/esm-env/bin/python"
#   run_command="conda run -n esm python"
#   run_command="singularity run --nv /path/to/esm.sif python"
#
# Set on the tag or in the ESMFold2 section of rosettalink.config.yaml. With
# neither, esm is imported in process instead, which needs esm 3.4.0 or newer
# (python 3.12 or newer) alongside PyRosetta. In process, weights are loaded
# once per process, keyed by model and device, and reused by every apply().
#
# model selects the weights: biohub/ESMFold2, biohub/ESMFold2-Fast (single
# sequence, faster), or a local directory.
#
# num_loops and num_sampling_steps trade accuracy against wall clock.
# num_diffusion_samples folds the same input more than once; every sample
# beyond the first is exposed through get_additional_output().
#
# Each chain of the pose is folded as its own protein entry (ids A, B, C...
# in pose order), so a complex is folded as a complex.
#
# Every pose the step before produced is folded as its own entry, all of them
# against one loaded model.
#
# fasta folds the records of a file instead of the pose sequence: one pose
# per record, with chains of a record separated by colons. Each pose carries
# its record id as the comment fasta_id, and since these structures have no
# correspondence to the input pose, reslabels and RMSD metrics are skipped.
#
# Each prediction is written into work_dir as prediction_<entry>_<sample>.pdb
# (or .cif) with confidence_<entry>_<sample>.json beside it, then read back
# into a pose.
#
# Confidence scores (plddt, ptm, iptm, pae, pde) are reported under their own
# names on whatever scale ESMFold2 produces, not rescaled to match AF2 or
# Boltz pLDDT.
#
# Nested <RMSD> tags compare the prediction against the pose the mover was
# handed, over residues carrying the given labels, superimposed first over
# those same residues. A label matching no residue is skipped with a warning
# rather than failing the run.
#
# atoms="ca" (the default) aligns and measures on alpha carbons only; "heavy"
# or "all" include sidechains. See resolve_rmsd_atoms in rosettalink.utils.

import json
import shlex
import time
from pathlib import Path

import pyrosetta
from pyrosetta.rosetta.core.pose import setPoseExtraScore

from rosettalink.decorators import register_mover
from rosettalink.esmfold2_runtime import PER_RESIDUE_QUANTITIES
from rosettalink.esmfold2_runtime import as_samples
from rosettalink.esmfold2_runtime import confidence_scores
from rosettalink.esmfold2_runtime import fold
from rosettalink.esmfold2_runtime import load_model
from rosettalink.esmfold2_runtime import parse_fold_kwargs
from rosettalink.esmfold2_runtime import per_residue_values
from rosettalink.esmfold2_runtime import write_samples
from rosettalink.movers import StructurePredictionMover
from rosettalink.utils import carry_over
from rosettalink.utils import mover_configuration
from rosettalink.utils import parse_fasta_records
from rosettalink.utils import resolve_rmsd_atoms
from rosettalink.utils import run_and_log
from rosettalink.utils import setup_tracer
from rosettalink.utils import work_dir

# Worker script, run by absolute path under the run_command interpreter.
WORKER_SCRIPT = Path(__file__).resolve().parent.parent / "esmfold2_worker.py"


class ESMFold2(StructurePredictionMover.StructurePredictionMover):
    clones_ = list()

    def __init__(
        self,
        model="biohub/ESMFold2",
        device="cuda",
        fasta="",
        num_loops="3",
        num_sampling_steps="50",
        num_diffusion_samples="1",
        seed=None,
        fold_kwargs=None,
        run_command="",
        prefix_name="ESMFold2_",
        replace_pose="1",
        work_dir=None,
    ):
        StructurePredictionMover.StructurePredictionMover.__init__(self)
        self.rmsd_metrics = []
        self.confidence_metrics = []
        self.ipsae_metrics = []

        self.model_ = model
        self.device_ = device
        self.fasta_ = fasta
        self.num_loops_ = num_loops
        self.num_sampling_steps_ = num_sampling_steps
        self.num_diffusion_samples_ = num_diffusion_samples
        self.seed_ = seed
        self.fold_kwargs_ = fold_kwargs
        self.run_command_ = run_command
        self.prefix_name_ = prefix_name
        self.replace_pose_ = replace_pose
        self.work_dir_ = work_dir
        # Populated by apply(): every sample beyond the first
        # (num_diffusion_samples > 1), exposed via the standard
        # Mover::get_additional_output() mechanism - same one-to-many pattern
        # as RFdiffusion/LigandMPNN/Boltz2.
        self.additional_poses_ = []

        self.tracer_fatal, self.tracer_error, self.tracer_warning, self.tracer_info, \
            self.tracer_debug, self.tracer_trace, *_ = setup_tracer("[ESMFold2]")

        self.tracer_info << (
            f"Initializing ESMFold2:\n"
            f"\tmodel: {self.model_}\n"
            f"\tdevice: {self.device_}\n"
            f"\tnum_loops: {self.num_loops_}\n"
            f"\tnum_sampling_steps: {self.num_sampling_steps_}\n"
            f"\tnum_diffusion_samples: {self.num_diffusion_samples_}\n"
            f"\tseed: {self.seed_}\n"
            f"\tfold_kwargs: {self.fold_kwargs_}\n"
            f"\trun_command: {self.run_command_}\n"
            f"\tprefix_name: {self.prefix_name_}\n"
            f"\treplace_pose: {self.replace_pose_}\n"
            f"\twork_dir: {self.work_dir_}\n"
        ) and self.tracer_info.flush()

    def clone(self):
        copy = ESMFold2()
        copy.model_ = self.model_
        copy.device_ = self.device_
        copy.fasta_ = self.fasta_
        copy.num_loops_ = self.num_loops_
        copy.num_sampling_steps_ = self.num_sampling_steps_
        copy.num_diffusion_samples_ = self.num_diffusion_samples_
        copy.seed_ = self.seed_
        copy.fold_kwargs_ = self.fold_kwargs_
        copy.run_command_ = self.run_command_
        copy.prefix_name_ = self.prefix_name_
        copy.replace_pose_ = self.replace_pose_
        copy.work_dir_ = self.work_dir_
        copy.rmsd_metrics = self.rmsd_metrics.copy()
        copy.confidence_metrics = self.confidence_metrics.copy()
        copy.ipsae_metrics = self.ipsae_metrics.copy()
        ESMFold2.clones_.append(copy)
        return copy

    def apply(self, pose):
        # Every pose the step before produced, or just the one passed in.
        # Taken first: pulling runs an intervening FOR_EACH_POSE.
        input_poses = self.take_input_poses(pose)

        # --- INPUT --- #
        # One protein entry per chain, in pose order, so a complex is folded
        # as a complex rather than as one fused chain. Chain ids are assigned
        # A, B, C... in that same order, which keeps the residue numbering of
        # the prediction aligned with the input pose.
        #
        # One entry per input pose, all folded against one loaded model. With
        # fasta set, the sequences come from the file instead.
        #
        # record_poses holds the pose each entry was folded from: the source
        # of the reslabels carried forward (the predicted structure carries
        # none) and the comparison pose for the RMSD block. A fasta record has
        # no input pose, so its entry is None.
        if self.fasta_:
            records = parse_fasta_records(self.fasta_)
            record_poses = [None] * len(records)
            self.tracer_info << (
                f"Folding {len(records)} record(s) from {self.fasta_}\n"
            ) and self.tracer_info.flush()
        else:
            records = [
                (None, [chain.sequence() for chain in input_pose.split_by_chain()])
                for input_pose in input_poses
            ]
            record_poses = list(input_poses)
            self.tracer_info << (
                f"Folding {len(records)} pose(s) against one loaded model\n"
            ) and self.tracer_info.flush()

        options = {
            "num_loops": int(self.num_loops_),
            "num_sampling_steps": int(self.num_sampling_steps_),
            "num_diffusion_samples": int(self.num_diffusion_samples_),
        }
        if self.seed_ not in (None, ""):
            options["seed"] = int(self.seed_)
        if self.fold_kwargs_:
            # fold_kwargs wins, so any further esm option can be reached
            # without a change to this mover.
            options.update(parse_fold_kwargs(self.fold_kwargs_))

        with work_dir(self.work_dir_, self.tracer_debug):
            # We are already in the work dir, so every prediction is written
            # beside the one before it under a relative name.
            #
            # One stem per record, naming both its prediction files and the
            # confidence file written beside each of them.
            stems = [
                record_id if record_id else str(index)
                for index, (record_id, _) in enumerate(records)
            ]

            # --- RUN ESMFOLD2 --- #
            command = self.resolve_run_command()
            if command:
                predictions = self._fold_in_subprocess(command, records, stems, options)
            else:
                predictions = self._fold_in_process(records, stems, options)

            # --- OUTPUT STRUCTURES --- #
            # Read back from disk, where both folding paths leave them.
            designed_poses = []
            for record_index, structure_file in predictions:
                sample = self._confidence_record(structure_file)
                arrays = {
                    quantity: per_residue_values(sample, quantity)
                    for quantity in PER_RESIDUE_QUANTITIES
                }
                designed_poses.append(
                    self._load_and_label_design(
                        structure_file,
                        confidence_scores(sample),
                        record_poses[record_index],
                        records[record_index][0],
                        arrays,
                    )
                )

            # Primary output: same convention as the other movers - the pose
            # the caller already holds a reference to gets the first result.
            pose.assign(designed_poses[0])

            # Every further result (more input poses or records, or
            # num_diffusion_samples > 1) is handed off through
            # Mover::get_additional_output(), the standard Rosetta one-to-many
            # mechanism, instead of being silently discarded.
            self.additional_poses_ = list(designed_poses[1:])

    def _log(self, message):
        """Writes one message to the mover's info tracer."""
        self.tracer_info << message and self.tracer_info.flush()

    def resolve_run_command(self):
        """The command prefix that reaches the worker script, from the tag or
        from the ESMFold2 section of the configuration file. Empty when
        neither sets one, which folds in process instead."""
        if self.run_command_:
            return self.run_command_
        return mover_configuration("ESMFold2").get("run_command", "")

    def _fold_in_process(self, records, stems, options):
        """Folds every record against one model loaded in this process.
        Returns (record index, structure file), in sample order."""
        model = load_model(self.model_, self.device_, self._log)
        predictions = []
        for index, ((record_id, sequences), stem) in enumerate(zip(records, stems)):
            chains = [
                {"id": chr(ord("A") + chain_index), "sequence": sequence}
                for chain_index, sequence in enumerate(sequences)
            ]
            self._log(f"Folding {stem} ({len(chains)} chain(s)) with {options}\n")
            samples = as_samples(fold(model, chains, options))
            for structure_file in write_samples(model, samples, stem, self._log):
                predictions.append((index, structure_file))
        return predictions

    def _fold_in_subprocess(self, command, records, stems, options):
        """Folds every record by running the worker script under command.
        Returns (record index, structure file), in sample order."""
        fasta_file = Path("input.fasta")
        fasta_file.write_text("".join(
            f">{stem}\n{':'.join(sequences)}\n"
            for stem, (_, sequences) in zip(stems, records)
        ))
        self._log(f"Wrote {len(records)} record(s) to {fasta_file}\n")

        arguments = [
            f"--fasta_file {shlex.quote(str(fasta_file))}",
            f"--model {shlex.quote(str(self.model_))}",
            f"--device {shlex.quote(str(self.device_))}",
            f"--num_loops {options['num_loops']}",
            f"--num_sampling_steps {options['num_sampling_steps']}",
            f"--num_diffusion_samples {options['num_diffusion_samples']}",
        ]
        if "seed" in options:
            arguments.append(f"--seed {options['seed']}")
        if self.fold_kwargs_:
            arguments.append(f"--fold_kwargs {shlex.quote(str(self.fold_kwargs_))}")
        run_and_log(
            f"{command} {shlex.quote(str(WORKER_SCRIPT))} {' '.join(arguments)}",
            self.tracer_info,
            self.tracer_error,
        )

        predictions = []
        for index, stem in enumerate(stems):
            structure_files = self._prediction_files(stem)
            if not structure_files:
                raise RuntimeError(
                    f"The ESMFold2 worker wrote no prediction for record {stem} in "
                    f"{Path.cwd()}. Expected prediction_{stem}_<sample>.pdb or .cif"
                )
            predictions.extend((index, path) for path in structure_files)
        return predictions

    @staticmethod
    def _prediction_files(stem):
        """Prediction files one record produced, in sample order."""
        prefix = f"prediction_{stem}_"
        numbered = [
            (int(path.stem[len(prefix):]), path)
            for path in Path(".").glob(f"{prefix}*")
            if path.stem[len(prefix):].isdigit()
            and path.suffix.lower() in (".pdb", ".cif", ".mmcif")
        ]
        return [path for _, path in sorted(numbered)]

    @staticmethod
    def _confidence_record(structure_file):
        """The confidence values written beside one prediction."""
        stem = structure_file.name[len("prediction_"):].rsplit(".", 1)[0]
        path = structure_file.parent / f"confidence_{stem}.json"
        return json.loads(path.read_text())

    @staticmethod
    def _pose_from_structure_file(structure_file):
        """Reads a predicted structure into a pose. pose_from_file defaults
        to the pdb reader, so mmcif is requested explicitly by extension."""
        pose = pyrosetta.Pose()
        if structure_file.suffix.lower() in (".cif", ".mmcif"):
            pyrosetta.rosetta.core.import_pose.pose_from_file(
                pose,
                str(structure_file),
                False,
                pyrosetta.rosetta.core.import_pose.FileType.CIF_file,
            )
        else:
            pyrosetta.rosetta.core.import_pose.pose_from_file(pose, str(structure_file))
        return pose

    def _load_and_label_design(self, structure_file, scores, input_pose, record_id=None, arrays=None):
        """Load one predicted structure, carry over reslabels from the input
        pose, attach its confidence scores, and compute any configured RMSD
        metrics. If replace_pose is false, the returned pose keeps the
        original coordinates instead of the predicted ones.

        record_id marks a structure folded from a fasta record rather than
        from the pose. Those have no correspondence to the input pose, so its
        labels are not carried over and no RMSD is computed; the id is
        recorded as the pose comment fasta_id."""
        if record_id is not None:
            pose = self._pose_from_structure_file(structure_file)
            pyrosetta.rosetta.core.pose.add_comment(pose, "fasta_id", record_id)
            for key, value in scores.items():
                score_name = f"{self.prefix_name_}{key}"
                setPoseExtraScore(pose, score_name, float(value))
                self.tracer_info << f"\t{record_id} {score_name}: {value}\n" and self.tracer_info.flush()
            self._attach_confidence_metrics(pose, arrays, record_id)
            if self.rmsd_metrics:
                self.tracer_warning << (
                    "Skipping RMSD metrics: structures folded from a fasta have no "
                    "correspondence to the input pose\n"
                ) and self.tracer_warning.flush()
            return pose

        if self.replace_pose_:
            pose = self._pose_from_structure_file(structure_file)
            carry_over(pose, input_pose)
        else:
            pose = input_pose.clone()

        # --- CONFIDENCE SCORES --- #
        if not scores:
            self.tracer_warning << (
                f"No confidence scores found on the ESMFold2 result for {structure_file.name}\n"
            ) and self.tracer_warning.flush()
        for key, value in scores.items():
            score_name = f"{self.prefix_name_}{key}"
            setPoseExtraScore(pose, score_name, float(value))
            self.tracer_info << f"\t{score_name}: {value}\n" and self.tracer_info.flush()

        # --- RMSD METRICS --- #
        self._attach_rmsd_metrics(pose, input_pose)

        # --- CONFIDENCE METRICS --- #
        self._attach_confidence_metrics(pose, arrays)

        return pose

    def _attach_rmsd_metrics(self, prediction, input_pose):
        """Computes every configured <RMSD> between the prediction and the
        pose it was folded from.

        calculation_selector picks the residues it is measured over and
        alignment_selector the residues the structures are superimposed on.
        The prediction keeps the numbering of the pose it was folded from, so
        one selector reads the same residues on both."""
        for rmsd in self.rmsd_metrics:
            measured = self.selected_positions(prediction, rmsd["calculation"])
            if not measured:
                self.tracer_warning << (
                    f"Skipping RMSD {rmsd['name']}: calculation_selector picks no "
                    f"residue of the prediction\n"
                ) and self.tracer_warning.flush()
                continue
            measured_selector = self.index_selector(measured)

            superimpose = None
            if rmsd["alignment"] is not None:
                aligned = self.selected_positions(prediction, rmsd["alignment"])
                if not aligned:
                    self.tracer_warning << (
                        f"Skipping RMSD {rmsd['name']}: alignment_selector picks no "
                        f"residue of the prediction\n"
                    ) and self.tracer_warning.flush()
                    continue
                superimpose = self.index_selector(aligned)

            rmsd_metric = pyrosetta.rosetta.core.simple_metrics.metrics.RMSDMetric()
            rmsd_metric.set_residue_selector(measured_selector)
            rmsd_metric.set_residue_selector_reference(measured_selector)
            rmsd_metric.set_comparison_pose(input_pose)
            if superimpose is not None:
                rmsd_metric.set_residue_selector_super(superimpose)
                rmsd_metric.set_residue_selector_super_reference(superimpose)
            # RMSDMetric does not align by default, which for a prediction in
            # its own reference frame measures the frame offset rather than
            # any structural difference.
            rmsd_metric.set_run_superimpose(True)
            # Governs the superposition as well as the measurement. Rosetta
            # defaults to all heavy atoms, i.e. sidechains included.
            rmsd_metric.set_rmsd_type(resolve_rmsd_atoms(rmsd["atoms"]))

            rmsd_value = rmsd_metric.calculate(prediction)
            rmsd_name = f"{self.prefix_name_}{rmsd['name']}"
            setPoseExtraScore(prediction, rmsd_name, rmsd_value)
            self.tracer_info << f"\t{rmsd_name}: {rmsd_value}\n" and self.tracer_info.flush()

    def _attach_confidence_metrics(self, prediction, arrays, record_id=None):
        """Computes every configured <metric>: one per residue confidence
        value of the sample, averaged over the residues the metric's selector
        picks."""
        label = f"{record_id} " if record_id else ""
        for metric in self.confidence_metrics:
            values = (arrays or {}).get(metric["quantity"])
            if values is None:
                self.tracer_warning << (
                    f"Skipping metric {metric['name']}: the sample carries no "
                    f"{metric['quantity']}\n"
                ) and self.tracer_warning.flush()
                continue

            value = self.averaged_over_selection(prediction, metric["selector"], values)
            if value is None:
                self.tracer_warning << (
                    f"Skipping metric {metric['name']}: its selector picks no residue\n"
                ) and self.tracer_warning.flush()
                continue

            score_name = f"{self.prefix_name_}{metric['name']}"
            setPoseExtraScore(prediction, score_name, value)
            self.tracer_info << f"\t{label}{score_name}: {value}\n" and self.tracer_info.flush()

        self.attach_ipsae_metrics(
            prediction, prediction, (arrays or {}).get("pae"), label)

    def get_additional_output(self):
        # Pull-one-at-a-time: pops and returns one additional sample per
        # call, None once exhausted.
        if not self.additional_poses_:
            return None
        return self.additional_poses_.pop(0)

    def get_name(self):
        return self.mover_name()

    def parse_my_tag(self, tag, data):
        self.tracer_debug << f"Parsing my tag @ ESMFold2...\n\tself: {self}\n\ttag: {tag}\n\tdata: {data}\n" and self.tracer_debug.flush()

        # optional attributes
        self.model_ = tag.get_option_string("model") if tag.hasOption("model") else "biohub/ESMFold2"
        self.device_ = tag.get_option_string("device") if tag.hasOption("device") else "cuda"
        self.fasta_ = tag.get_option_string("fasta") if tag.hasOption("fasta") else ""
        self.num_loops_ = tag.get_option_string("num_loops") if tag.hasOption("num_loops") else "3"
        self.num_sampling_steps_ = tag.get_option_string("num_sampling_steps") if tag.hasOption("num_sampling_steps") else "50"
        self.num_diffusion_samples_ = tag.get_option_string("num_diffusion_samples") if tag.hasOption("num_diffusion_samples") else "1"
        self.seed_ = tag.get_option_string("seed") if tag.hasOption("seed") else ""
        self.fold_kwargs_ = tag.get_option_string("fold_kwargs") if tag.hasOption("fold_kwargs") else ""
        self.run_command_ = tag.get_option_string("run_command") if tag.hasOption("run_command") else ""
        self.prefix_name_ = tag.get_option_string("prefix_name") if tag.hasOption("prefix_name") else "ESMFold2_"
        self.replace_pose_ = tag.get_option_bool("replace_pose") if tag.hasOption("replace_pose") else True
        self.work_dir_ = tag.get_option_string("work_dir") if tag.hasOption("work_dir") else ""

        # Reject an unparseable fold_kwargs here rather than after the model
        # has already been loaded.
        if self.fold_kwargs_:
            parse_fold_kwargs(self.fold_kwargs_)

        self.tracer_info << (
            f"Parsed options:\n"
            f"\tmodel: {self.model_}\n"
            f"\tdevice: {self.device_}\n"
            f"\tnum_loops: {self.num_loops_}\n"
            f"\tnum_sampling_steps: {self.num_sampling_steps_}\n"
            f"\tnum_diffusion_samples: {self.num_diffusion_samples_}\n"
            f"\tseed: {self.seed_}\n"
            f"\tfold_kwargs: {self.fold_kwargs_}\n"
            f"\trun_command: {self.run_command_}\n"
            f"\tprefix_name: {self.prefix_name_}\n"
            f"\treplace_pose: {self.replace_pose_}\n"
            f"\twork_dir: {self.work_dir_}\n"
        ) and self.tracer_info.flush()

        # RMSD metrics (same nested tag as ColabFold and Boltz2)
        for child in tag.getTags():
            if child.getName() == "RMSD":
                self.rmsd_metrics.append(self.parse_rmsd_tag(child, data))
            elif child.getName() == "ipSAE":
                self.ipsae_metrics.append(self.parse_ipsae_tag(child, data))
            elif child.getName() == "metric":
                self.confidence_metrics.append(
                    self.parse_metric_tag(child, data, PER_RESIDUE_QUANTITIES)
                )
        # Reject an unknown atoms= value here rather than after the
        # prediction has already run.
        for rmsd in self.rmsd_metrics:
            resolve_rmsd_atoms(rmsd["atoms"])
        rmsd_names = [f"{rmsd['name']} (atoms={rmsd['atoms']})" for rmsd in self.rmsd_metrics]
        self.tracer_info << f"RMSD metrics found: {rmsd_names}\n" and self.tracer_info.flush()
        metric_names = [
            f"{metric['name']} ({metric['quantity']})"
            for metric in self.confidence_metrics
        ]
        self.tracer_info << f"Confidence metrics found: {metric_names}\n" and self.tracer_info.flush()

    @staticmethod
    def mover_name():
        return "ESMFold2"

    @classmethod
    def provide_xml_schema(cls, xsd):
        from pyrosetta.rosetta.utility.tag import XMLSchemaAttribute, XMLSchemaType
        from pyrosetta.rosetta.utility.tag import xs_string, xs_boolean

        attrlist = pyrosetta.rosetta.std.list_utility_tag_XMLSchemaAttribute_t()

        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "model",
            XMLSchemaType(xs_string),
            "Weights to fold with: a huggingface repo id such as biohub/ESMFold2 or biohub/ESMFold2-Fast, or a local directory. Loaded once per process and reused, so folding many designs with one value costs one load",
            "biohub/ESMFold2"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "device",
            XMLSchemaType(xs_string),
            "Torch device the model is loaded onto. ESMFold2 expects a CUDA GPU; cpu is far slower",
            "cuda"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "fasta",
            XMLSchemaType(xs_string),
            "Path to a fasta to fold instead of the pose sequence. Each record becomes one pose, with chains of one record separated by colons. The first result enters the pose and the rest come back through get_additional_output(); reslabels and RMSD metrics are skipped, and each pose carries its record id as the comment fasta_id",
            ""))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "num_loops",
            XMLSchemaType(xs_string),
            "Number of trunk loops. More is more accurate and slower",
            "3"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "num_sampling_steps",
            XMLSchemaType(xs_string),
            "Number of diffusion sampling steps. More is more accurate and slower",
            "50"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "num_diffusion_samples",
            XMLSchemaType(xs_string),
            "Number of structures to sample for the same input. Every sample beyond the first is exposed via get_additional_output()",
            "1"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "seed",
            XMLSchemaType(xs_string),
            "Random seed for sampling. Left unset (the esm default applies) unless explicitly provided",
            ""))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "run_command",
            XMLSchemaType(xs_string),
            "Command prefix that reaches the worker script, e.g. the python of an environment carrying esm. Left unset, the ESMFold2 section of the configuration file is used, and failing that esm is imported in process",
            ""))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "fold_kwargs",
            XMLSchemaType(xs_string),
            "Further keyword arguments for the esm fold() call, as NAME=VALUE pairs separated by commas, e.g. noise_scale=1.0,step_scale=1.5. Values are read as json when they parse as json. These override the attributes above",
            ""))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "prefix_name",
            XMLSchemaType(xs_string),
            "Prefix to all metrics calculated by the mover",
            "ESMFold2_"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "replace_pose",
            XMLSchemaType(xs_boolean),
            "Whether the current pose is replaced with the predicted structure",
            "true"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "work_dir",
            XMLSchemaType(xs_string),
            "Parent directory under which each apply call gets its own fresh subdirectory holding the predicted structures and their confidence json (so this mover instance can safely be applied more than once, e.g. from a RosettaScripts MultiplePoseMover). If not provided, a new temporary directory is used per call instead. Warning: do not set the value of this attribute to empty string, as it will cause an error in pyrosetta.",
            ""))

        rmsd_attrlist = pyrosetta.rosetta.std.list_utility_tag_XMLSchemaAttribute_t()
        rmsd_attrlist.append(
            XMLSchemaAttribute.required_attribute(
                "name",
                XMLSchemaType(xs_string),
                "RMSD metric name"
            )
        )
        rmsd_attrlist.append(
            XMLSchemaAttribute.attribute_w_default(
                "calculation_selector",
                XMLSchemaType(xs_string),
                "Name of a residue selector naming the residues the RMSD is measured over, on both the prediction and the pose it was folded from. Every residue when not set",
                ""
            )
        )
        rmsd_attrlist.append(
            XMLSchemaAttribute.attribute_w_default(
                "alignment_selector",
                XMLSchemaType(xs_string),
                "Name of a residue selector naming the residues the structures are superimposed on, when that should differ from the residues the RMSD is measured over. For example superimpose on a fixed target chain and measure a designed binder, which reports how well the binder is placed and not only how well it folds. Defaults to the measured residues",
                ""
            )
        )
        rmsd_attrlist.append(
            XMLSchemaAttribute.attribute_w_default(
                "atoms",
                XMLSchemaType(xs_string),
                "Atoms used for both the superposition and the RMSD: ca (alpha carbons only), bb (N, CA, C), bb_o (N, CA, C, O), heavy (backbone and sidechains, no hydrogens), all (every atom), sc or sc_heavy (sidechains only). A core::scoring::rmsd_atoms name is also accepted.",
                "ca"
            )
        )

        description = "Runs ESMFold2 to predict protein structures, as an alternative to ColabFold and Boltz2. Requires esm installed alongside PyRosetta."

        metric_attrlist = pyrosetta.rosetta.std.list_utility_tag_XMLSchemaAttribute_t()
        metric_attrlist.append(
            XMLSchemaAttribute.required_attribute(
                "name",
                XMLSchemaType(xs_string),
                "Score key this metric is reported under, after prefix_name"
            )
        )
        metric_attrlist.append(
            XMLSchemaAttribute.required_attribute(
                "base_metric",
                XMLSchemaType(xs_string),
                "Which per residue confidence value is averaged: plddt, pae or pde. pae and pde are residue by residue matrices, so a selection averages the block where both residues are selected"
            )
        )
        metric_attrlist.append(
            XMLSchemaAttribute.attribute_w_default(
                "selector",
                XMLSchemaType(xs_string),
                "Name of a residue selector naming the residues the confidence value is averaged over. Every residue when not set",
                ""
            )
        )

        subelements = pyrosetta.rosetta.utility.tag.XMLSchemaSimpleSubelementList()
        subelements.add_simple_subelement("RMSD", rmsd_attrlist, "Self consistency RMSD between the prediction and the pose it was folded from")
        subelements.add_simple_subelement("metric", metric_attrlist, "Confidence value averaged over the residues a selector picks")
        subelements.add_simple_subelement("ipSAE", cls.ipsae_attributes(), "ipSAE between two residue selections, computed from the predicted aligned error")
        pyrosetta.rosetta.protocols.moves.xsd_type_definition_w_attributes_and_repeatable_subelements(
            xsd, cls.mover_name(), description, attrlist, subelements)


@register_mover
class ESMFold2Creator(pyrosetta.rosetta.protocols.moves.MoverCreator):
    instances_ = list()

    def __init__(self):
        pyrosetta.rosetta.protocols.moves.MoverCreator.__init__(self)

    def create_mover(self):
        mover = ESMFold2()
        self.instances_.append(mover)
        return mover

    def keyname(self):
        return ESMFold2.mover_name()

    def provide_xml_schema(self, xsd):
        ESMFold2.provide_xml_schema(xsd)
