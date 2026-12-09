# @file movers/StructurePredictionMover.py
# @brief Base class of the movers that fold a pose and score the prediction.

import numpy as np

from rosettalink.movers import BaseLinkMover
from rosettalink.utils import IPSAE_PAE_CUTOFF
from rosettalink.utils import ipsae
from rosettalink.utils import pae_matrix


class StructurePredictionMover(BaseLinkMover.BaseLinkMover):
    """Carries the RMSD and metric subtags the structure prediction movers
    share. A mover wrapping a program that predicts no structure subclasses
    BaseLinkMover directly."""

    def parse_rmsd_tag(self, child, data):
        """One RMSD subtag.

        calculation_selector names the residues the RMSD is measured over and
        alignment_selector the residues the structures are superimposed on.
        Both name a residue selector and both default to every residue, so an
        RMSD subtag with neither measures the whole prediction."""
        return {
            "name": child.get_option_string("name"),
            "calculation": self.selector_option(child, "calculation_selector", data),
            "alignment": self.selector_option(child, "alignment_selector", data),
            "atoms": child.get_option_string("atoms") if child.hasOption("atoms") else "ca",
        }

    def parse_metric_tag(self, child, data, quantities):
        """One metric subtag: base_metric names the per residue confidence
        value, one of quantities, and selector the residues it is averaged
        over, defaulting to every residue."""
        base_metric = child.get_option_string("base_metric").lower()
        if base_metric not in quantities:
            raise RuntimeError(
                f"metric {child.get_option_string('name')} has base_metric="
                f"{child.get_option_string('base_metric')}, which is not one of "
                f"{', '.join(quantities)}"
            )
        return {
            "name": child.get_option_string("name"),
            "quantity": base_metric,
            "selector": self.selector_option(child, "selector", data),
        }

    def averaged_over_selection(self, pose, selector, values):
        """One confidence quantity averaged over the residues a selector
        picks. A residue by residue matrix is averaged over the block where
        both residues are selected. None when the selection is empty."""
        resnums = [
            resnum
            for resnum in self.selected_positions(pose, selector)
            if resnum <= len(values)
        ]
        if not resnums:
            return None
        first = values[0]
        if hasattr(first, "__len__") and not isinstance(first, (str, bytes)):
            picked = [values[i - 1][j - 1] for i in resnums for j in resnums]
        else:
            picked = [values[resnum - 1] for resnum in resnums]
        return float(np.mean(picked))

    def parse_ipsae_tag(self, child, data):
        """One ipSAE subtag: the two residue selectors naming the sides of an
        interface, and the predicted aligned error a residue pair must fall
        under to count towards the score."""
        return {
            "name": child.get_option_string("name"),
            "first": self.selector_option(child, "first_selector", data),
            "second": self.selector_option(child, "second_selector", data),
            "pae_cutoff": (float(child.get_option_string("pae_cutoff"))
                           if child.hasOption("pae_cutoff") else IPSAE_PAE_CUTOFF),
        }

    def ipsae_over_selection(self, pose, spec, pae):
        """ipSAE between the two sides an ipSAE subtag picks, read on pose
        and measured on pae. None when either side picks no residue the
        matrix covers."""
        matrix = pae_matrix(pae)
        covered = len(matrix)
        first = [resnum - 1
                 for resnum in self.selected_positions(pose, spec["first"])
                 if resnum <= covered]
        second = [resnum - 1
                  for resnum in self.selected_positions(pose, spec["second"])
                  if resnum <= covered]
        if not first or not second:
            return None
        return ipsae(matrix, first, second, spec["pae_cutoff"])

    def attach_ipsae_metrics(self, emitted, prediction, pae, label=""):
        """Reports every configured ipSAE subtag on emitted, read on
        prediction and measured on pae. A subtag that cannot be measured is
        skipped and warned about rather than reported as zero."""
        from pyrosetta.rosetta.core.pose import setPoseExtraScore

        for spec in self.ipsae_metrics:
            if pae is None:
                self.tracer_warning << (
                    f"Skipping ipSAE {spec['name']}: {label}carries no predicted "
                    f"aligned error\n"
                ) and self.tracer_warning.flush()
                continue

            value = self.ipsae_over_selection(prediction, spec, pae)
            if value is None:
                self.tracer_warning << (
                    f"Skipping ipSAE {spec['name']}: {label}a selector picks no "
                    f"residue it covers\n"
                ) and self.tracer_warning.flush()
                continue

            score_name = f"{self.prefix_name_}{spec['name']}"
            setPoseExtraScore(emitted, score_name, value)
            self.tracer_info << f"\t{label}{score_name}: {value}\n" and self.tracer_info.flush()

    @staticmethod
    def ipsae_attributes():
        """Attributes of the ipSAE subtag, for a mover's schema."""
        import pyrosetta
        from pyrosetta.rosetta.utility.tag import XMLSchemaAttribute, XMLSchemaType
        from pyrosetta.rosetta.utility.tag import xs_string, xs_decimal

        attrlist = pyrosetta.rosetta.std.list_utility_tag_XMLSchemaAttribute_t()
        attrlist.append(XMLSchemaAttribute.required_attribute(
            "name",
            XMLSchemaType(xs_string),
            "Score key this ipSAE is reported under, after prefix_name"))
        attrlist.append(XMLSchemaAttribute.required_attribute(
            "first_selector",
            XMLSchemaType(xs_string),
            "Name of a residue selector naming one side of the interface"))
        attrlist.append(XMLSchemaAttribute.required_attribute(
            "second_selector",
            XMLSchemaType(xs_string),
            "Name of a residue selector naming the other side. The score is the "
            "larger of the two directions, so which side is which does not matter"))
        attrlist.append(XMLSchemaAttribute.attribute_w_default(
            "pae_cutoff",
            XMLSchemaType(xs_decimal),
            "Residue pairs whose predicted aligned error reaches this many Angstrom "
            "do not count towards the score",
            str(IPSAE_PAE_CUTOFF)))
        return attrlist
