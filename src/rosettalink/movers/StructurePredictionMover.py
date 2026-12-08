# @file movers/StructurePredictionMover.py
# @brief Base class of the movers that fold a pose and score the prediction.

from rosettalink.movers import BaseLinkMover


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
        return float(sum(float(value) for value in picked) / len(picked))
