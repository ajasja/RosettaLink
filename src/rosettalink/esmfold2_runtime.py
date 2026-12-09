# @file esmfold2_runtime.py
# @brief The esm calls behind the ESMFold2 mover: loading a model, folding,
#        and reading confidence values off a result.
#
# Imports no pyrosetta, so it loads in an environment that has esm but not
# PyRosetta. esm itself is imported inside the functions that need it, so
# this module also imports where esm is absent.
#
# Used by movers/ESMFold2.py when it folds in process, and by
# esmfold2_worker.py when it folds in a subprocess.

import json
import time
from pathlib import Path

# Spelling of the model class has varied between esm releases.
MODEL_CLASS_NAMES = ("EsmFold2Model", "ESMFold2Model")

# Confidence metrics read off a result, in the order they are reported.
# Values are recorded exactly as the model produces them: the ESMFold2 model
# card documents pLDDT on 0-100 while its own examples print values on 0-1,
# so nothing here is rescaled to match AF2 or Boltz.
CONFIDENCE_KEYS = ("plddt", "ptm", "iptm", "pae", "pde")

# Per residue confidence values a metric subtag averages over a selection:
# plddt one value per residue, pae and pde a residue by residue matrix.
PER_RESIDUE_QUANTITIES = ("plddt", "pae", "pde")

# Loaded models, keyed by (model, device). Module level rather than per
# instance because RosettaScripts clones movers - a MultiplePoseMover hands
# each pose its own clone, and per-instance state would reload the weights
# for every design.
_MODEL_CACHE = {}


def load_model(model_id, device, log=None):
    """Returns the ESMFold2 model for model_id on device, loading it on first
    use and reusing it afterwards. model_id is a huggingface repo id or a
    local directory. log, when given, is called with each progress message."""
    def say(message):
        if log is not None:
            log(message)

    cache_key = (model_id, device)
    if cache_key in _MODEL_CACHE:
        say(f"Reusing model already loaded for {cache_key}\n")
        return _MODEL_CACHE[cache_key]

    try:
        import esm.models.esmfold2 as esmfold2_module
    except ImportError as error:
        raise RuntimeError(
            f"Could not import esm.models.esmfold2: {error}\n"
            f"ESMFold2 needs esm 3.4.0 or newer, which requires python 3.12 or "
            f"newer. An older esm (3.2.x and earlier) imports fine but has no "
            f"esmfold2 module."
        )

    model_class = None
    for class_name in MODEL_CLASS_NAMES:
        model_class = getattr(esmfold2_module, class_name, None)
        if model_class is not None:
            break
    if model_class is None:
        raise RuntimeError(
            f"None of {MODEL_CLASS_NAMES} found in esm.models.esmfold2. "
            f"Available: {sorted(name for name in dir(esmfold2_module) if 'old2' in name)}"
        )

    say(f"Loading {model_id} onto {device} (first use)\n")
    started = time.perf_counter()
    try:
        model = model_class.from_pretrained(model_id, device=device).eval()
    except TypeError:
        # Releases that take the device separately rather than at load time.
        model = model_class.from_pretrained(model_id).to(device).eval()
    say(f"Loaded {model_id} in {time.perf_counter() - started:.1f}s\n")

    _MODEL_CACHE[cache_key] = model
    return model


def fold(model, chains, options):
    """Folds every chain as one complex and returns the raw esm result. One
    protein entry per chain keeps the residue numbering of the prediction
    aligned with the pose the mover was handed."""
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        ProteinInput,
        StructurePredictionInput,
    )

    prediction_input = StructurePredictionInput(
        sequences=[
            ProteinInput(id=chain["id"], sequence=chain["sequence"])
            for chain in chains
        ]
    )
    return ESMFold2InputBuilder().fold(model, prediction_input, **options)


def as_samples(result):
    """Normalises the fold() return value into one entry per diffusion
    sample. A single result becomes a one-item list."""
    if isinstance(result, (list, tuple)):
        return list(result)
    for attribute in ("samples", "results", "predictions"):
        candidate = getattr(result, attribute, None)
        if isinstance(candidate, (list, tuple)):
            return list(candidate)
    return [result]


def structure_text(model, sample):
    """Serialises one sample. Returns (text, suffix), preferring pdb over
    mmcif; Rosetta reads either."""
    attempted = []

    for method_name, suffix in (("result_to_pdb", ".pdb"), ("result_to_cif", ".cif")):
        method = getattr(model, method_name, None)
        if method is None:
            continue
        attempted.append(f"model.{method_name}()")
        text = method(sample)
        if isinstance(text, str):
            return text, suffix

    complex_object = getattr(sample, "complex", None)
    if complex_object is not None:
        for method_name, suffix in (("to_pdb", ".pdb"), ("to_mmcif", ".cif")):
            method = getattr(complex_object, method_name, None)
            if method is None:
                continue
            attempted.append(f"result.complex.{method_name}()")
            text = method()
            if isinstance(text, str):
                return text, suffix

    for attribute, suffix in (("pdb", ".pdb"), ("mmcif", ".cif"), ("cif", ".cif")):
        text = getattr(sample, attribute, None)
        if text is None:
            continue
        attempted.append(f"result.{attribute}")
        if isinstance(text, str):
            return text, suffix

    raise RuntimeError(
        f"Could not serialise the ESMFold2 result to pdb or mmcif. Tried: "
        f"{attempted or 'nothing - the result exposes none of the known names'}. "
        f"Result attributes: {sorted(name for name in dir(sample) if not name.startswith('_'))}"
    )


def to_scalar(value):
    """Mean of a tensor or array, or the number itself. None if neither."""
    mean = getattr(value, "mean", None)
    if callable(mean):
        value = mean()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def per_residue_values(sample, quantity):
    """The confidence array of one sample for one quantity, before it is
    reduced to a scalar. None when the sample carries no such array."""
    value = sample.get(quantity) if isinstance(sample, dict) else getattr(sample, quantity, None)
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if not isinstance(value, (list, tuple)):
        return None
    return value


def confidence_scores(sample):
    """Scalar confidence metrics of one sample, keyed as in CONFIDENCE_KEYS.
    Per-residue arrays are reduced to their mean."""
    scores = {}
    for key in CONFIDENCE_KEYS:
        value = sample.get(key) if isinstance(sample, dict) else getattr(sample, key, None)
        if value is None:
            continue
        scalar = to_scalar(value)
        if scalar is not None:
            scores[key] = scalar
    return scores


def parse_fold_kwargs(text):
    """Parses fold_kwargs="NAME=VALUE,NAME=VALUE" into a dict passed straight
    to the esm fold() call. Values are read as json when they parse as json
    (numbers, true/false, null) and as plain strings otherwise."""
    kwargs = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        name, separator, value = item.partition("=")
        if not separator:
            raise RuntimeError(f"fold_kwargs expects NAME=VALUE, got: {item}")
        try:
            kwargs[name.strip()] = json.loads(value)
        except json.JSONDecodeError:
            kwargs[name.strip()] = value
    return kwargs


def sample_payload(sample):
    """The confidence record written beside a prediction: every quantity of
    CONFIDENCE_KEYS the sample carries, per residue where the sample has an
    array and as a scalar otherwise. Reading it back with json.load gives a
    mapping confidence_scores and per_residue_values both accept."""
    scalars = confidence_scores(sample)
    payload = {}
    for key in CONFIDENCE_KEYS:
        array = per_residue_values(sample, key)
        if array is not None:
            payload[key] = array
        elif key in scalars:
            payload[key] = scalars[key]
    return payload


def write_samples(model, samples, stem, log=None):
    """Writes prediction_<stem>_<sample><suffix> and
    confidence_<stem>_<sample>.json into the current directory, one pair per
    sample. Returns the structure file names in sample order."""
    def say(message):
        if log is not None:
            log(message)

    written = []
    for sample_index, sample in enumerate(samples):
        text, suffix = structure_text(model, sample)
        structure_file = Path(f"prediction_{stem}_{sample_index}{suffix}")
        structure_file.write_text(text)

        confidence_file = Path(f"confidence_{stem}_{sample_index}.json")
        confidence_file.write_text(json.dumps(sample_payload(sample)))

        say(f"Wrote {structure_file} and {confidence_file}\n")
        written.append(structure_file)
    return written
