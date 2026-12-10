"""One experiment = one ``research/experiments/<id>/spec.toml``, expanded into cells.

```toml
dataset = "instruments-2018-l2o-v1"
seeds = 3                  # first N of SEEDS (default 3), or an explicit list
confirm_seeds = 3          # stage 2: next N of SEEDS after `seeds` (default 3), or a list
[params]                   # shared by all arms, never expanded
epochs = 300
[[arm]]
method = "mf"              # key of METHODS
params = { embedding_size = 64, learning_rate = [1e-3, 1e-2], similarity_weight = [0, 0.01] }
profile = ["minilm", "minilm+shuffle"]  # configs/profiles.toml names (+shuffle:
                                         # control); used when similarity_weight > 0
```

Params are RecBole overall keys, the native model's keys and the method extras
(``check_params``). A list in arm params is a grid axis. ``similarity_weight = 0`` cells have no
profile and no profile-only params, so they are one shared baseline per method
(variant = method). Other cells have variant ``<method>+<profile>`` and carry the
resolved profile dict, so editing a registry entry changes their run keys.
The cell id also covers the dataset's pinned manifest and what the profile
reads (encoder identity or feature table sha256), so new data never reuses
old runs.
"""

import difflib
import itertools
import json
import math
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from recsysup.core import PROTOCOL, SpecError, check_keys, stable_hash
from recsysup.datasets import DATASETS, DatasetEntry
from recsysup.methods import METHODS, NEIGHBOUR_MODES, recbole_keys
from recsysup.profiles.graph import input_identity
from recsysup.profiles.spec import parse_profile

PROFILES = Path(__file__).resolve().parents[2] / "configs" / "profiles.toml"

SEEDS = (0, 1, 42, 7, 123, 2024, 31337, 4242, 99, 5)
# RecBole keys owned by the protocol, the views or the runtime; never in a spec.
FORBIDDEN = set(PROTOCOL) | {
    "seed",
    "dataset",
    "model",
    "data_path",
    "checkpoint_dir",
    "gpu_id",
    "use_gpu",
    "device",
    "state",
    "reproducibility",
    "worker",
    "shuffle",
    "show_progress",
    "save_dataset",
    "dataset_save_path",
    "save_dataloaders",
    "dataloaders_save_path",
    "log_wandb",
    "wandb_project",
    "eval_args",
    "repeatable",
    "valid_metric_bigger",
}
PROFILE_ONLY = {
    "neighbour_mode",
    "penalty_weighting",
}  # meaningless without a profile penalty
PENALTY_WEIGHTINGS = ("uniform", "inv_degree")
SHUFFLE = "+shuffle"
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


@dataclass(frozen=True)
class Cell:
    experiment: str
    method: str
    variant: str
    dataset: str
    manifest_sha256: str  # pinned split of the dataset
    params: dict
    profile_spec: dict | None
    profile_inputs: dict | None  # encoder identity or feature table sha256
    seed: int = 0
    stage: int = 1
    epochs: int | None = None  # stage 2: fixed epochs from the selection
    selection: str | None = None  # stage 2: selection sha256
    n_cells_tuned: int | None = None  # stage 2: cells compared in stage 1
    # W&B job type: train (spec runs), smoke (one epoch) or explore
    # (`recsysup train`). Only train runs can be done.
    job_type: str = "train"

    @property
    def cell_id(self) -> str:
        return stable_hash(
            [
                self.experiment,
                self.method,
                self.variant,
                self.dataset,
                self.manifest_sha256,
                self.params,
                self.profile_spec,
                self.profile_inputs,
            ],
            16,
        )

    @property
    def run_key(self) -> str:
        key = [self.cell_id, self.stage, self.seed, self.epochs, self.selection]
        key += [] if self.job_type == "train" else [self.job_type]
        return stable_hash(key, 16)

    @property
    def profile_name(self) -> str:
        return self.variant.partition("+")[2] or "none"

    @property
    def name(self) -> str:
        return f"{self.variant}-{self.cell_id[:6]}-st{self.stage}-s{self.seed}"


@dataclass(frozen=True)
class Spec:
    path: Path
    experiment: str
    dataset: str
    seeds: tuple[int, ...]
    confirm_seeds: tuple[int, ...]
    cells: tuple[Cell, ...]  # one template per cell, stage 1

    @property
    def selection_path(self) -> Path:
        return self.path.parent / "selection.json"

    def stage1_cells(self) -> list[Cell]:
        return [replace(c, seed=s) for c in self.cells for s in self.seeds]

    def stage2_cells(self, selection: dict) -> list[Cell]:
        check_selection(self, selection)
        by_id = {c.cell_id: c for c in self.cells}
        return [
            replace(
                by_id[variant["cell_id"]],
                stage=2,
                seed=seed,
                epochs=variant["epochs"],
                selection=selection["sha256"],
                n_cells_tuned=variant["n_cells"],
            )
            for variant in selection["variants"].values()
            for seed in self.confirm_seeds
        ]

    def selection(self) -> dict | None:
        if not self.selection_path.exists():
            return None
        return json.loads(self.selection_path.read_text(encoding="utf-8"))

    def stage_cells(self, stage: int) -> list[Cell]:
        if stage == 1:
            return self.stage1_cells()
        selection = self.selection()
        if selection is None:
            raise SpecError(f"stage 2 needs {self.selection_path}; run `exp select`")
        return self.stage2_cells(selection)

    def find(self, run_key: str) -> Cell:
        for cell in self.stage1_cells():
            if cell.run_key == run_key:
                return cell
        if self.selection() is not None:  # a grown spec may no longer match it
            for cell in self.stage_cells(2):
                if cell.run_key == run_key:
                    return cell
        raise SpecError(f"run key {run_key} is not in {self.path}")


def filter_cells(cells: list[Cell], only: list[str] = ()) -> list[Cell]:
    """Keep cells matching every ``key=value`` (variant, method, profile, seed,
    params.<name>); values are TOML literals."""
    wanted = []
    for item in only:
        key, sep, text = item.partition("=")
        if not sep or not (
            key in {"variant", "method", "profile", "seed"} or key.startswith("params.")
        ):
            raise SpecError(
                f"--only needs variant|method|profile|seed|params.<name>=value, got {item!r}"
            )
        wanted.append((key, literal(text)))

    def attribute(cell: Cell, key: str) -> Any:
        if key.startswith("params."):
            return cell.params.get(key[7:], _MISSING)
        return cell.profile_name if key == "profile" else getattr(cell, key)

    return [c for c in cells if all(attribute(c, k) == v for k, v in wanted)]


def literal(text: str) -> Any:
    """A TOML literal (``1e-3``, ``true``, ``[1, 2]``); otherwise the string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


_MISSING = object()


def check_selection(spec: Spec, selection: dict) -> None:
    body = {k: v for k, v in selection.items() if k != "sha256"}
    if stable_hash(body) != selection.get("sha256"):
        raise SpecError("selection.json was modified after `exp select`")
    if selection["experiment"] != spec.experiment:
        raise SpecError("selection belongs to another experiment")
    if selection["stage1_run_keys"] != sorted(c.run_key for c in spec.stage1_cells()):
        raise SpecError("spec changed after selection; run stage 1 and select again")


def read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise SpecError(f"{path}: {error}") from error


def resolve_profile(name: str) -> dict:
    """Canonical profile dict of a ``configs/profiles.toml`` entry.

    ``<name>+shuffle`` is the shuffle control of entry ``<name>``: its profiles
    are permuted among users with evidence by the run's seed.
    """
    base = name.removesuffix(SHUFFLE)
    registry = read_toml(PROFILES)
    if base not in registry:
        raise SpecError(
            f"unknown profile {name!r}; known: {sorted(registry)} (each also as "
            f"<name>{SHUFFLE})"
        )
    profile = parse_profile(base, registry[base])
    return {**profile, "shuffle": True} if name != base else profile


def dataset_entry(name: str) -> DatasetEntry:
    if name not in DATASETS:
        raise SpecError(f"unknown dataset {name!r}; registered: {sorted(DATASETS)}")
    entry = DATASETS[name]
    if entry.manifest_sha256 is None:
        raise SpecError(
            f"dataset {name} has no pinned manifest: run `recsysup prepare-split "
            f"{name}` and pin its sha256 in recsysup.datasets"
        )
    return entry


def check_params(method: str, params: dict) -> dict:
    """Canonical params: RecBole overall keys, the native model's keys and the
    method extras (defaults filled in, numbers as floats); no pipeline-owned keys."""
    entry = METHODS[method]
    if bad := sorted(set(params) & FORBIDDEN):
        raise SpecError(f"{method} params set pipeline-owned keys: {bad}")
    allowed = sorted(
        (
            recbole_keys("overall")
            | recbole_keys(f"model/{entry.base}")
            | {*entry.extras}
        )
        - FORBIDDEN
    )
    for key in sorted(set(params) - set(allowed)):
        close = difflib.get_close_matches(key, allowed, n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        raise SpecError(f"unknown parameter {key!r} for {method}{hint}")
    defaults = {k: v for k, v in entry.extras.items() if v is not None}
    params = {**defaults, **params}
    for key, default in defaults.items():
        value = params[key]
        if isinstance(default, float):
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise SpecError(f"{key} must be a finite number >= 0")
            params[key] = float(value)
        elif isinstance(default, int) and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise SpecError(f"{key} must be an integer >= 1")
    return dict(sorted(params.items()))


def make_cells(
    experiment: str, dataset: str, method: str, params: dict, profiles: list[str]
) -> list[Cell]:
    """Cells of one parameter point: the baseline if weight 0, else one per profile."""
    if method not in METHODS:
        raise SpecError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    entry = dataset_entry(dataset)
    params = check_params(method, params)
    if params["similarity_weight"] == 0:
        params = {k: v for k, v in params.items() if k not in PROFILE_ONLY}
        return [
            Cell(
                experiment,
                method,
                method,
                dataset,
                entry.manifest_sha256,
                params,
                None,
                None,
            )
        ]
    if not profiles:
        raise SpecError(f"{method}: similarity_weight > 0 needs a profile")
    label = method
    if "neighbour_mode" in METHODS[method].extras:
        mode = params.get("neighbour_mode")
        if mode not in NEIGHBOUR_MODES:
            raise SpecError(
                f"{method}: similarity_weight > 0 needs neighbour_mode in {NEIGHBOUR_MODES}"
            )
        label = f"{method}-{mode}"  # each penalty is its own variant
    if (pw := params.get("penalty_weighting")) is not None:
        if pw not in PENALTY_WEIGHTINGS:
            raise SpecError(
                f"{method}: penalty_weighting must be in {PENALTY_WEIGHTINGS}, got {pw!r}"
            )
        if pw == "inv_degree":
            label = f"{label}-invdeg"
    cells = []
    for name in profiles:
        profile = resolve_profile(name)
        variant = f"{label}+{name}"
        inputs = input_identity(profile, entry)
        cells.append(
            Cell(
                experiment,
                method,
                variant,
                dataset,
                entry.manifest_sha256,
                params,
                profile,
                inputs,
            )
        )
    return cells


def explore_cell(
    method: str,
    dataset: str,
    params: dict,
    profile: str | None = None,
    seed: int = 0,
    experiment: str = "explore",
) -> Cell:
    """One stage-1 cell for ad-hoc exploration (VALID only, never done)."""
    if not NAME.fullmatch(experiment):
        raise SpecError(f"experiment label must match {NAME.pattern}")
    if profile is not None and not params.get("similarity_weight"):
        raise SpecError("--profile needs --param similarity_weight=<positive>")
    [cell] = make_cells(
        experiment, dataset, method, params, [profile] if profile else []
    )
    return replace(cell, seed=seed, job_type="explore")


def load_spec(path: Path | str) -> Spec:
    path = Path(path).resolve()
    raw = read_toml(path)
    check_keys("spec", raw, {"dataset", "arm"}, {"seeds", "confirm_seeds", "params"})
    experiment = path.parent.name
    seeds = _seeds(raw.get("seeds", 3), SEEDS, "seeds")
    rest = tuple(s for s in SEEDS if s not in seeds)
    confirm = _seeds(raw.get("confirm_seeds", 3), rest, "confirm_seeds")
    if set(confirm) & set(seeds):
        raise SpecError("confirm_seeds must be disjoint from seeds")
    shared = raw.get("params", {})
    if not isinstance(shared, dict):
        raise SpecError("[params] must be a table")
    cells: dict[str, Cell] = {}
    for arm in raw["arm"]:
        check_keys("[[arm]]", arm, {"method"}, {"params", "profile"})
        method = arm.get("method")
        own = arm.get("params", {})
        if not isinstance(own, dict):
            raise SpecError(f"arm {method}: params must be a table")
        if overlap := sorted(set(own) & set(shared)):
            raise SpecError(f"arm {method} repeats shared params: {overlap}")
        names = arm.get("profile", [])
        names = [names] if isinstance(names, str) else names
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise SpecError(f"arm {method}: profile must be a name or a list of names")
        axes = {k: v for k, v in own.items() if isinstance(v, list)}
        if any(not values for values in axes.values()):
            raise SpecError(f"arm {method} has an empty axis")
        made = [
            cell
            for point in itertools.product(*axes.values())
            for cell in make_cells(
                experiment,
                raw["dataset"],
                method,
                {**shared, **own, **dict(zip(axes, point, strict=True))},
                names,
            )
        ]
        if names and all(cell.profile_spec is None for cell in made):
            raise SpecError(
                f"arm {method} lists profiles but has no similarity_weight > 0 cell"
            )
        for cell in made:
            cells.setdefault(cell.cell_id, cell)
    return Spec(path, experiment, raw["dataset"], seeds, confirm, tuple(cells.values()))


def _seeds(value: Any, pool: tuple[int, ...], key: str) -> tuple[int, ...]:
    if isinstance(value, int) and not isinstance(value, bool):
        if not 1 <= value <= len(pool):
            raise SpecError(f"{key} must be 1..{len(pool)} or a list")
        return pool[:value]
    if (
        not isinstance(value, list)
        or not value
        or len(set(value)) != len(value)
        or not all(type(s) is int and s >= 0 for s in value)
    ):
        raise SpecError(f"{key} must be distinct integers >= 0")
    return tuple(value)
