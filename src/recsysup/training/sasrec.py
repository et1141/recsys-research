"""Native RecBole SASRec training, distinct from archived exp007.

Native BPR on chronological prefix examples replaces all-position sampled BCE.
The backbone, initialization, Adam defaults and early stopping are RecBole's.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from recsysup.data.sequential import load_recbole_sequential
from recsysup.models.sasrec import ProfileSASRec, SASRec
from recsysup.training.ranking import seed_everything, validate_neighbours

VARIANTS = ("sasrec", "sasrec-user", "sasrec-profile", "sasrec-profile-shuffled")


@dataclass(frozen=True)
class SASRecSettings:
    seed: int = 0
    embedding_size: int = 64
    max_length: int = 50
    n_blocks: int = 2
    n_heads: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    similarity_weight: float = 0.0
    batch_size: int = 256
    eval_batch_size: int = 128
    epochs: int = 200
    patience: int = 10
    device: str = "cpu"

    def __post_init__(self):
        for name in (
            "seed",
            "embedding_size",
            "max_length",
            "n_blocks",
            "n_heads",
            "batch_size",
            "eval_batch_size",
            "epochs",
            "patience",
        ):
            value = getattr(self, name)
            minimum = 0 if name == "seed" else 1
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.embedding_size % self.n_heads or not 0 <= self.dropout < 1:
            raise ValueError("invalid head count or dropout")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.similarity_weight) or self.similarity_weight < 0:
            raise ValueError("similarity_weight must be finite and nonnegative")


def build_model(benchmark, settings, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown SASRec variant")
    seed_everything(settings.seed)
    cls = SASRec if variant == "sasrec" else ProfileSASRec
    return cls(benchmark.config, benchmark.dataset).to(benchmark.config["device"])


def train_sasrec(
    benchmark,
    output_dir: Path,
    *,
    settings: SASRecSettings,
    variant: str,
    neighbours: tuple[np.ndarray, np.ndarray] | None = None,
    on_epoch=None,
    max_seconds=None,
    evaluate_test=True,
):
    """Adapt chronological examples, then delegate training/evaluation to RecBole."""
    from recsysup.training.engine import fit_model

    if variant not in VARIANTS:
        raise ValueError("unknown SASRec variant")
    is_profile = variant in ("sasrec-profile", "sasrec-profile-shuffled")
    if is_profile != bool(settings.similarity_weight):
        raise ValueError(
            "profile variants require positive similarity_weight; controls require zero"
        )
    if is_profile != (neighbours is not None):
        raise ValueError("only profile variants require neighbours")
    output_dir.mkdir(parents=True, exist_ok=True)
    native = load_recbole_sequential(benchmark, output_dir / "recbole-data", settings)
    model = build_model(native, settings, variant)
    if neighbours is not None:
        assert isinstance(model, ProfileSASRec)
        indices, weights = validate_neighbours(*neighbours, len(benchmark.user_tokens))
        # Profiles were constructed against the prepared benchmark's token map.
        old_users = {str(token): i for i, token in enumerate(benchmark.user_tokens)}
        rows = torch.tensor([old_users[str(token)] for token in native.user_tokens])
        inverse = torch.empty(len(rows), dtype=torch.long)
        inverse[rows] = torch.arange(len(rows))
        model.set_neighbours(inverse[indices[rows]], weights[rows])
    return fit_model(
        native,
        model,
        output_dir,
        on_epoch=on_epoch,
        max_seconds=max_seconds,
        evaluate_test=evaluate_test,
    )
