"""Thin fixed-split adapter for RecBole LightGCN and native Trainer."""

from dataclasses import dataclass
from numbers import Integral

from recsysup.models.profile import ProfileLightGCN
from recsysup.training.engine import evaluate, fit_model, load_checkpoint
from recsysup.training.ranking import BPRSettings, load_benchmark, seed_everything

__all__ = [
    "LightGCNSettings",
    "evaluate",
    "load_checkpoint",
    "load_lightgcn_benchmark",
    "train_lightgcn",
]


@dataclass(frozen=True)
class LightGCNSettings(BPRSettings):
    n_layers: int = 3

    def __post_init__(self):
        super().__post_init__()
        if (
            isinstance(self.n_layers, bool)
            or not isinstance(self.n_layers, Integral)
            or self.n_layers < 0
        ):
            raise ValueError("n_layers must be a nonnegative integer")


def load_lightgcn_benchmark(data_path, dataset_name, settings):
    return load_benchmark(data_path, dataset_name, settings, model_name="LightGCN")


def train_lightgcn(
    data_path,
    dataset_name,
    output_dir,
    *,
    settings,
    neighbours=None,
    on_epoch=None,
    benchmark=None,
    max_seconds=None,
    evaluate_test=True,
):
    benchmark = benchmark or load_lightgcn_benchmark(data_path, dataset_name, settings)
    seed_everything(settings.seed)
    # RecBole builds the graph from the training split, never all benchmark rows.
    model = ProfileLightGCN(benchmark.config, benchmark.train_loader.dataset).to(
        benchmark.config["device"]
    )
    if neighbours is not None:
        model.set_neighbours(*neighbours)
    elif settings.similarity_weight:
        raise ValueError("similarity_weight requires neighbours")
    return fit_model(
        benchmark,
        model,
        output_dir,
        on_epoch=on_epoch,
        max_seconds=max_seconds,
        evaluate_test=evaluate_test,
    )
