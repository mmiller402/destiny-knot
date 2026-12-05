"""
Model checkpoints: one file with everything needed to run the networks without the dataset —
weights, ModelConfig, vocabularies, normalization stats and the normalized feature tables.

Make an untrained checkpoint (for testing the play pipeline only):

    python checkpoint.py --dataset ../../data/dataset --out ../../models/untrained.pt
"""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from dataset import load_dataset_vocabs, load_stats
from model_data import Normalizer, normalized_tables
from models import BattleNet, ModelConfig, TeamPreviewNet, build_models
from vocab import RESERVED, Vocab

FORMAT_VERSION = 1


@dataclass
class LoadedModel:
    config: ModelConfig
    vocabs: dict[str, Vocab]
    normalize: Normalizer
    team_preview: TeamPreviewNet
    battle: BattleNet
    trained: bool


def save_checkpoint(path: Path, cfg: ModelConfig, team_preview: TeamPreviewNet, battle: BattleNet,
                    vocabs: dict[str, Vocab], stats: dict, tables: dict[str, np.ndarray], trained: bool):  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "trained": trained,
        "config": asdict(cfg),
        "vocabs": {name: vocab.names for name, vocab in vocabs.items()},
        "stats": {name: (torch.from_numpy(mean), torch.from_numpy(std)) for name, (mean, std) in stats.items()},
        "tables": {name: torch.from_numpy(table) for name, table in tables.items()},
        "state_dict": torch.nn.ModuleDict({"team_preview": team_preview, "battle": battle}).state_dict(),
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, device: str = "cpu") -> LoadedModel:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload["format_version"] != FORMAT_VERSION:
        raise ValueError(f"{path}: checkpoint format {payload['format_version']}, expected {FORMAT_VERSION}")
    cfg = ModelConfig(**payload["config"])
    vocabs = {name: Vocab(name, names[len(RESERVED) :]) for name, names in payload["vocabs"].items()}
    stats = {name: (mean.numpy(), std.numpy()) for name, (mean, std) in payload["stats"].items()}
    tables = {name: table.numpy() for name, table in payload["tables"].items()}
    team_preview, battle = build_models(cfg, vocabs, tables)
    torch.nn.ModuleDict({"team_preview": team_preview, "battle": battle}).load_state_dict(payload["state_dict"])
    team_preview.to(device).eval()
    battle.to(device).eval()
    return LoadedModel(cfg, vocabs, Normalizer(stats), team_preview, battle, payload["trained"])


def make_untrained(dataset_root: Path, out: Path, seed: int = 0):
    """Randomly initialized networks with the dataset's vocabularies, stats and tables."""
    torch.manual_seed(seed)
    vocabs = load_dataset_vocabs(dataset_root)
    stats = load_stats(dataset_root)
    tables = normalized_tables(vocabs, stats)
    cfg = ModelConfig()
    team_preview, battle = build_models(cfg, vocabs, tables)
    save_checkpoint(out, cfg, team_preview, battle, vocabs, stats, tables, trained=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create an untrained checkpoint for testing the play pipeline")
    parser.add_argument("--dataset", type=Path, required=True, help="dataset folder (vocab/ and stats/)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    make_untrained(args.dataset, args.out, args.seed)
    print(f"Wrote untrained checkpoint to {args.out}")
