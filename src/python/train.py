"""
Trains the Destiny Knot networks by imitating the players in the replay dataset (behaviour cloning).

Usage (from src/python):

    python train.py                              # 2 epochs on data/dataset -> models/destiny_knot.pt
    python train.py --epochs 1 --max-hours 3     # shorter run
    python train.py --evaluate ../../models/destiny_knot.pt   # test-split metrics only

Training state is saved in --run-dir (default ../../runs/main) at every validation; running the
same command again resumes where it stopped (Ctrl+C also saves before exiting). The checkpoint with
the lowest validation loss is written to --out in the format play.py loads.

Each optimizer step uses one batch of in-battle decisions; team preview batches are added to the
same step at their natural share (so every team preview example is seen once per epoch).
"""

import argparse
import json
import math
import queue
import signal
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from checkpoint import load_checkpoint, save_checkpoint
from dataset import load_stats
from losses import battle_losses, team_preview_losses, total
from model_data import ShardedDataset, feature_tables, iterate_batches
from models import ModelConfig, build_models

REPO = Path(__file__).resolve().parents[2]


@dataclass
class TrainConfig:
    epochs: float = 2.0
    batch_size: int = 512
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    eval_every: float = 0.25  # epochs between validations
    val_decisions: int = 50_000  # validation subset size (fixed rows)
    val_battles: int = 20_000
    log_every: int = 50
    save_every: int = 500  # steps between resumable saves (also saved at every validation)
    prefetch: int = 4  # batches built ahead on a background thread
    seed: int = 0
    max_hours: float | None = None
    loss_weights: dict[str, float] = field(default_factory=dict)  # name -> weight; 1.0 if absent


def _lr_factor(step: int, warmup: int, total_steps: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min((step - warmup) / max(total_steps - warmup, 1), 1.0)
    return 0.5 * (1 + math.cos(math.pi * progress))


def _param_groups(modules, weight_decay: float):
    """Weight decay on matrices only (not biases, norms, embeddings' padding is unaffected)."""
    seen, decay, no_decay = set(), [], []
    for module in modules:
        for p in module.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            (decay if p.ndim >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def prefetch(load, items, depth: int):
    """Yields load(item) for each item, building up to `depth` results ahead on a background
    thread (batch building reads from memory-mapped shards while the model trains)."""
    done = object()
    buffer: queue.Queue = queue.Queue(maxsize=depth)
    cancelled = threading.Event()

    def worker():
        try:
            for item in items:
                if cancelled.is_set():
                    return
                buffer.put(load(item))
        except BaseException as error:  # surface loading errors in the training loop
            buffer.put(error)
        buffer.put(done)

    threading.Thread(target=worker, daemon=True).start()
    try:
        while (result := buffer.get()) is not done:
            if isinstance(result, BaseException):
                raise result
            yield result
    finally:
        cancelled.set()
        while not buffer.empty():  # unblock the worker if it is waiting to put
            buffer.get_nowait()


def _fixed_subset(rows: np.ndarray, n: int, seed: int) -> np.ndarray:
    return rows[np.random.default_rng(seed).permutation(len(rows))[:n]]


@torch.no_grad()
def evaluate(ds: ShardedDataset, tp_net, battle_net, decision_rows, battle_rows, batch_size: int) -> dict[str, float]:
    """Mean losses and metrics over the given rows (weighted by batch size)."""
    tp_net.eval()
    battle_net.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}

    def add(values: dict, n: int):
        for name, value in values.items():
            sums[name] = sums.get(name, 0.0) + float(value) * n
            counts[name] = counts.get(name, 0) + n

    for rows in iterate_batches(decision_rows, batch_size, shuffle=False):
        b = ds.battle_batch(rows)
        losses, metrics = battle_losses(battle_net(b), b)
        add({**losses, **metrics}, len(rows))
    for rows in iterate_batches(battle_rows, batch_size, shuffle=False):
        b = ds.team_preview_batch(rows)
        add(team_preview_losses(tp_net(b), b), len(rows))
    tp_net.train()
    battle_net.train()
    return {name: sums[name] / counts[name] for name in sums}


def train(dataset_root: Path, out: Path, run_dir: Path, cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading the dataset from {dataset_root} (the first run after a restart can take several minutes)", flush=True)
    ds = ShardedDataset(dataset_root, progress=True)
    train_split, val_split = ds.split(0), ds.split(1)
    val_decisions = _fixed_subset(val_split.decision_rows, cfg.val_decisions, cfg.seed)
    val_battles = _fixed_subset(val_split.battle_rows, cfg.val_battles, cfg.seed)
    tables = feature_tables(dataset_root)
    stats = load_stats(dataset_root)
    model_cfg = ModelConfig()
    tp_net, battle_net = build_models(model_cfg, ds.vocabs, tables)
    both = torch.nn.ModuleDict({"team_preview": tp_net, "battle": battle_net})
    optimizer = torch.optim.AdamW(_param_groups([tp_net, battle_net], cfg.weight_decay), lr=cfg.lr)

    steps_per_epoch = math.ceil(len(train_split.decision_rows) / cfg.batch_size)
    total_steps = int(cfg.epochs * steps_per_epoch)
    tp_batches_per_epoch = math.ceil(len(train_split.battle_rows) / cfg.batch_size)
    tp_every = max(steps_per_epoch // tp_batches_per_epoch, 1)
    eval_every = max(int(cfg.eval_every * steps_per_epoch), 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _lr_factor(s, cfg.warmup_steps, total_steps)
    )

    state_path = run_dir / "state.pt"
    step, best_val = 0, float("inf")
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        both.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, best_val = state["step"], state["best_val"]
        print(f"Resumed from {state_path} at step {step}/{total_steps}", flush=True)
    (run_dir / "config.json").write_text(json.dumps({"train": asdict(cfg), "model": asdict(model_cfg)}, indent=1))
    print(
        f"Training on {len(train_split.decision_rows):,} decisions and {len(train_split.battle_rows):,} team previews: "
        f"{total_steps:,} steps ({steps_per_epoch:,} per epoch), batch {cfg.batch_size}, "
        f"validation every {eval_every:,} steps",
        flush=True,
    )

    def save_state():
        torch.save(
            {"model": both.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "step": step, "best_val": best_val},  # fmt: skip
            state_path,
        )

    def validate():
        nonlocal best_val
        metrics = evaluate(ds, tp_net, battle_net, val_decisions, val_battles, cfg.batch_size)
        val_loss = sum(cfg.loss_weights.get(k, 1.0) * v for k, v in metrics.items() if not k.endswith("_acc"))
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            save_checkpoint(out, model_cfg, tp_net, battle_net, ds.vocabs, stats, tables, trained=True)
        record = {"step": step, "epoch": step / steps_per_epoch, "val_loss": val_loss, "best": improved, **metrics}
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"type": "val", **record}) + "\n")
        shown = {k: round(v, 3) for k, v in metrics.items()}
        print(f"[val] step {step} epoch {step / steps_per_epoch:.2f} loss {val_loss:.3f}{' (best, saved)' if improved else ''} {shown}", flush=True)
        save_state()

    stop = {"requested": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(requested=True))
    deadline = time.time() + cfg.max_hours * 3600 if cfg.max_hours else None
    running: dict[str, float] = {}
    started, started_step = time.time(), step
    tp_net.train()
    battle_net.train()

    while step < total_steps and not stop["requested"]:
        epoch = step // steps_per_epoch
        rng = np.random.default_rng(cfg.seed + epoch)
        decision_batches = list(iterate_batches(train_split.decision_rows, cfg.batch_size, True, rng))
        tp_batches = list(iterate_batches(train_split.battle_rows, cfg.batch_size, True, rng))
        def load(i: int):
            tp_rows = tp_batches[i // tp_every] if i % tp_every == 0 and i // tp_every < len(tp_batches) else None
            return ds.battle_batch(decision_batches[i]), None if tp_rows is None else ds.team_preview_batch(tp_rows)

        batches = prefetch(load, range(step - epoch * steps_per_epoch, len(decision_batches)), cfg.prefetch)
        for b, tb in batches:
            if step >= total_steps or stop["requested"] or (deadline and time.time() > deadline):
                break
            losses, metrics = battle_losses(battle_net(b), b)
            if tb is not None:
                losses.update(team_preview_losses(tp_net(tb), tb))
            loss = total(losses, cfg.loss_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            for name, value in {**losses, **metrics}.items():
                value = value.detach().item() if torch.is_tensor(value) else float(value)
                running[name] = 0.98 * running.get(name, value) + 0.02 * value
            if step % cfg.log_every == 0:
                rate = (step - started_step) * cfg.batch_size / (time.time() - started)
                eta = (total_steps - step) * cfg.batch_size / rate / 3600
                shown = " ".join(f"{k} {v:.3f}" for k, v in running.items())
                print(f"step {step}/{total_steps} lr {scheduler.get_last_lr()[0]:.2e} {rate:.0f} dec/s ETA {eta:.1f}h | {shown}", flush=True)
                with open(run_dir / "metrics.jsonl", "a") as f:
                    f.write(json.dumps({"type": "train", "step": step, **running}) + "\n")
            if step % eval_every == 0:
                validate()
            elif step % cfg.save_every == 0:
                save_state()  # resume point between validations
        if deadline and time.time() > deadline:
            print("Time limit reached", flush=True)
            break
    if step % eval_every != 0:
        validate()
    save_state()
    print(f"Stopped at step {step}/{total_steps}; best validation loss {best_val:.3f}; checkpoint {out}", flush=True)


def evaluate_checkpoint(dataset_root: Path, checkpoint: Path, split: int = 2):
    """Metrics of a saved checkpoint on a split (default: test)."""
    model = load_checkpoint(checkpoint)
    ds = ShardedDataset(dataset_root)
    rows = ds.split(split)
    metrics = evaluate(ds, model.team_preview, model.battle, rows.decision_rows, rows.battle_rows, 512)
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=1))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Destiny Knot networks")
    parser.add_argument("--dataset", type=Path, default=REPO / "data" / "dataset")
    parser.add_argument("--out", type=Path, default=REPO / "models" / "destiny_knot.pt")
    parser.add_argument("--run-dir", type=Path, default=REPO / "runs" / "main")
    parser.add_argument("--epochs", type=float, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--max-hours", type=float, default=None, help="stop (and save) after this long")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: all)")
    parser.add_argument("--evaluate", type=Path, default=None, help="only evaluate this checkpoint on the test split")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.evaluate:
        evaluate_checkpoint(args.dataset, args.evaluate)
    else:
        cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_hours=args.max_hours)
        train(args.dataset, args.out, args.run_dir, cfg)
