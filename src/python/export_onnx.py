"""
Exports both networks to ONNX, for viewing in a graph viewer such as Netron (https://netron.app).

Usage (from src/python):

    python export_onnx.py                                              # random weights (models/untrained.pt)
    python export_onnx.py --checkpoint ../../models/destiny_knot.pt    # trained weights

Writes <checkpoint>_team_preview.onnx and <checkpoint>_battle.onnx next to the checkpoint.

A raw export is hundreds of low-level operations, so they are grouped into named blocks (encoders,
attention layers, heads) stored as ONNX functions: a viewer shows one box per block, and opening a
box shows the operations inside. The files are complete, runnable models with a batch size of 1.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import helper

from checkpoint import load_checkpoint
from model_data import ShardedDataset

REPO = Path(__file__).resolve().parents[2]
DOMAIN = "destiny_knot"

# Encoder methods that get their own block
ENCODER_BLOCKS = {
    "sheets": "TeamSheetEncoder",
    "battle_pokemon_tokens": "BattlePokemonEncoder",
    "field_token": "FieldEncoder",
    "side_tokens": "SideEncoder",
}
# Everything that only feeds one of these outputs belongs to that head
BATTLE_HEADS = {
    "policy": "PlayerPolicyHead",
    "opp_policy": "OpponentPolicyHead",
    "value": "WinProbabilityHead",
    "belief": "HiddenPokemonHead",
}
PICKS = ("lead_a", "lead_b", "back_1", "back_2")
TEAM_PREVIEW_HEADS = {
    "value": "WinProbabilityHead",
    **{name: "PlayerTeamPicksHead" for name in PICKS},
    **{f"opp_{name}": "OpponentTeamPicksHead" for name in PICKS},
}


class MethodBlock(torch.nn.Module):
    """Runs a method as a module, so the exporter labels its operations with a scope name."""

    def __init__(self, method):
        super().__init__()
        self._method = [method]  # in a list so the owning module isn't registered a second time

    def forward(self, *args):
        return self._method[0](*args)


class ExportWrapper(torch.nn.Module):
    """Takes the batch as separate named tensors (ONNX inputs) and returns the outputs as a tuple."""

    def __init__(self, net: torch.nn.Module, input_names: list[str]):
        super().__init__()
        self.net, self.input_names = net, input_names
        self.blocks = torch.nn.ModuleDict()
        for method, block in ENCODER_BLOCKS.items():
            self.blocks[block] = MethodBlock(getattr(net.encoders, method))
            # The instance attribute shadows the method, so the network calls the block instead
            object.__setattr__(net.encoders, method, self.blocks[block])

    def forward(self, *tensors):
        return tuple(self.net(dict(zip(self.input_names, tensors))).values())


class RecordingDict(dict):
    """Remembers which keys were read (the network's real inputs; batches also hold labels)."""

    def __init__(self, *args):
        super().__init__(*args)
        self.used: dict[str, None] = {}

    def __getitem__(self, key):
        self.used[key] = None
        return super().__getitem__(key)


# ---------------------------------------------------------------------------
# Grouping operations into blocks
# ---------------------------------------------------------------------------


def assign_blocks(graph: onnx.GraphProto, heads: dict[str, str]) -> list[str]:
    """Block name for every node of the graph."""
    producer = {out: i for i, node in enumerate(graph.node) for out in node.output}
    reaches: list[set[str]] = [set() for _ in graph.node]  # heads each node feeds
    feeds_trunk = [False] * len(graph.node)
    names: list[str | None] = []
    for node in graph.node:
        scopes = " ".join(p.value for p in node.metadata_props if p.key == "pkg.torch.onnx.name_scopes")
        encoder = re.search(r"blocks\.(\w+)", scopes)
        layer = re.search(r"trunk\.encoder\.layers\.(\d+)", scopes)
        names.append(encoder.group(1) if encoder else f"AttentionLayer{int(layer.group(1)) + 1}" if layer else None)
    for output in graph.output:
        if output.name in producer:
            reaches[producer[output.name]].add(heads[output.name])
    for i in reversed(range(len(graph.node))):  # nodes are in topological order
        for name in graph.node[i].input:
            if name in producer:
                reaches[producer[name]] |= reaches[i]
                feeds_trunk[producer[name]] |= feeds_trunk[i] or (names[i] or "").startswith("AttentionLayer")
    for i, name in enumerate(names):
        if name is None:
            if feeds_trunk[i]:
                names[i] = "TokenAssembly"
            else:
                names[i] = next(iter(reaches[i])) if len(reaches[i]) == 1 else "TokenOutputs"
    return names


def split_acyclic(graph: onnx.GraphProto, names: list[str]) -> list[int]:
    """Group number per node. Nodes of one block share a group unless that would make two groups
    depend on each other (impossible to draw or run), in which case the block continues in a new one."""
    producer = {out: i for i, node in enumerate(graph.node) for out in node.output}
    parents: list[set[int]] = []  # groups each group depends on
    latest: dict[str, list[int]] = {}
    group_of: list[int] = []

    def depends_on(group: int, target: int) -> bool:
        stack, seen = [group], set()
        while stack:
            current = stack.pop()
            if current == target:
                return True
            if current not in seen:
                seen.add(current)
                stack.extend(parents[current])
        return False

    for i, node in enumerate(graph.node):
        sources = {group_of[producer[name]] for name in node.input if name in producer}
        for group in latest.setdefault(names[i], []):
            if not any(source != group and depends_on(source, group) for source in sources):
                break
        else:
            group = len(parents)
            parents.append(set())
            latest[names[i]].append(group)
        parents[group] |= sources - {group}
        group_of.append(group)
    return group_of


def group_into_functions(model: onnx.ModelProto, heads: dict[str, str]) -> onnx.ModelProto:
    """The same model with every block turned into one call of an ONNX function."""
    graph = model.graph
    names = assign_blocks(graph, heads)
    group_of = split_acyclic(graph, names)
    weights = {w.name: w for w in graph.initializer}
    graph_outputs = {o.name for o in graph.output}
    consumers: dict[str, set[int]] = {}
    for i, node in enumerate(graph.node):
        for name in node.input:
            consumers.setdefault(name, set()).add(group_of[i])

    functions, calls, dependencies = [], {}, {}
    produced_by = {out: group_of[i] for i, node in enumerate(graph.node) for out in node.output}
    used_names: dict[str, int] = {}
    for group in range(max(group_of) + 1):
        members = [i for i, g in enumerate(group_of) if g == group]
        nodes = [graph.node[i] for i in members]
        inside = {out for node in nodes for out in node.output}
        read = list(dict.fromkeys(name for node in nodes for name in node.input if name and name not in inside))
        inputs = [name for name in read if name not in weights]
        outputs = [out for node in nodes for out in node.output
                   if out and (out in graph_outputs or consumers.get(out, set()) - {group})]  # fmt: skip
        # Functions can't see the model's weights, so each block carries its own as constants
        constants = [helper.make_node("Constant", [], [name], value=weights[name]) for name in read if name in weights]
        block = names[members[0]]
        used_names[block] = used_names.get(block, 0) + 1
        if used_names[block] > 1:
            block = f"{block}_part{used_names[block]}"
        functions.append(helper.make_function(DOMAIN, block, inputs, outputs, constants + nodes, list(model.opset_import)))
        calls[group] = helper.make_node(block, inputs, outputs, name=block, domain=DOMAIN)
        dependencies[group] = {produced_by[name] for name in inputs if name in produced_by}

    ordered, done = [], set()
    while len(done) < len(calls):
        ready = [g for g in calls if g not in done and dependencies[g] <= done]
        ordered.extend(calls[g] for g in ready)
        done.update(ready)
    grouped = helper.make_graph(ordered, graph.name, list(graph.input), list(graph.output))
    return helper.make_model(
        grouped, functions=functions, ir_version=model.ir_version,
        opset_imports=[*model.opset_import, helper.make_opsetid(DOMAIN, 1)],
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export(net: torch.nn.Module, batches: list[dict], heads: dict[str, str], path: Path):
    """Exports `net` and checks the ONNX model against PyTorch on every batch (batch size 1)."""
    net.eval()
    with torch.no_grad():
        recorded = RecordingDict(batches[0])
        output_names = list(net(recorded))
        expected = [[t.numpy() for t in net(batch).values()] for batch in batches]
    input_names = list(recorded.used)
    program = torch.onnx.export(
        ExportWrapper(net, input_names).eval(), tuple(batches[0][n] for n in input_names),
        input_names=input_names, output_names=output_names, dynamo=True, verbose=False,
    )  # fmt: skip
    raw = program.model_proto
    model = group_into_functions(raw, heads)
    onnx.checker.check_model(model)
    onnx.save(model, path)

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for batch, want in zip(batches, expected):
        got = session.run(output_names, {i.name: batch[i.name].numpy() for i in session.get_inputs()})
        worst = max(worst, *(float(np.abs(g - w).max()) for g, w in zip(got, want)))
    if worst > 1e-2:
        raise RuntimeError(f"{path.name}: ONNX and PyTorch outputs differ by up to {worst:.3g}")
    print(f"{path} ({path.stat().st_size / 1e6:.1f} MB): {len(raw.graph.node)} operations in {len(model.graph.node)} "
          f"blocks; matches PyTorch on {len(batches)} examples (largest difference {worst:.1e})")  # fmt: skip
    for node in model.graph.node:
        print("   ", node.op_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the networks to ONNX for viewing")
    parser.add_argument("--checkpoint", type=Path, default=REPO / "models" / "untrained.pt")
    parser.add_argument("--dataset", type=Path, default=REPO / "data" / "dataset", help="source of the example inputs")
    args = parser.parse_args()

    dataset = ShardedDataset(args.dataset)
    rows = dataset.split(1)
    pick = lambda r: r[np.linspace(0, len(r) - 1, 20).astype(int)]
    stem = args.checkpoint.with_suffix("")
    # Loaded once per network: exporting changes how the shared encoders are called
    export(load_checkpoint(args.checkpoint).team_preview,
           [dataset.team_preview_batch(row[None]) for row in pick(rows.battle_rows)],
           TEAM_PREVIEW_HEADS, Path(f"{stem}_team_preview.onnx"))  # fmt: skip
    export(load_checkpoint(args.checkpoint).battle,
           [dataset.battle_batch(row[None]) for row in pick(rows.decision_rows)],
           BATTLE_HEADS, Path(f"{stem}_battle.onnx"))  # fmt: skip
