"""Writer masks: the update-mask experiment's best condition, with its masks on each block's output projections alone.

The update-mask experiment's best condition (`upd-mute-r2`: the masking scout's |α| focus over slices, with a
directional mute on the unlabelled contexts matched to the flat faint backprop mute) masks the update of every
parameter in the block that writes a slice: its readers as well as its writers. Here the same masks reach only the
writers, the attention and MLP output projections (`RouteSpec.writers_only`); the readers learn from the plain
gradient, as the earlier blocks do. A mask on the writers alone can take its focus from the training forward pass
and may cost about a plain step (see the method-cost experiment), but the readers of each block are then free to
compute the op wherever the gradient leads them.

The runs reuse the scout's training and scoring at the scout's seeds, so the update-mask experiment's runs of
`upd-mute-r2` are the comparison.

    MINI_PROFILE=dev bin/mini run docs/m2/writer-mask/experiment.py --app modal   # STAGE = "smoke"
    bin/mini run docs/m2/writer-mask/experiment.py --app modal --budget 2h        # STAGE = "step6"
    bin/mini status writer-mask
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from mini import Ctx, Experiment


def _load_sibling(name: str, alias: str):
    """A sibling experiment's module, by path and left out of `sys.modules`, as the ex-2.2 experiments do."""
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / name / "experiment.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


um = _load_sibling("update-mask", "writer_mask_um")
ms = um.ms
fl, ex2222 = ms.fl, ms.ex2222

NAME = "writer-mask"
OP_NAMES = ms.OP_NAMES
ANCHORED_OP = ms.ANCHORED_OP
EPOCHS = ms.EPOCHS
SEEDS: tuple[int, ...] = um.SEEDS
"""The scout's seeds, where the update-mask experiment trained its comparison runs."""

BASE = "upd-mute-r2"
"""The update-mask experiment's condition whose masks move onto the writers, and whose runs are the comparison."""

HALF = 0.5
"""The share of the pull mask strength and of the mute weights kept at the lower weights of step 2."""

CONDITIONS: dict[str, dict[str, Any]] = {
    # The update mask and its matched mute, each reaching only the output projections of the block that writes its
    # slice.
    "wr-mute-r2": um.CONDITIONS[BASE] | {"writers_only": True},
}

CHEAP: dict[str, Any] = {k: v for k, v in um.CONDITIONS[BASE].items() if k != "block_local"} | {
    "writer_update": True,
    "split_rows": 24,
}
"""The cheap form (`RouteSpec.writer_update`, batches split by label): the pull mask and the mute act on the writers'
weight gradients, position by position at the projection output, in one backward pass; only the labelled microbatch
runs the focus pass."""
LOW_MUTE = tuple(HALF * w for w in um.MATCHED_MUTE)

CONDITIONS |= {
    # The cheap form at full weights: the control of step 2.
    "wu-mute-r2": CHEAP,
    # Lower weights: half the pull mask strength (at its peak the mask takes away half of the gradient off e₁ that it
    # takes away at full strength) and half the mute weight on every block.
    "wu-mute-half-r2": CHEAP | {"route_scale": HALF, "push": LOW_MUTE},
    # A mask on the readers beside the writer mask: a labelled position updates the input weights of the blocks that
    # read slices 1 to 3 (attention query, key and value; MLP up-projection) only where they read e₁.
    "wu-mute-readers-r2": CHEAP | {"reader_update": True},
    # Between the two: three quarters of the pull mask strength and of the mute weights.
    "wu-mute-3q-r2": CHEAP | {"route_scale": 0.75, "push": tuple(0.75 * w for w in um.MATCHED_MUTE)},
    # The reader mask weighted as the writer mask is: block i takes the pull mask of the slice it reads, scaled by the
    # route strength and the focus, in place of a whole mask at every labelled position.
    "wu-mute-wreaders-r2": CHEAP | {"reader_update": True, "reader_weighted": True},
    "wu-mute-half-wreaders-r2": CHEAP
    | {"route_scale": HALF, "push": LOW_MUTE, "reader_update": True, "reader_weighted": True},
    # The writers masked at the state after their step (`RouteSpec.writer_step`): the MLP writer as in `wr-mute-r2`,
    # the attention writer at the state between the attention and the MLP. Still one backward pass.
    "ws-mute-r2": CHEAP | {"writer_step": True},
    # The weighted reader mask at a quarter and a tenth of the pull mask, with the writers at full weights.
    "wu-mute-wreaders-q-r2": CHEAP | {"reader_update": True, "reader_weighted": True, "reader_scale": 0.25},
    "wu-mute-wreaders-t-r2": CHEAP | {"reader_update": True, "reader_weighted": True, "reader_scale": 0.1},
    "wu-mute-half-readers-r2": CHEAP | {"route_scale": HALF, "push": LOW_MUTE, "reader_update": True},
}

STEPS: dict[str, tuple[tuple[str, int], ...]] = {
    "step1": tuple(("wr-mute-r2", s) for s in SEEDS),
    # Two seeds a condition first; the other two only for conditions that look worth it.
    "step2": tuple(
        (c, s)
        for c in ("wu-mute-r2", "wu-mute-half-r2", "wu-mute-readers-r2", "wu-mute-half-readers-r2")
        for s in SEEDS[:2]
    ),
    # The reader mask broke the task at both weights, so it stops at two seeds; the half weights get the other two,
    # and a step between full and half weights.
    "step3": (*(("wu-mute-half-r2", s) for s in SEEDS[2:]), *(("wu-mute-3q-r2", s) for s in SEEDS[:2])),
    # The reader mask weighted by strength and focus, at full and half weights.
    "step4": tuple((c, s) for c in ("wu-mute-wreaders-r2", "wu-mute-half-wreaders-r2") for s in SEEDS[:2]),
    # The writers masked after their step, at full weights.
    "step5": tuple(("ws-mute-r2", s) for s in SEEDS[:2]),
    # Lighter weighted reader masks.
    "step6": tuple((c, s) for c in ("wu-mute-wreaders-q-r2", "wu-mute-wreaders-t-r2") for s in SEEDS[:2]),
}
"""The runs each step adds, as (condition, seed). A stage runs its step and every step before it."""

BUDGET_USD = 5
"""Per step."""

PREFIX = "reports/m2/writer-mask"
CHECKPOINT_REF = PREFIX + "/checkpoints/{label}"
KEPT_REF = PREFIX + "/kept/{label}"
RESULTS_REF = PREFIX + "/results"
SELECTION_REF = PREFIX + "/selection"
"""Where the focus has its mask on, at the end of training and at each kept epoch (`ms.selection_one`), by label."""


def label_of(condition: str, seed: int, epochs: int = EPOCHS) -> str:
    return f"{NAME}-{condition}-s{seed}" + ("" if epochs == EPOCHS else f"-x{epochs}")


def rows_of(meta, runs: tuple[tuple[str, int], ...], epochs: int) -> list[dict]:
    """One row per (condition, seed) in *runs*: the fixed labels experiment's row at the seed, as the scout builds
    it, with this experiment's condition and label.
    """
    seeds = sorted({s for _, s in runs})
    base = {r["model_seed"]: r for r in fl.rows_of(meta, [(fl.DEFAULT_RATE, s) for s in seeds], None, epochs)}
    return [base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)} for c, s in runs]


def publish(rows: list[dict], draws: list[dict], trained: list[dict], scored: list[dict], axes: list[dict],
            selection: list[dict]) -> dict:  # fmt: skip
    """Every run's checkpoint, trajectory, scores and mask placement, under this experiment's refs."""
    import json

    from mini.store import put, set_ref

    axes_of = {a["label"]: a for a in axes}
    runs = {}
    for r, d, t, s in zip(rows, draws, trained, scored, strict=True):
        set_ref(CHECKPOINT_REF.format(label=r["label"]), t["checkpoint"])
        if "kept_checkpoints" in t:
            set_ref(KEPT_REF.format(label=r["label"]), t["kept_checkpoints"])
        runs[r["label"]] = {
            "kind": r["kind"],
            "condition": r["condition"],
            "model_seed": r["model_seed"],
            "n_labelled": d["n_labelled"],
            "n_anchored": d["n_anchored"],
            "traj": t["traj"],
            "val_loss": t["val_loss"],
            "train_loss": t["train_loss"],
            "score": s,
            "axes": axes_of.get(r["label"]),
        }
    body = {"ops": list(OP_NAMES), "anchored_op": ANCHORED_OP, "base": BASE, "runs": runs}
    set_ref(RESULTS_REF, put(json.dumps(body).encode(), name=f"{NAME}-results.json"))
    sel = {"runs": {m["label"]: {k: v for k, v in m.items() if k != "label"} for m in selection}}
    set_ref(SELECTION_REF, put(json.dumps(sel).encode(), name=f"{NAME}-selection.json"))
    return {"labels": list(runs)}


def run(ctx: Ctx, runs: tuple[tuple[str, int], ...], epochs: int = EPOCHS, publishes: bool = True) -> dict:
    """Draw each run's labels at its rate, train it to *epochs*, score it, and publish every run so far."""
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    rows = rows_of(resolved["meta"], runs, epochs)
    n = len(rows)
    draw_keys = sorted({(r["model_seed"], r["condition"]["rate"]) for r in rows})
    draws = ctx.map(
        fl.draw_labels,
        [resolved["labels"]] * len(draw_keys),
        [s for s, _ in draw_keys],
        [ms.RATES[t] for _, t in draw_keys],
        ["" if t == fl.DEFAULT_RATE else f"-{t}" for _, t in draw_keys],
        role="prep",
    )
    by_key = dict(zip(draw_keys, draws, strict=True))
    row_draws = [by_key[r["model_seed"], r["condition"]["rate"]] for r in rows]
    stride = [
        max(1, round(ms.fc.sps.TRAJ_STRIDE_EPOCHS * ex2222.ex2217.epoch_length_of(resolved["meta"].total_tokens, r["config"])))
        for r in rows
    ]  # fmt: skip
    done = ctx.map(
        ms.train_one,
        [r["config"] for r in rows],
        [r["condition"] for r in rows],
        [r["anchor"] for r in rows],
        [r["anti"] for r in rows],
        [resolved["corpus"]] * n,
        [d["labels"] for d in row_draws],
        [resolved["probes"]] * n,
        [resolved["holdout"]] * n,
        stride,
        [r["label"] for r in rows],
        [r["model_seed"] for r in rows],
        role="train",
    )
    scored = ctx.map(
        ms.score_one,
        [t["checkpoint"] for t in done],
        [r["condition"] for r in rows],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        role="measure",
    )
    if not publishes:
        return {"runs": [{k: s.get(k) for k in ("label", "clean", "null", "edit_e1")} for s in scored]}
    axes = ctx.map(
        ms.fc.rb.axes_one,
        [t["checkpoint"] for t in done],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        [None] * n,
        role="measure",
    )
    selection = ctx.map(
        ms.selection_one,
        [t["checkpoint"] for t in done],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        [r["condition"] for r in rows],
        [t.get("kept_checkpoints") for t in done],
        [tuple(t.get("kept_epochs", ())) for t in done],
        role="measure",
    )
    return ctx.run(publish, rows, row_draws, done, scored, axes, selection, role="prep")


def smoke(ctx: Ctx) -> dict:
    """The writer mask at one seed for eight epochs, scored but not published."""
    return run(ctx, (("wu-mute-half-readers-r2", SEEDS[0]),), epochs=8, publishes=False)


def upto(step: str) -> tuple[tuple[str, int], ...]:
    """The runs of *step* and of every step before it."""
    names = list(STEPS)
    return tuple(r for name in names[: names.index(step) + 1] for r in STEPS[name])


STAGE = "step6"
"""Which entry `main` runs: `smoke`, or a step of `STEPS`."""


def main(ctx: Ctx) -> dict:
    return smoke(ctx) if STAGE == "smoke" else run(ctx, upto(STAGE))


COMPUTE = ms.COMPUTE

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
