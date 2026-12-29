"""Gradient focus: the update mask of the update-mask experiment, focused by the size of the gradient at each state.

The best update mask so far (`upd-mute-r2`: block-local, focus on |α| over slices, matched directional mute, clean
table, 1 label in 2) sets the mask strength at each state from its alignment with e₁. Here the strength comes from
the size of the task gradient arriving at the state, read inside the same backward pass (`RouteSpec.focus_gradient`):
within each labelled context and pulled slice, the state with the largest gradient has the whole mask. Everything
else is the base condition's, so the stored `upd-mute-r2` runs at the same seeds are the comparison.

    MINI_PROFILE=dev bin/mini run docs/m2/grad-focus/experiment.py --app modal   # STAGE = "smoke"
    bin/mini run docs/m2/grad-focus/experiment.py --app modal --keep-stale-done  # STAGE = "step1", ...
    bin/mini status grad-focus
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

import numpy as np

from mini import Ctx, Experiment, get_data_dir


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


um = _load_sibling("update-mask", "grad_focus_um")
ms = um.ms
fl, ex2222, ex2216 = ms.fl, ms.ex2222, ms.ex2216

NAME = "grad-focus"
OP_NAMES = ms.OP_NAMES
ANCHORED_OP = ms.ANCHORED_OP
EPOCHS = ms.EPOCHS
SEEDS = um.SEEDS
BASE = "upd-mute-r2"
"""The update-mask experiment's condition whose focus is swapped, and whose runs are the comparison."""

CONDITIONS: dict[str, dict[str, Any]] = {
    # The base with the gradient focus in place of the |α| focus: same τ schedule (1 → 0.1 by epoch 100), the leader
    # over slices as in the base (a plain backward pass first, for the gradients).
    "grad-mute-r2": um.CONDITIONS[BASE] | {"selects": False, "grad_focus": "slices"},
}

STEPS: dict[str, tuple[tuple[str, int], ...]] = {
    "step1": tuple(("grad-mute-r2", s) for s in SEEDS[:2]),
    "step2": tuple(("grad-mute-r2", s) for s in SEEDS[2:]),
}

PREFIX = "reports/m2/grad-focus"
CHECKPOINT_REF = PREFIX + "/checkpoints/{label}"
KEPT_REF = PREFIX + "/kept/{label}"
RESULTS_REF = PREFIX + "/results"
SELECTION_REF = PREFIX + "/selection"
"""Where the focus has its mask on, and the gradient size, by slice and position, at each kept epoch and the end."""
SELECTION_BASE_REF = PREFIX + "/selection-base"
"""The same measurement on the base runs' checkpoints: where the gradient focus would have put the mask."""


def label_of(condition: str, seed: int, epochs: int = EPOCHS) -> str:
    return f"{NAME}-{condition}-s{seed}" + ("" if epochs == EPOCHS else f"-x{epochs}")


def rows_of(meta, runs: tuple[tuple[str, int], ...], epochs: int) -> list[dict]:
    seeds = sorted({s for _, s in runs})
    base = {r["model_seed"]: r for r in fl.rows_of(meta, [(fl.DEFAULT_RATE, s) for s in seeds], None, epochs)}
    return [base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)} for c, s in runs]


def _gradient_selection(model, tokens: np.ndarray, slices: tuple[int, ...], tau: float) -> dict:
    """Per pulled slice and position, over *tokens* (one `difference` context per row, one line each): the mean size
    of the task gradient at the state, the mean mask strength the gradient focus over slices gives it at *tau*, and
    how often it has the whole mask. The gradient and the gate come from the functions the training step uses.
    """
    import jax.numpy as jnp
    from sca.routing import gradient_gate, state_gradients

    idx = jnp.asarray(tokens)
    y = jnp.concatenate([idx[:, 1:], jnp.zeros((len(idx), 1), idx.dtype)], axis=1)
    B, T = idx.shape
    g = state_gradients(model, idx, y)[jnp.asarray(slices)]  # (S, B, T, C)
    gate = np.asarray(gradient_gate(g, jnp.ones(g.shape[:-1]), jnp.ones((B, T, 1)), jnp.asarray(tau)))
    size = np.asarray(jnp.linalg.norm(g, axis=-1)) * B  # per context, not averaged over the batch
    return {
        "slices": list(slices),
        "size": size.mean(axis=1).tolist(),
        "gate": gate.mean(axis=1).tolist(),
        "top": (gate > 1.0 - 1e-4).mean(axis=1).tolist(),
    }


N_SELECTION = 500
"""Held-out `difference` contexts the selection reads."""


def selection_one(checkpoint, holdout, label: str, condition: dict, kept=None, kept_epochs: tuple[int, ...] = ()) -> dict:  # fmt: skip
    """`_gradient_selection` at the end of training and, under `along`, at each kept epoch, each at the τ the focus
    had then.
    """
    from mini.store import get
    from sca.compute.model import load_checkpoint
    from sca.compute.training import kept_checkpoint_dir

    workdir = get_data_dir() / NAME / "selection" / label
    model, *_ = ex2216._load_run(checkpoint, workdir)
    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), ms.K)
    tokens = ho.tokens[ho.op_ids == OP_NAMES.index(ANCHORED_OP)][:N_SELECTION]
    slices = tuple(condition["slices"])
    out = {"label": label} | _gradient_selection(model, tokens, slices, ms._focus_taus(condition, EPOCHS)[0])
    if kept is not None:
        get(kept, workdir / "along")
        out["along"] = {}
        for epoch in kept_epochs:
            earlier, *_ = load_checkpoint(kept_checkpoint_dir(workdir, epoch))
            tau = ms._focus_taus(condition, epoch)[0]
            out["along"][str(epoch)] = {"tau": tau} | _gradient_selection(earlier, tokens, slices, tau)
    return out


def publish(rows, draws, trained, scored, axes, selection) -> dict:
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


def publish_base_selection(selection: list[dict]) -> dict:
    import json

    from mini.store import put, set_ref

    sel = {"runs": {m["label"]: {k: v for k, v in m.items() if k != "label"} for m in selection}}
    set_ref(SELECTION_BASE_REF, put(json.dumps(sel).encode(), name=f"{NAME}-selection-base.json"))
    return {"labels": list(sel["runs"])}


def base_selection_one(label: str, holdout, condition: dict) -> dict:
    """`selection_one` on a base run, found by its label in the update-mask experiment."""
    from mini.store import get_ref

    checkpoint = get_ref(um.CHECKPOINT_REF.format(label=label))
    kept = get_ref(um.KEPT_REF.format(label=label))
    return selection_one(checkpoint, holdout, label, condition, kept, ms.KEEP_EPOCHS)


def base_selection(ctx: Ctx, holdout) -> dict:
    """Where the gradient focus would have put the mask on the base runs (no training)."""
    labels = [um.label_of(BASE, s) for s in SEEDS]
    cond = CONDITIONS["grad-mute-r2"]
    sel = ctx.map(base_selection_one, labels, [holdout] * len(labels), [cond] * len(labels), role="measure")
    return ctx.run(publish_base_selection, sel, role="prep")


def run(ctx: Ctx, runs: tuple[tuple[str, int], ...], epochs: int = EPOCHS, publishes: bool = True) -> dict:
    """Draw each run's labels, train it to *epochs*, score it, and publish every run so far."""
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    if publishes:
        base_selection(ctx, resolved["holdout"])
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
        selection_one,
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
    """The gradient focus at one seed for eight epochs, scored but not published."""
    return run(ctx, (("grad-mute-r2", SEEDS[0]),), epochs=8, publishes=False)


def upto(step: str) -> tuple[tuple[str, int], ...]:
    names = list(STEPS)
    return tuple(r for name in names[: names.index(step) + 1] for r in STEPS[name])


STAGE = "step1"
"""Which entry `main` runs: `smoke`, or a step of `STEPS`."""


def main(ctx: Ctx) -> dict:
    return smoke(ctx) if STAGE == "smoke" else run(ctx, upto(STAGE))


COMPUTE = ms.COMPUTE

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
