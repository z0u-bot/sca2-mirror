"""Gradient focus: the update mask of the update-mask experiment, focused by the size of the gradient at each state.

The best update mask so far (`upd-mute-r2`: block-local, focus on |α| over slices, matched directional mute, clean
table, 1 label in 2) sets the mask strength at each state from its alignment with e₁. Here the strength comes from
the size of the task gradient arriving at the state, read inside the same backward pass (`RouteSpec.focus_gradient`):
within each labelled context and pulled slice, the state with the largest gradient has the whole mask. Everything
else is the base condition's, so the stored `upd-mute-r2` runs at the same seeds are the comparison.

    MINI_PROFILE=dev bin/mini run docs/m2/grad-focus/experiment.py --app modal   # STAGE = "smoke"
    bin/mini run docs/m2/grad-focus/experiment.py --app modal --keep-stale-done  # STAGE = "smoke", ...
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
SHARE_BASE = "upd-each-mute-r2"
"""The same with the focus slice by slice: the comparison for the share focus, which is normalized slice by slice."""

CONDITIONS: dict[str, dict[str, Any]] = {
    # The base with the gradient focus in place of the |α| focus: same τ schedule (1 → 0.1 by epoch 100), the leader
    # over slices as in the base (a plain backward pass first, for the gradients).
    "grad-mute-r2": um.CONDITIONS[BASE] | {"selects": False, "grad_focus": "slices"},
    # The share of the gradient along e₁ (|g₁| / ‖g_⊥‖) in place of its size, normalized slice by slice inside the
    # one backward pass of the update mask (no extra pass), on batches split by label. The base is the slice-by-slice
    # |α| focus with the matched mute. τ is the base schedule ×10 (10 → 1 by epoch 100): the log of the share
    # spreads about ten times wider than |α|, and on the base checkpoints τ = 1 gives about the |α| focus's share of
    # mask at τ = 0.1.
    "share-each-mute-r2": um.CONDITIONS[SHARE_BASE]
    | {
        "selects": False,
        "grad_focus": True,
        "grad_share": True,
        "tau": 1.0,
        "slice_tau": 1.0,
        "tau_start": 10.0,
        "split_rows": 24,
    },
    # The share base with no focus: the mask at full strength (after the usual ramp) at every position and pulled
    # slice of a labelled context, with the same block-local update, mute, clean table and split batches.
    "flat-mute-r2": {
        k: v for k, v in um.CONDITIONS[SHARE_BASE].items() if k not in ("tau_start", "tau_anneal_end", "abs")
    }
    | {"tau": None, "slice_tau": None, "selects": False, "split_rows": 24},
}
# The flat mask at about the strength the share focus gives each state on average by the end of training (about 0.3).
CONDITIONS["flat-mute-03-r2"] = CONDITIONS["flat-mute-r2"] | {"route_scale": 0.3}
# The flat mask on the curve of the mean strength the share focus gives a state: up to 0.75 by epoch 40, then easing
# to 0.3 by epoch 128 (matched) or to 0.05 (low), and holding there. `mask_anneal` is (start, end, floor as a share of
# the peak), set on the anchor schedule that the mask strength follows; no `hold`, which would keep the floor at 1.
_FLAT_DECAY = {k: v for k, v in CONDITIONS["flat-mute-r2"].items() if k != "hold"} | {"route_scale": 0.75}
CONDITIONS["flat-decay-03-r2"] = _FLAT_DECAY | {"mask_anneal": (40, 128, 0.3 / 0.75)}
CONDITIONS["flat-decay-005-r2"] = _FLAT_DECAY | {"mask_anneal": (40, 128, 0.05 / 0.75)}
# The same easing with a lower peak: up to 0.3 by epoch 40, then to 0.05 by epoch 128.
CONDITIONS["flat-low-005-r2"] = _FLAT_DECAY | {"route_scale": 0.3, "mask_anneal": (40, 128, 0.05 / 0.3)}
# The share focus with its peak strength held at 0.3, in place of 1.
CONDITIONS["share-each-03-r2"] = CONDITIONS["share-each-mute-r2"] | {"route_scale": 0.3}
BASE_OF = {"grad-mute-r2": BASE, "share-each-mute-r2": SHARE_BASE}

STEPS: dict[str, tuple[tuple[str, int], ...]] = {
    "step1": tuple(("grad-mute-r2", s) for s in SEEDS[:2]),
    "share1": tuple(("share-each-mute-r2", s) for s in SEEDS[:2]),
    "flat1": tuple(("flat-mute-r2", s) for s in SEEDS[:2]),
    "flat03": tuple(("flat-mute-03-r2", s) for s in SEEDS[:2]),
    "decay": tuple((c, s) for c in ("flat-decay-03-r2", "flat-decay-005-r2") for s in SEEDS[:2]),
    "low": tuple((c, s) for c in ("flat-low-005-r2", "share-each-03-r2") for s in SEEDS[:2]),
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
    rows = [base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)} for c, s in runs]
    for r in rows:
        if "mask_anneal" in r["condition"]:
            start, end, floor = r["condition"]["mask_anneal"]
            r["anchor"] = r["anchor"] | {"anneal_start": start, "anneal_end": end, "floor": floor}
            r["anti"] = r["anti"] | {"floor": 1.0}  # the mute holds, as under `hold`
    return rows


def _gradient_selection(model, tokens: np.ndarray, condition: dict, tau: float) -> dict:
    """Per pulled slice and position, over *tokens* (one `difference` context per row, one line each): the mean size
    of the task gradient at the state, the mean mask strength the gradient focus of *condition* gives it at *tau*,
    and how often it has the whole mask. The gradient and the gate come from the functions the training step uses.
    """
    import jax.numpy as jnp
    from sca.routing import gradient_gate, state_gradients

    slices = tuple(condition["slices"])
    idx = jnp.asarray(tokens)
    y = jnp.concatenate([idx[:, 1:], jnp.zeros((len(idx), 1), idx.dtype)], axis=1)
    B, T = idx.shape
    g = state_gradients(model, idx, y)[jnp.asarray(slices)]  # (S, B, T, C)
    on_axes = jnp.zeros(g.shape[-1]).at[0].set(1.0) if condition.get("grad_share") else None
    # The last position has no target here (in training it predicts the next line), so no gradient of its own.
    member, t = jnp.ones((B, T, 1)).at[:, -1].set(0.0), jnp.asarray(tau)
    if condition.get("grad_focus") == "slices":
        gate = np.asarray(gradient_gate(g, jnp.ones(g.shape[:-1]), member, t, on_axes))
    else:  # each slice on its own
        gate = np.concatenate([np.asarray(gradient_gate(g[i : i + 1], jnp.ones((1, B, T)), member, t, on_axes))
                               for i in range(len(slices))])  # fmt: skip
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
    out = {"label": label} | _gradient_selection(model, tokens, condition, ms._focus_taus(condition, EPOCHS)[0])
    if kept is not None:
        get(kept, workdir / "along")
        out["along"] = {}
        for epoch in kept_epochs:
            earlier, *_ = load_checkpoint(kept_checkpoint_dir(workdir, epoch))
            tau = ms._focus_taus(condition, epoch)[0]
            out["along"][str(epoch)] = {"tau": tau} | _gradient_selection(earlier, tokens, condition, tau)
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


def publish_base_selection(selection: list[dict], conditions: list[str]) -> dict:
    """The base measurements under `SELECTION_BASE_REF`, keyed `condition:label` by the focus measured."""
    import json

    from mini.store import put, set_ref

    sel = {"runs": {f"{c}:{m['label']}": {k: v for k, v in m.items() if k != "label"} for m, c in zip(selection, conditions, strict=True)}}  # fmt: skip
    set_ref(SELECTION_BASE_REF, put(json.dumps(sel).encode(), name=f"{NAME}-selection-base.json"))
    return {"labels": list(sel["runs"])}


def base_selection_one(label: str, holdout, condition: dict) -> dict:
    """`selection_one` on a base run, found by its label in the update-mask experiment."""
    from mini.store import get_ref

    checkpoint = get_ref(um.CHECKPOINT_REF.format(label=label))
    kept = get_ref(um.KEPT_REF.format(label=label))
    return selection_one(checkpoint, holdout, label, condition, kept, ms.KEEP_EPOCHS)


def base_selection(ctx: Ctx, holdout, conditions: list[str]) -> dict:
    """Where each gradient focus of *conditions* would have put the mask on its base runs (no training)."""
    pairs = [(c, um.label_of(BASE_OF[c], s)) for c in conditions for s in SEEDS]
    sel = ctx.map(
        base_selection_one,
        [lab for _, lab in pairs],
        [holdout] * len(pairs),
        [CONDITIONS[c] for c, _ in pairs],
        role="measure",
    )
    return ctx.run(publish_base_selection, sel, [c for c, _ in pairs], role="prep")


def run(ctx: Ctx, runs: tuple[tuple[str, int], ...], epochs: int = EPOCHS, publishes: bool = True) -> dict:
    """Draw each run's labels, train it to *epochs*, score it, and publish every run so far."""
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    if publishes:
        base_selection(ctx, resolved["holdout"], list(dict.fromkeys(c for c, _ in runs if c in BASE_OF)))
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
    focused = [i for i, r in enumerate(rows) if r["condition"].get("grad_focus")]  # a flat mask has no placement
    selection = ctx.map(
        selection_one,
        [done[i]["checkpoint"] for i in focused],
        [resolved["holdout"]] * len(focused),
        [rows[i]["label"] for i in focused],
        [rows[i]["condition"] for i in focused],
        [done[i].get("kept_checkpoints") for i in focused],
        [tuple(done[i].get("kept_epochs", ())) for i in focused],
        role="measure",
    )
    return ctx.run(publish, rows, row_draws, done, scored, axes, selection, role="prep")


def smoke(ctx: Ctx) -> dict:
    """The gradient focus at one seed for eight epochs, scored but not published."""
    return run(ctx, (("flat-decay-03-r2", SEEDS[0]),), epochs=8, publishes=False)


def upto(step: str) -> tuple[tuple[str, int], ...]:
    names = list(STEPS)
    return tuple(r for name in names[: names.index(step) + 1] for r in STEPS[name])


STAGE = "low"
"""Which entry `main` runs: `smoke`, or a step of `STEPS`."""


def main(ctx: Ctx) -> dict:
    return smoke(ctx) if STAGE == "smoke" else run(ctx, upto(STAGE))


COMPUTE = ms.COMPUTE

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
