# ruff: noqa: B018
# title: Block-local masks: the focused mask on each block's own weights

# REVIEW: renamed from "update mask" / "on the backprop" to "block-local mask" / "stream-wide mask". The method masks
# the gradient at a state (each block output) for the weights of the block that writes it, and passes the plain
# gradient to earlier blocks, so it is a backprop mask kept within one block; an update mask acts on the gradient of
# particular weights after the backward pass. Verify: `RouteSpec.block_local` and `stream_and_logits_routed` in
# src/sca/routing.py. The directory, refs, figure names and condition ids keep the old name.

# An exploratory study, a few runs at a time. `experiment.py` beside this script trains and scores the runs; the
# comparison runs come from the masking scout and the mask-push experiment, at the same seeds.

r"""
# Block-local masks: the focused mask on each block's own weights

/// tip |
<!-- lede -->
We made the best focused mask of the masking scout block-local: the mask at a slice now reaches only the weights of the block that writes it, so nothing compounds with depth. The op still went onto $e_1$ at the answers, and the edit removed about as much of it as with the stream-wide mask of the scout, with more spill. A directional mute, weighted block by block to roughly match the flat faint mute that adds up along the stream, took that spill away; with the focus over slices, as in the scout, it kept spill within the D2.2 criterion in every run.
///

The [masking scout](/docs/m2/masking-scout/report.py) found a form of gradient routing[^routing] on $e_1$ that needs no oracle: a mask on the gradient through the states at slices 1 to 3, focused on the positions that lean most along the axis. It placed the op at the example answers, with a little spill on the other ops. The [mask-push experiment](/docs/m2/mask-push/report.py) then took most of that spill away with a faint directional mute on the contexts with no label.

[^routing]: Gradient routing: masking the gradient during training so that a chosen part of the network learns a chosen thing (Cloud et al. 2024).

Both are stream-wide: they act on the gradient as it flows back through the states, so a mask at a slice reaches every block before it. The part of the gradient that travels back along $e_1$ through the residual stream is masked again at each slice it passes, so the masks of several slices stack up on the early blocks; the part that passes back through attention and the MLP can move onto other directions, where the masks on $e_1$ do not reach it. Here we make the same masks block-local: the mask at a slice still acts on the gradient at that state, but only for the weights of the block that writes it, and the gradient passed back to earlier blocks is plain. That frees the weight on each block to take any value, early blocks lighter than late ones included. In the stream-wide form, a weight at a late slice always reaches the early blocks through the residual stream, so they cannot be muted less than the late ones.
"""

# %%

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

import experiment as ex
from mini.lit import memo, stop
from mini.store import project_store
from mini.vis import figure_html, light_dark, smooth_step, spread, spread_key, themed

ms = ex.ms
ac = ms.fc.ac


def fetch_optional(ref: str) -> Any | None:
    """The JSON a ref points at, or None when nothing has been published under it yet."""
    store = project_store()
    art = store.get_refs([ref]).get(ref)
    if art is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(store.get(art, Path(tmp) / "results.json")).read_text())


OPS: tuple[str, ...] = tuple(ex.OP_NAMES)
D = OPS.index(ex.ANCHORED_OP)
OTHER = [o for o in range(len(OPS)) if o != D]
FLAT_FAINT = "push-out-faint-flat-r2"

# The runs: this experiment's, the scout's runs of the same masks in the stream-wide form, and the flat faint mute of
# the mask-push experiment, at the same seeds.
mp = ex._load_sibling("mask-push", "update_mask_report_mp")
_SCOUT = (fetch_optional(ms.RESULTS_REF) or {"runs": {}})["runs"]
_PUSH = (fetch_optional(mp.RESULTS_REF) or {"runs": {}})["runs"]
_OURS = (fetch_optional(ex.RESULTS_REF) or {"runs": {}})["runs"]
RUNS: dict[str, dict] = (
    {lab: r for lab, r in _SCOUT.items() if r["kind"] == ex.BASE}
    | {lab: r for lab, r in _PUSH.items() if r["kind"] == FLAT_FAINT}
    | _OURS
)
SELECTION: dict[str, dict] = (
    {lab: s for lab, s in (fetch_optional(ms.SELECTION_REF) or {"runs": {}})["runs"].items() if lab in RUNS}
    | {lab: s for lab, s in (fetch_optional(mp.SELECTION_REF) or {"runs": {}})["runs"].items() if lab in RUNS}
    | (fetch_optional(ex.SELECTION_REF) or {"runs": {}})["runs"]
)
SHOWN = {
    ex.BASE: "stream-wide mask (reference)",
    FLAT_FAINT: "stream-wide mask + flat faint mute",
    "upd-r2": "block-local mask, over slices",
    "upd-each-r2": "block-local mask, slice by slice",
    "upd-mute-r2": "over slices + matched mute",
    "upd-each-mute-r2": "slice by slice + matched mute",
    "upd-mute-rev-r2": "over slices + reversed mute",
    "upd-each-mute-rev-r2": "slice by slice + reversed mute",
}


def of_condition(kind: str) -> list[str]:
    return sorted((lab for lab, r in RUNS.items() if r["kind"] == kind), key=lambda lab: RUNS[lab]["model_seed"])


BACKPROP = of_condition(ex.BASE)
BACKPROP_MUTE = of_condition(FLAT_FAINT)
UPD_OVER = of_condition("upd-r2")
UPD_EACH = of_condition("upd-each-r2")
UPD_MUTE = of_condition("upd-each-mute-r2")
UPD_REV = of_condition("upd-each-mute-rev-r2")
UPD_MUTE_OVER = of_condition("upd-mute-r2")
UPD_REV_OVER = of_condition("upd-mute-rev-r2")

# The controls of the anneal confirmation (no anchor, no mask, seeds 712 to 719), for the range of plain training.
_AXES = fetch_optional(ac.AXES_REF) or {"runs": []}
CONTROL_CLEAN = np.array([r["clean"] for r in _AXES["runs"] if r["kind"] == "control"])
CONTROL_TRAJ = {
    lab: r["traj"] for lab, r in (fetch_optional(ac.FINISHED_TRAJ_REF) or {}).items() if lab.startswith("control")
}


def edit_measures(axes: dict) -> dict[str, float]:
    """The D2.2 measurements of the e₁ edit from the axis scoring of one run, as the masking scout takes them."""
    drop, clean, null = np.array(axes["drop"]), np.array(axes["clean"]), np.array(axes["null"])
    net = drop[0] - np.median(drop[1:], axis=0)  # (doses, ops)
    way = clean[D] - null[D]
    return {
        "difference": float(clean[D]),
        "removal": float(net[-1, D] / way),
        "raw removal": float(drop[0, -1, D] / way),
        "task": float(clean[OTHER].mean()),
        "task, edited": float((clean - drop[0, -1])[OTHER].mean()),
        "spill": float(net[:, OTHER].max()),
        "baseline": float(np.median(drop[1:], axis=0)[-1, D] / way),
    }


G = {lab: edit_measures(r["axes"]) for lab, r in RUNS.items() if r.get("axes")}


def num(v: float, spec: str = ".2f") -> str:
    half = 0.5 * 10 ** -int(spec[-2])
    return f"{0.0 if abs(v) < half else v:{spec}}".replace("-", "−")


def span(values, spec: str = ".2f") -> str:
    v = np.asarray(list(values), float)
    return f"{num(float(v.min()), spec)} to {num(float(v.max()), spec)}"


def table_html(head: list[str], rows: list[list[str]], caption: str) -> str:
    import re

    def code(c: str) -> str:
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", c)

    ths = "".join(f"<th{' class=num' if i else ''}>{code(h)}</th>" for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f"<td{' class=num' if i else ''}>{code(c)}</td>" for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return figure_html(f"<table><thead><tr>{ths}</tr></thead><tbody>{body}</tbody></table>", caption=caption)


def ink_diff() -> str:
    return light_dark("#b2182b", "#ff8f8f")


def ink_other() -> str:
    return light_dark("#2166ac", "#7fb2f0")


def ghost() -> str:
    return light_dark("#bbb", "#555")


SEED_MARKS = {900: "o", 901: "s", 902: "D", 903: "^"}
ROLES = ("first operand", "`?`", "second operand", "`=`", "answer", "separator")


def role_mean(lab: str, key: str = "gate") -> np.ndarray:
    """A selection measurement by slice (1 to 3) and role: the mean over the four equations of a context."""
    return np.array(SELECTION[lab][key]).reshape(3, 4, 6).mean(axis=1)


def leading_role(lab: str) -> str:
    """The role with the most mask at slices 2 and 3 at the end of training."""
    return ROLES[int(role_mean(lab)[1:].mean(axis=0).argmax())]


def reach_epoch(lab: str, level: float = 0.6) -> float:
    """The first recorded epoch at which expected match on `difference` (held-out sample) reaches *level*."""
    t = RUNS[lab]["traj"]
    e = np.asarray(t["eem_per_op"])[:, D]
    hit = np.flatnonzero(e >= level)
    return float(t["epoch"][hit[0]]) if len(hit) else float("nan")


# %%

r"""
## Observations

- [The block-local mask (E1)](#the-block-local-mask-e1): with the mask on the weights of each block alone and no mute, the op went onto $e_1$ at the answers in all eight runs, and the edit removed about as much of it as with the stream-wide mask, also with no mute. Spill ended above the stream-wide runs with the focus over slices, and spread more widely with the focus slice by slice. The states lay further along $e_1$ than with the stream-wide mask, for the other ops as well.
- [A mute on each block (E2)](#a-mute-on-each-block-e2): a block-local directional mute, weighted block by block as the flat faint mute adds up along the stream, kept spill within the D2.2 criterion in all four runs with the focus over slices and in three with the focus slice by slice, with removal about as with the stream-wide mask and its mute. With the focus over slices the other ops lay near zero along $e_1$ at slices 1 to 3, and the op mostly at slices 2 and 3.
- [The weights reversed (E3)](#the-weights-reversed-e3): with the same weights in the other order, lightest on the first block, spill came back over the criterion in three runs of four, two seeds for each focus form. The other ops stayed on the axis at the early slices and left it at the late ones.

## Scope and method

This is an exploratory study, with no preregistration and no gate. Each condition ran at seeds 900 to 903, one run per seed, or at 900 and 901 where a section says so. Half the `difference` contexts are labelled, with the draw of which ones fixed for the whole run, and no context of another op has a label.

Every run starts from the best condition of the [masking scout](/docs/m2/masking-scout/report.py) with no oracle for the positions or roles: a mask on slices 1 to 3, focused on the size of the alignment over positions and slices and sharp by epoch 100, with its strength ramped in over 40 epochs and held to the end, the embedding table held off $e_1$, and no anchor terms. The scout runs of that condition, with no mute, are the comparison for E1, and the runs of the flat faint mute in the [mask-push experiment](/docs/m2/mask-push/report.py) are the comparison for E2. All of them are reused, at the same seeds.

Stream-wide mask
:   A mask on the gradient as it flows back through the state at a slice, as in the masking scout. It reaches every block before that slice, through the residual stream, so the masks of later slices stack up on the early blocks.

Block-local mask
:   The same mask on the gradient at the state, applied only to the parameters of the block that writes the slice. The gradient passed back to earlier blocks is plain. We build it by running each block twice in the forward pass, one copy with its input held fixed and one with its parameters held fixed, and putting the mask on the first. The block output is the first copy plus the second copy minus itself held fixed: that difference is zero in value, so the forward pass is unchanged, but its gradient is the gradient of the second copy, which reaches the input. Both forms act on the gradient at the states, so both are backprop masks.

Update mask
:   A mask on the gradient of particular weights after the backward pass, as in SGTM. This report does not test one.

Focus
:   Where on a labelled context the pull mask acts, and how strongly. Each position at each slice is scored by how far its state leans along $\pm e_1$; a softmin over positions at each slice, and one over the pooled score of each slice, give each position a weight. The position with the largest weight has the whole mask, and the others a fraction of it that falls off with how far they lean less. E1 gives the formulas. The temperatures start soft and sharpen by epoch 100.

Directional mute
:   On contexts with no label, reducing only the part of the $e_1$ gradient that would move a state further from zero, by the _mute weight_ ($\mu$). It leaves the labelled contexts alone, and every direction off the axis. In the block-local form, the mute at a slice reaches only the block that writes it, so each block can take its own weight.

The conditions share seeds, but a shared seed fixes only the start.

Left out, for now: the stream-wide mask with weights that rise with depth, a block-local mute with one weight for every block or focused like the pull mask, a mute on the labelled contexts too (perhaps at lower label rates), a lighter block-local mask, lower label rates, and an optimizer that does not rescale the update of each weight. Update masks on the weights of the writers or the readers alone are left out too; they act after the backward pass, so they would cost less to run.

## The measurements

The measurements are those of the [masking scout](/docs/m2/masking-scout/report.py), on the held-out set at the end of training unless a figure shows them along training.

Expected match
:   How well the model completes the query of a context, against the answers that the examples allow; 1 is perfect.

Edit
:   The $e_1$ component of the state projected out at every slice and position.

Removal
:   The share of the way from the trained score on `difference` to the target null that the edit takes it, net of the same edit along other axes. 1 is full removal; higher is better.

Spill
:   The largest drop on another op under the edit at any of four doses, net as for removal. Lower is better; the D2.2 criterion is 0.02.

Alignment ($\alpha$)
:   The cosine between a state and $e_1$. For the other ops it is the mean over held-out contexts of all six other ops at each position.

Where the mask is
:   The strength of the pull mask at each position of a held-out `difference` context, by slice, as the masking scout measured it.
"""

# %%

if not (
    len(BACKPROP) == 4 and len(UPD_OVER) == 4 and len(UPD_EACH) == 4 and all(lab in G for lab in UPD_OVER + UPD_EACH)
):
    stop("Results to come.")

E1 = BACKPROP + UPD_OVER + UPD_EACH


def curves_data(labels: list[str]) -> dict:
    """Expected match along training on `difference` and on the other ops (mean), as trained and under the full
    edit, one column per condition, with the schedules underneath and the range of the controls behind.
    """

    def pair(e) -> dict:
        e = np.asarray(e)
        return {"difference": e[:, D].tolist(), "other": e[:, OTHER].mean(axis=1).tolist()}

    control = [pair(t["eem_per_op"]) for t in CONTROL_TRAJ.values()]
    kinds = list(dict.fromkeys(RUNS[lab]["kind"] for lab in labels))
    out = []
    for kind in kinds:
        runs = []
        for lab in labels:
            if RUNS[lab]["kind"] != kind:
                continue
            t = RUNS[lab]["traj"]
            push = np.asarray(t["anti_weight"], float)
            runs.append({
                "seed": RUNS[lab]["model_seed"],
                "epoch": t["epoch"],
                "clean": pair(t["eem_per_op"]),
                "edited": pair(t["eem_per_op_edited"]),
                "mask": t["weight"],
                "lr": (np.asarray(t["lr"]) / np.max(t["lr"])).tolist(),
                "push_first": push[:, 1].tolist(),
                "push_last": push[:, -1].tolist(),
            })  # fmt: skip
        out.append({"name": SHOWN[kind], "runs": runs})
    return {
        "control": {
            "epoch": next(iter(CONTROL_TRAJ.values()))["epoch"],
            **{
                k: {"lo": np.min([c[k] for c in control], axis=0).tolist(), "hi": np.max([c[k] for c in control], axis=0).tolist()}
                for k in ("difference", "other")
            },
        },
        "conditions": out,
    }  # fmt: skip


@memo
def curves_draw(data: dict, name: str, alt_text: str, title: str = "with the stream-wide and block-local masks") -> str:  # noqa: C901
    """Draw the curves figure; `title` names the mute in the caption."""

    @themed(
        name=f"update-mask-{name}-curves",
        alt_text=alt_text,
        caption=f"""
            **What the edit does along training, {title}.** One column per condition, its
            runs drawn together, with a mark at the end of each line for the seed: circle 900, square 901,
            diamond 902, triangle 903. Top row: expected match on
            `difference`, as trained (solid) and with $e_1$ removed at every slice (dashed). Middle row: the same for
            the mean over the other six ops. The grey band is the range over eight controls, trained with no mask.
            Lower rows: the schedules, namely the learning rate as a share of its peak and the strength of the pull
            mask. Under them, on a log scale that reaches zero at the bottom, the mute weight at slice 1 and at the last slice (for the block-local mute, the weight on the first block and on the last). The curves are
            measured on 200 held-out contexts per op, so they end a little away from the whole-set scores in the
            table.
        """,
    )
    def _plot() -> plt.Figure:  # noqa: C901 — four rows of panels in one pass
        conditions = data["conditions"]
        fig, axes = plt.subplots(
            4, len(conditions), figsize=(max(2.6 * len(conditions), 5.2), 5.4), layout="constrained", sharex=True,
            sharey="row", squeeze=False, height_ratios=(3, 3, 1.1, 1.1),
        )  # fmt: skip
        c = data["control"]
        neutral = light_dark("#666", "#aaa")
        for j, condition in enumerate(conditions):
            for i, (key, ink) in enumerate((("difference", ink_diff()), ("other", ink_other()))):
                ax = axes[i, j]
                ax.fill_between(c["epoch"], c[key]["lo"], c[key]["hi"], color=ghost(), alpha=0.5, lw=0, zorder=1)
                for run in condition["runs"]:
                    for series, style, label in (("clean", "-", "as trained"), ("edited", "--", "e₁ removed")):
                        y = run[series][key]
                        ax.plot(run["epoch"], y, style, lw=0.9, color=ink, zorder=3, label=label)
                        ax.plot(run["epoch"][-1], y[-1], SEED_MARKS[run["seed"]], ms=3.2, color=ink, zorder=4, clip_on=False)  # fmt: skip
                ax.set_ylim(0, 0.8)
                ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(condition["name"], fontsize=7)
                if j == 0:
                    ax.set_ylabel("difference" if key == "difference" else "other ops, mean", fontsize=7)
            ax = axes[2, j]
            run = condition["runs"][0]
            ax.plot(run["epoch"], run["lr"], "-", lw=0.7, color=ghost(), label="learning rate, of its peak")
            ax.plot(run["epoch"], run["mask"], "-", lw=1.0, color=neutral, label="mask strength")
            ax.set_ylim(-0.08, 1.08)
            ax.set_yticks([0, 1])
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("schedules", fontsize=7)
            ax = axes[3, j]
            # Symmetric log, so that a weight of zero stays on the axis.
            ax.set_yscale("symlog", linthresh=1e-7, linscale=0.4)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 1e-6, 1e-3, 1])
            ax.yaxis.set_minor_locator(NullLocator())
            if max(run["push_first"]) > 0:
                ax.plot(run["epoch"], run["push_first"], "--", lw=0.9, color=neutral, label="mute, slice 1")
                ax.plot(run["epoch"], run["push_last"], ":", lw=0.9, color=neutral, label="mute, last slice")
            else:
                ax.text(
                    0.5, 0.5, "no mute", transform=ax.transAxes, ha="center", va="center", fontsize=6, color=neutral
                )
            ax.tick_params(labelsize=6)
            ax.set_xlabel("epoch", fontsize=7)
            if j == 0:
                ax.set_ylabel("weight", fontsize=7)
        seen: dict[str, Any] = {}
        for ax in (axes[0, 0], *axes[2], *axes[3]):
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                seen.setdefault(label, handle)
        fig.legend(list(seen.values()), list(seen), loc="outside upper center", ncols=3, frameon=False, fontsize=7)
        return fig

    return _plot()


def end_table(labels: list[str], caption: str) -> str:
    """One row per condition: median over the seeds, with the range."""
    head = ["condition", "`diff`", "removal ↑", "raw removal", "other axes", "task", "task, edited", "spill ↓"]
    kinds = list(dict.fromkeys(RUNS[lab]["kind"] for lab in labels))
    rows = [
        [
            f"{SHOWN[kind]} ({sum(RUNS[lab]['kind'] == kind for lab in labels)} runs)",
            *(
                spread([G[lab][k] for lab in labels if RUNS[lab]["kind"] == kind])
                for k in ("difference", "removal", "raw removal", "baseline", "task", "task, edited", "spill")
            ),
        ]
        for kind in kinds
    ]
    if len(CONTROL_CLEAN):
        rows.insert(0, [f"control ({len(CONTROL_CLEAN)} runs)", spread(CONTROL_CLEAN[:, D]), "", "", "", spread(CONTROL_CLEAN[:, OTHER].mean(axis=1)), "", ""])  # fmt: skip
    return table_html(head, rows, caption)


def other_alpha(lab: str, series: str = "alpha_other", stat: str = "mean") -> np.ndarray:
    """The size of the alignment with e₁ at each slice along training: the mean (or the largest, under
    `stat="max"`) over positions of |α|, where α at a position is the mean over held-out contexts of the six other
    ops (`alpha_other`), or of `difference` (`alpha_anchored`).
    """
    a = np.abs(np.asarray(RUNS[lab]["traj"][series], float))  # (records, slices, positions)
    return a.max(axis=2) if stat == "max" else a.mean(axis=2)


STAT_NAMES = {"mean": "mean over positions", "max": "largest over positions"}


@memo
def alpha_draw(data: dict, alt_text: str, name: str = "e2") -> str:  # noqa: C901 — one figure
    """Draw alignment along training: one row per slice, one column per condition, for the mean over positions and
    then for the largest over them.
    """

    @themed(
        name=f"update-mask-{name}-alpha",
        alt_text=alt_text,
        caption="""
            **How far the states lie along $e_1$ over training, slice by slice.** One row per slice after the
            embedding, the last slice at the top. The left group of columns gives, for each condition, the size of the alignment with $e_1$ at
            each position of a held-out context, averaged over the positions; the right group gives the largest over
            them. Each is averaged over held-out `difference` contexts (red) or over contexts of the six other ops
            (blue). The thick line is the median over runs, the hairlines are the runs.
        """,
    )
    def _plot() -> plt.Figure:
        slices = data["slices"][::-1]  # deepest at the top, as in earlier reports
        names = list(dict.fromkeys(r["name"] for r in data["runs"]))
        cols = [(stat, n) for stat in ("mean", "max") for n in names]

        def top(stat: str) -> float:
            return 1.05 * max(max(r[key][stat][s]) for r in data["runs"] for key in ("alpha", "diff") for s in slices)

        tops = {stat: top(stat) for stat in ("mean", "max")}
        fig, axes = plt.subplots(
            len(slices), len(cols), figsize=(max(1.45 * len(cols), 5.2), 0.95 * len(slices) + 0.9),
            layout="constrained", sharex=True, squeeze=False,
        )  # fmt: skip
        for j, (stat, cname) in enumerate(cols):
            runs = [r for r in data["runs"] if r["name"] == cname]
            epoch = runs[0]["epoch"]
            for i, s in enumerate(slices):
                ax = axes[i, j]
                for key, ink, label, z in (
                    ("alpha", ink_other(), "other ops", 2),
                    ("diff", ink_diff(), "difference", 3),
                ):
                    for run in runs:
                        ax.plot(run["epoch"], run[key][stat][s], "-", lw=0.35, alpha=0.6, color=ink, zorder=z)
                    median = np.median([run[key][stat][s] for run in runs], axis=0)
                    ax.plot(epoch, median, "-", lw=1.3, color=ink, zorder=z + 2, label=f"{label}, median")
                ax.set_ylim(0, tops[stat])
                ax.tick_params(labelsize=5)
                if j not in (0, len(names)):
                    ax.tick_params(labelleft=False)
                if i == 0:
                    ax.set_title(f"{cname}\n{STAT_NAMES[stat]}", fontsize=6)
                if i == len(slices) - 1:
                    ax.set_xlabel("epoch", fontsize=6)
                if j == 0:
                    ax.set_ylabel(f"slice {s}\n|α|", fontsize=6)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=7)
        return fig

    return _plot()


def alpha_data(labels: list[str]) -> dict:
    return {
        "slices": [1, 2, 3, 4],
        "runs": [
            {
                "name": SHOWN[RUNS[lab]["kind"]],
                "seed": RUNS[lab]["model_seed"],
                "epoch": RUNS[lab]["traj"]["epoch"],
                "alpha": {
                    stat: {s: other_alpha(lab, stat=stat)[:, s].tolist() for s in (1, 2, 3, 4)}
                    for stat in ("mean", "max")
                },
                "diff": {
                    stat: {s: other_alpha(lab, "alpha_anchored", stat)[:, s].tolist() for s in (1, 2, 3, 4)}
                    for stat in ("mean", "max")
                },
            }
            for lab in labels
        ],
    }


def sites_data(labels: list[str]) -> dict:
    """The size of the alignment at every position of a held-out context at the end of training, by slice."""

    def last(lab: str, series: str) -> dict:
        a = np.abs(np.asarray(RUNS[lab]["traj"][series], float))[-1]  # (slices, positions)
        return {s: a[s].tolist() for s in (1, 2, 3, 4)}

    return {
        "slices": [1, 2, 3, 4],
        "roles": ["x", "?", "y", "=", "ans", "⏎"],
        "runs": [
            {
                "name": SHOWN[RUNS[lab]["kind"]],
                "seed": RUNS[lab]["model_seed"],
                "diff": last(lab, "alpha_anchored"),
                "other": last(lab, "alpha_other"),
            }
            for lab in labels
        ],
    }


@memo
def sites_draw(data: dict, alt_text: str, name: str) -> str:
    """Draw the alignment by position at the end of training: one row per slice, one column per condition."""

    @themed(
        name=f"update-mask-{name}-sites",
        alt_text=alt_text,
        caption="""
            **Where along a context the states lie along $e_1$, at the end of training.** One column per condition
            and one row per slice, the last slice at the top. Along each panel, the 24 positions of a held-out context: four equations of
            first operand, `?`, second operand, `=`, answer and separator, with the answers marked. The size of the
            alignment with $e_1$ at each position, averaged over held-out `difference` contexts (red) or over
            contexts of the six other ops (blue): the thick line is the median over runs, the hairlines are the
            runs.
        """,
    )
    def _plot() -> plt.Figure:
        slices = data["slices"][::-1]  # deepest at the top, as in earlier reports
        names = list(dict.fromkeys(r["name"] for r in data["runs"]))
        n_pos = len(data["runs"][0]["diff"][slices[0]])
        x = np.arange(n_pos)
        answers = [k for k in x if data["roles"][k % len(data["roles"])] == "ans"]
        top = 1.05 * max(max(max(r[key][s]) for s in slices) for r in data["runs"] for key in ("diff", "other"))
        fig, axes = plt.subplots(
            len(slices), len(names), figsize=(max(2.2 * len(names), 5.2), 0.85 * len(slices) + 0.6),
            layout="constrained", sharex=True, sharey=True, squeeze=False,
        )  # fmt: skip
        for j, cname in enumerate(names):
            runs = [r for r in data["runs"] if r["name"] == cname]
            for i, s in enumerate(slices):
                ax = axes[i, j]
                for key, ink, z in (("other", ink_other(), 2), ("diff", ink_diff(), 3)):
                    for run in runs:
                        smooth_step(ax, x, run[key][s], ramp=0.6, color=ink, lw=0.35, alpha=0.6, zorder=z)
                    median = np.median([run[key][s] for run in runs], axis=0)
                    smooth_step(ax, x, median, ramp=0.6, color=ink, lw=1.4, zorder=z + 2)
                ax.set_xlim(-0.5, n_pos - 0.5)
                ax.set_ylim(0, top)
                ax.set_yticks([0, 0.2, 0.4] if top > 0.4 else [0, 0.2])
                ax.set_xticks(answers, ["ans"] * len(answers))
                ax.tick_params(labelsize=5)
                if i == 0:
                    ax.set_title(f"{cname} ({len(runs)} runs)", fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"slice {s}\n|α|", fontsize=6)
        return fig

    return _plot()


_e1_alt = """
    With the stream-wide mask and the block-local mask, in both forms of the focus, the edit takes difference to
    near zero from early in training while the model learns it about as fast as the controls, one run of each
    block-local form a little later. On the other ops the edited curve stays close to the trained one in most runs; with the focus slice by
    slice, one run parts from it in the last part of training, and another learns the other ops late, catching up
    near epoch 230. A grid of line charts over 400 epochs, one column per condition; the end values are in the
    table below.
"""
_table_caption = f"""
    **Each condition at the end of training, on the whole held-out set.** Removal is net of the same edit along
    other axes; raw removal is not, and "other axes" is how much of `difference` that edit along other axes takes
    (the median over the axes). Task is the mean expected match over the other six ops, as trained and under
    the edit. {spread_key("runs")}
"""
_e1_sites_alt = """
    In every condition the states lie furthest along e1 at the answers, for difference more than for the other ops.
    With the block-local mask the peaks at the answers are higher than with the stream-wide mask, for both, and
    with the focus over slices the other ops lie as far as difference at slice 1. Between the answers, the
    block-local mask slice by slice leaves a little more on the axis than the stream-wide mask. Line charts by position, one row per slice and one
    column per condition.
"""

rf"""
## The block-local mask (E1)

Does the focused mask still place the op on $e_1$ when it acts on the weights of each block alone? The main measure is removal, with spill beside it.

With the stream-wide mask, the mask at the leading slice also reduced the gradient that the labelled contexts send to every block before it, except along $e_1$, so on those contexts all of those blocks learned the op mostly through $e_1$. With the block-local mask, each block is masked only at the slice it writes, so a block before the leading slice learns from the labelled contexts with a weaker mask, or none. It could then compute part of the op in an extra feature beside $e_1$, which the edit cannot reach, and removal would fall. The unlabelled contexts could teach such a feature in any form of the mask; we only expect the routing to make $e_1$ the easier place for the op.

The focus decides how strongly each block is masked. Take one labelled context and one pulled slice $\ell$, where the state at position $t$ has alignment $\alpha_{{\ell,t}}$ with $e_1$. As in the masking scout, each position gets a softmin weight at temperature $\tau_p$, and each slice a pooled score:

$$
w_{{\ell,t}} = \frac{{\exp(|\alpha_{{\ell,t}}| / \tau_p)}}{{\sum_{{t'}} \exp(|\alpha_{{\ell,t'}}| / \tau_p)}},
\qquad
m_\ell = -\tau_p \log \frac{{1}}{{T}} \sum_t \exp\!\left(-\frac{{1 - |\alpha_{{\ell,t}}|}}{{\tau_p}}\right)
$$

A softmin over the pooled scores, at temperature $\tau_\ell$, weights the slices, $p_\ell \propto \exp(-m_\ell / \tau_\ell)$. The strength of the mask at a position is its weight over the largest, and the following two forms differ only in which weights the largest is taken over. _Over slices_, as in the scout, it is taken over every position of every pulled slice, with the slice weights in:

$$
g_{{\ell,t}} = \frac{{w_{{\ell,t}}\, p_\ell}}{{\max_{{\ell', t'}} w_{{\ell',t'}}\, p_{{\ell'}}}}
$$

so only the leading position of the leading slice has the whole mask, and the leading positions of the other slices have a share set by their slice weights. _Slice by slice_, it is taken within each slice, so the slice weights cancel:

$$
g_{{\ell,t}} = \frac{{w_{{\ell,t}}}}{{\max_{{t'}} w_{{\ell,t'}}}} = \exp\!\left(-\frac{{\max_{{t'}} |\alpha_{{\ell,t'}}| - |\alpha_{{\ell,t}}|}}{{\tau_p}}\right)
$$

and every pulled slice has a position with the whole mask. Either way, at that position the gradient off $e_1$ keeps $1 - r\, g_{{\ell,t}}$ of itself, where $r$ is the ramped strength, and the gradient along $e_1$ passes whole. In the stream-wide form, the mask at the leading slice reaches every block before it, so the slice weights mostly decide where along depth the op is placed. In the block-local form, a block gets only the mask of its own slice, so over slices the blocks that write the other slices are masked more weakly. That is why we ran both. The focus over slices ran at seeds 900 to 903, two of them added after the first round of this report.

{curves_draw(curves_data(E1), "e1", _e1_alt)}

The op went onto the axis in both forms. In all eight runs the edit removed about as much of `difference` as with the stream-wide mask, nearly all of it before netting (table below), and the pull mask ended at the answers at every pulled slice. So the earlier blocks did not build an extra copy of the op that the edit would leave behind, at least not one that shows in removal; a copy used for something else would be hard to see here. The model learned `difference` about as fast as with the stream-wide mask; in one run of each form it got there a little later.

Spill differed more. With the focus over slices it ended above every stream-wide run in all four runs, at up to about twice their level. With the focus slice by slice it spread from about none to about twice the highest stream-wide run, and the high run is the one whose edited curve parts from the trained one in the last part of training (seed 903). In another run (seed 901) the HSV ops stalled, and the model learned them only near epoch 230; the discussion comes back to this. Four runs a form cannot say whether the focus slice by slice spreads spill more widely, or these runs just fell that way.

{end_table(E1, _table_caption)}

To see where the op lies, the next figure takes the size of the alignment with $e_1$ at every position of a held-out context at the end of training.

{sites_draw(sites_data(E1), _e1_sites_alt, "e1")}

With the block-local mask the states lie further along $e_1$ at the answers than with the stream-wide mask, `difference` and the other ops both. With the focus over slices, at slice 1, where the pull mask is weak, the other ops lie as far as `difference`, so at that slice the axis does not mark out the op. Slice by slice, every pulled slice has its own leading position, and there `difference` stands above the other ops at every slice, most clearly at slice 2.

So the block-local mask placed the op about as well as the stream-wide mask, with more of everything on the axis. These runs do not say why the block-local mask leaves more on the axis; a lighter block-local mask might leave less.
"""

# %%

if not (
    len(UPD_MUTE) == 4
    and len(UPD_MUTE_OVER) == 4
    and len(BACKPROP_MUTE) == 4
    and all(lab in G for lab in UPD_MUTE + UPD_MUTE_OVER)
):
    stop("Results to come.")

E2 = BACKPROP_MUTE + UPD_MUTE_OVER + UPD_MUTE
_e2_alt = """
    With the mute, for the stream-wide mask and for the block-local mask in both forms of the focus, the edited
    curve of the other ops stays on the trained one to the end. Difference is learned about as fast in all three conditions, and the edit
    takes it to near zero from early on; in one run with the focus over slices the edit leaves a little of it for a
    few epochs near epoch 100. In one run slice by slice the other ops are learned late, catching up near epoch
    230. The mute weights are flat under the curves, the first block above the last for the block-local mute. A grid of line
    charts over 400 epochs, one column per condition.
"""
_e2_sites_alt = """
    With the mute, almost nothing lies on e1 away from the answers at slices 1 to 3, and at the answers difference
    lies well above the other ops. With the focus over slices the other ops lie near zero at slices 1 to 3, and
    difference lies little along e1 at slice 1 and mostly at slices 2 and 3. Slice by slice, both lie a little
    further at slice 1. Line charts by position, one row per slice and one column per condition.
"""

rf"""
## A mute on each block (E2)

Does the directional mute of the mask-push experiment work with the block-local mask too? The main measure is spill, with removal beside it.

In the stream-wide form, the flat faint mute reduced the gradient at every slice by the same weight, 0.005. Gradient that travels back along the residual stream is reduced once at each slice it passes, so the first block was muted up to about four times as much as the last. Only the part of the gradient that stays on $e_1$ along the residual stream adds up like that, so the effective factor was probably less. In the block-local form, each block takes its own weight. We gave each the weight that the flat faint mute adds up to at it: about 0.02 on the first block, falling by 0.005 a block to 0.005 on the last, and held flat for the whole run. We ran it with both forms of the focus.

{curves_draw(curves_data(E2), "e2", _e2_alt)}

The mute worked with the block-local mask as well. With the focus over slices, spill ended within the D2.2 criterion in all four runs, and slice by slice in three, just over it in the fourth (table below); without the mute both forms had spill well above the criterion (E1). Removal ended about as with the stream-wide mask and its mute, a little above it with the focus over slices. The edited curve of the other ops stayed on the trained one to the end in every run. In one run slice by slice (seed 900) the HSV ops were again learned late; the discussion comes back to this.

The runs with the focus over slices all learned the HSV ops early, which raises the question of whether their low spill was the luck of an early rise. Over the 28 runs in this report, when the HSV ops were learned showed no relation to spill, so luck of that kind does not seem to account for it, though four runs a condition cannot rule it out. In one of those runs (seed 902) `difference` was learned late, and for some twenty epochs near epoch 100 the edit removed less of it. Over that stretch the score on `difference` rose while the alignment at the answers did not, so the new gain came off the axis at first; by about epoch 116 the alignment at slice 2 had doubled and the edit removed it again. The masking scout saw the same order, off the axis first and then onto it, under a longer ramp.

{end_table(E2, _table_caption)}

{sites_draw(sites_data(E2), _e2_sites_alt, "e2")}

Where the states lie looks much like the stream-wide mask with its mute. At slices 1 to 3 almost nothing is left on $e_1$ away from the answers, and at the answers `difference` lies along the axis while the other ops lie well short of it. With the focus over slices the picture is the cleanest of any condition here: the other ops lie near zero at slices 1 to 3, and `difference` lies little along $e_1$ at slice 1, so the op lies at slices 2 and 3, where the focus over slices put the whole mask. Slice by slice, both lie a little further along $e_1$ at slice 1, where that form gives the first block a whole mask of its own. At the last slice, where the pull mask does not act, the other ops lie along $e_1$ at the query answer in both forms.

So with weights roughly matched to what the stream-wide mute adds up to, the block-local mute did about what the stream-wide mute did, and with the focus over slices a little more. The weights match only for the part of the gradient that stays on $e_1$ along the residual stream, so the result fits the account that this part had most of the effect in the stream-wide form, without showing it.
"""

# %%

if not (len(UPD_REV) == 2 and len(UPD_REV_OVER) == 2 and all(lab in G for lab in UPD_REV + UPD_REV_OVER)):
    stop("Results to come.")

E3 = [lab for lab in UPD_MUTE_OVER if RUNS[lab]["model_seed"] in (900, 901)] + UPD_REV_OVER
E3 += [lab for lab in UPD_MUTE if RUNS[lab]["model_seed"] in (900, 901)] + UPD_REV
_e3_alt = """
    With the weights reversed, the edited curve of the other ops parts from the trained one in the second half of
    training in three runs of four, where under the matched weights it stays on it. Difference is learned about as fast, and
    the edit takes it to near zero. In the weight panel the last slice is above slice 1 for the reversed weights. A
    grid of line charts over 400 epochs, one column per condition, two runs each.
"""
_e3_sites_alt = """
    With the weights reversed, in both forms of the focus, the other ops lie further along e1 at the answers of
    slices 1 and 2 than under the matched weights, while at slice 3 little is left on the axis away from
    difference. Under the matched weights the other ops lie low at every slice. Line charts by position, one row
    per slice and one column per condition, two runs each.
"""

rf"""
## The weights reversed (E3)

With the block-local mute, each block takes its own weight. Does the order matter? We gave the blocks the weights of E2 in the other order: 0.005 on the first block, rising to about 0.02 on the last. A stream-wide mute cannot do this, since a weight at a late slice reaches every block before it. The main measure is spill. This ran with both forms of the focus at seeds 900 and 901, so the comparison is with the same two seeds of E2.

{curves_draw(curves_data(E3), "e3", _e3_alt)}

Spill came back. With the weights reversed it ended over the criterion in three runs of four, at seed 900 with the focus over slices and at both seeds slice by slice, where the matched weights had kept all four within it (table below). The fourth (seed 901, over slices) stayed within it. Removal and learning were about as under the matched weights.

{end_table(E3, _table_caption)}

{sites_draw(sites_data(E3), _e3_sites_alt, "e3")}

Where the states lie fits the spill. With the weights reversed, slice 3 is clear of the other ops, but at slices 1 and 2 they lie further along $e_1$ at the answers than under the matched weights, as far as `difference` at slice 1 slice by slice. In this model and task the other ops lie furthest along $e_1$ at slice 1, as the [mask-push experiment](/docs/m2/mask-push/report.py) also found, so the mute does most where it is heaviest on the first block.

With the focus over slices, though, the reversed weights give a picture that may suit the model better. `difference` lies along $e_1$ from slice 1 on, where the evidence for the op is mostly written, and stays there through slices 2 to 4, where it is mostly read; under the matched weights it lies little along $e_1$ at slice 1. The cost here was the other ops at slice 1 and spill in one run of two. The run that stayed within the criterion (seed 901, over slices) is the exception: there the other ops lie low at slice 1 as well. Two runs per form are few, so this fits the order mattering without showing it.
"""

# %%

r"""
## Discussion

The focused mask works in the block-local form too. Acting on the weights of each block alone, with the gradient passed back to earlier blocks left plain, it placed the op on $e_1$ at the answers and the edit removed about as much of it as with the stream-wide mask. We had thought the blocks before the leading slice might learn part of the op in an extra feature, since the mask holds them back less on the labelled contexts; removal gives no sign of that. Both forms of the focus weigh the positions of each slice the same way and differ only in how the slices are weighed against each other. Over slices, the blocks that write the weaker slices get a weaker mask, and that form, with the mute, placed the op mostly at slices 2 and 3. Slice by slice gives every block a full mask somewhere, which drops the choice over depth; that may matter more in deeper models.

At these weights, the block-local mask left more on the axis than the stream-wide mask, for the other ops as well as for the op, and it spilled more. The directional mute took that away. Weighted block by block to roughly match what the flat faint mute adds up to along the stream, it gave about what that mute gave: spill near none and the other ops cleared off the axis away from the answers, with the focus over slices in every run. With the weights reversed, slice 3 cleared and the early ones mostly did not, and spill came back in three runs of four. So in this model the mute looks to matter most on the first blocks, where the evidence for the op is written.

In the stream-wide form, the shape of the mute over depth comes with the mechanism: a weight at any slice reaches every block before it, so the first blocks are always muted most. That shape suited this model. In the block-local form the shape is a choice, so a model whose other content drifts onto the axis in later blocks could be given more weight there. These runs show that the order of the weights matters, and that the order the stream-wide form gives was the better one of the two here; there may be other shapes, weights or ramps over depth that would do better.

In several block-local runs the model learned the HSV ops late, stalling and then catching up after epoch 200, at a different seed each time. The four stream-wide runs used for comparison here learned them earlier. But the HSV ops are learned in a plateau and then a step in every run, and when the step comes varies widely without any mask: in the eight controls the last HSV op stepped up between about epoch 60 and 200, and among the 123 stored runs of the masking scout and the mask-push experiment with the stream-wide mask, about one in eleven stepped up after epoch 200. Against that rate, the block-local runs (three of twenty, counting a second run in E3) do not stand out.

Each comparison here rests on four runs a condition, or two in E3, at one label rate, and several conditions were chosen after earlier ones had been read. The block-local mask sends two gradients back through each block, so a step costs about one pass more than with the stream-wide mask, on batches split by label too.
"""

# %%

r"""
## References

[masking-scout](/docs/m2/masking-scout/report.py)
:   A stream-wide mask on slices 1 to 3, focused on the size of the alignment and sharp by epoch 100, with the embedding table held off $e_1$, ended at the example answers in four runs of four, with removal near that of an oracle and a little spill.

[mask-push](/docs/m2/mask-push/report.py)
:   A faint directional mute on the contexts with no label, stream-wide and held flat at every slice, kept spill within the D2.2 criterion in four runs of four, at a little less removal.

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332).
"""
