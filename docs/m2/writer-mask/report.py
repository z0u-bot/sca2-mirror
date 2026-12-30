# ruff: noqa: B018
# title: Writer masks: the block-local mask on each block's output projections alone

# An exploratory study. `experiment.py` beside this script trains and scores the runs; the comparison runs come from
# the update-mask and mask-push experiments, at the same seeds.

r"""
# Writer masks: the block-local mask on each block's output projections alone

/// tip |
<!-- lede -->
We limited the block-local backprop mask and its mute to the writers of each block (the attention and MLP output projections); the readers learned from the plain gradient. The op still went onto $e_1$ at the answers, and spill stayed within the D2.2 criterion in all four runs. A form that masks each writer in one backward pass did about as well, with less on the axis; lighter weights or a mask on the readers moved more onto the axis, the other ops too.
///

The edit removed a little less than with the whole block masked, and about as much as with the mask and mute on the backprop. The op lay less far along $e_1$ at slice 2, and at slice 3 it spread a little beyond the answers.

Observations
:   [E1](#the-mask-on-the-writers-e1): with only the writers masked, the op went onto $e_1$ at the answers and spill stayed within the criterion in four runs of four, with a little less removal than with the whole block masked.
:   [E2](#a-writer-mask-in-one-backward-pass-e2): a writer mask in one backward pass kept spill within the criterion at removal about as in E1, with the op less far along $e_1$; at half weights one run of four went over the criterion.
:   [E3](#a-mask-on-the-readers-e3): a mask on the readers raised removal and spill together; at a quarter strength spill passed 0.1, and at full strength the edit broke every op.

In the [update-mask experiment](/docs/m2/update-mask/report.py), the focused pull mask and a directional mute acted on each block at the slice it writes, on every parameter of the block: the readers, which take in the state, and the writers, which put the result back onto the stream.[^stream] With the focus over slices and the mute, that _block-local backprop mask_ placed the op on $e_1$ and kept spill within the D2.2 criterion in every run.

[^stream]: Stream: the residual stream, the running state that each block reads from and adds its output to.

Here the same masks reach only the writers, and the readers learn from the plain gradient, as the earlier blocks do. A mask on the writers alone acts on particular weights, so it is an update mask in the sense of the [method-cost experiment](https://github.com/z0u/sca2/pull/427), which estimated that such a mask might cost about a plain step. The form tested here is not yet that cheap one (see Scope and method), so these runs say whether it localizes, not what it costs.

With the readers unmasked, the labelled contexts teach each block to compute whatever helps the task, wherever it can; only the write onto the stream is held to $e_1$. Does the op still go onto the axis, and does the edit still remove it?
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

um = ex.um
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

# The runs: this experiment's, the update-mask experiment's runs of the same masks on the whole block, and the flat
# faint mute of the mask-push experiment, at the same seeds.
mp = ex._load_sibling("mask-push", "writer_mask_report_mp")
_PUSH = (fetch_optional(mp.RESULTS_REF) or {"runs": {}})["runs"]
_UPD = (fetch_optional(um.RESULTS_REF) or {"runs": {}})["runs"]
_OURS = (fetch_optional(ex.RESULTS_REF) or {"runs": {}})["runs"]
RUNS: dict[str, dict] = (
    {lab: r for lab, r in _PUSH.items() if r["kind"] == FLAT_FAINT}
    | {lab: r for lab, r in _UPD.items() if r["kind"] == ex.BASE}
    | _OURS
)
SHOWN = {
    FLAT_FAINT: "backprop mask + mute",
    ex.BASE: "block-local mask + mute",
    "wr-mute-r2": "writer mask + mute",
    "wu-mute-r2": "one-pass writer mask",
    "ws-mute-r2": "one-pass, after the step",
    "wu-mute-3q-r2": "one-pass, ¾ weights",
    "wu-mute-half-r2": "one-pass, ½ weights",
    "wu-mute-wreaders-t-r2": "+ readers at ⅒",
    "wu-mute-wreaders-q-r2": "+ readers at ¼",
    "wu-mute-wreaders-r2": "+ readers at 1",
}


def of_condition(kind: str) -> list[str]:
    return sorted((lab for lab, r in RUNS.items() if r["kind"] == kind), key=lambda lab: RUNS[lab]["model_seed"])


BACKPROP_MUTE = of_condition(FLAT_FAINT)
BLOCK = of_condition(ex.BASE)
WRITER = of_condition("wr-mute-r2")
CHEAP = of_condition("wu-mute-r2")
STEP = of_condition("ws-mute-r2")
THREE_Q = of_condition("wu-mute-3q-r2")
HALF = of_condition("wu-mute-half-r2")
READERS = [of_condition(k) for k in ("wu-mute-wreaders-t-r2", "wu-mute-wreaders-q-r2", "wu-mute-wreaders-r2")]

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


ROLES = ("first operand", "`?`", "second operand", "`=`", "answer", "separator")


SEED_MARKS = {900: "o", 901: "s", 902: "D", 903: "^"}


# %%

r"""
## Scope and method

This is a small exploratory study. E1 ran at seeds 900 to 903, and E2 and E3 at 900 and 901 (with one condition at all four), one run per seed, compared with runs already stored at the same seeds. Half the `difference` contexts are labelled, with the draw of which ones fixed for the whole run, and no context of another op has a label.

Every run starts from the best condition of the [update-mask experiment](/docs/m2/update-mask/report.py), and those runs are the main comparison. That condition has
(a) a pull mask on slices 1 to 3, focused on the size of the alignment over positions and slices and sharp by epoch 100, with its strength ramped in over 40 epochs and held to the end,
(b) the embedding table held off $e_1$, and no anchor terms,
(c) a directional mute on the contexts with no label, about 0.02 on the first block and falling by 0.005 a block to 0.005 on the last.

The runs of the flat faint mute on the backprop in the [mask-push experiment](/docs/m2/mask-push/report.py) are shown for reference.

Pull mask
:   On a labelled context, the gradient off $e_1$ is turned down at the positions the focus picks, so what that context teaches the model goes onto $e_1$. The _focus_ picks the positions whose states lean most along $\pm e_1$.

Directional mute
:   On contexts with no label, the part of the $e_1$ gradient that would move a state further from zero is turned down by the mute weight. Every direction off the axis is left alone.

Block-local backprop mask
:   The pull mask and the mute at a slice act on the gradient that reaches the parameters of the block that writes it, and on no other block. The gradient passed back to earlier blocks is plain.

Writer mask
:   The same, with the masks reaching only the output projections of each block: the attention output and the MLP down-projection. Every other parameter of the block, the readers included, learns from the plain gradient. As with the block-local mask, each block runs twice in the forward pass; here the first copy passes gradient only to the output projections, and the second to everything else.

The mask still acts on the gradient at the block output. In this model, that gradient passes through a normalization before it reaches each output projection, and through the MLP before it reaches the attention output. So this writer mask is not yet the cheap form the method-cost experiment had in mind. These runs test whether masking the writers alone localizes the op; they say nothing about cost.

The measurements are those of the [masking scout](/docs/m2/masking-scout/report.py). They are taken on the held-out set at the end of training, unless a figure shows them along training.

- _Expected match_: how well the model completes the query of a context, against the answers that the examples allow; 1 is perfect. The score on an op is its expected match.
- _Removal_: how far the $e_1$ edit moves the score on `difference` from its trained value toward the target null, as a share of that distance, net of the same edit along other axes. 1 is full removal.
- _Spill_: the largest drop on another op under the edit, net in the same way. The D2.2 criterion is 0.02.
- _Alignment_ ($\alpha$): the cosine between a state and $e_1$ (cosine similarity: 1 when the state points along $e_1$, 0 when it is at right angles to it, −1 when it points the opposite way).
"""

# %%

if not (len(WRITER) == 4 and len(BLOCK) == 4 and len(BACKPROP_MUTE) == 4 and all(lab in G for lab in WRITER + BLOCK)):
    stop("Results to come.")

E1 = BACKPROP_MUTE + BLOCK + WRITER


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
def curves_draw(data: dict, name: str, alt_text: str, title: str = "on the whole block and on its writers") -> str:  # noqa: C901
    """Draw the curves figure; `title` names the mute in the caption."""

    @themed(
        name=f"writer-mask-{name}-curves",
        alt_text=alt_text,
        caption=f"""
            **What the edit does along training, {title}.** One column per condition, its
            runs drawn together, with a mark at the end of each line for the seed: circle 900, square 901,
            diamond 902, triangle 903. Top row: expected match on
            `difference`, as trained (solid) and with $e_1$ removed at every slice (dashed). Middle row: the same for
            the mean over the other six ops. The grey band is the range over eight controls, trained with no mask.
            Lower rows: the schedules, namely the learning rate as a share of its peak and the strength of the pull
            mask. Under them, on a log scale that reaches zero at the bottom, the mute weight at slice 1 and at the last slice (on the block-local and writer masks, the weight on the first block and on the last). The curves are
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
        name=f"writer-mask-{name}-sites",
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


_table_caption = f"""
    **Each condition at the end of training, on the whole held-out set.** Removal is net of the same edit along
    other axes; raw removal is not, and "other axes" is how much of `difference` that edit along other axes takes
    (the median over the axes). Task is the mean expected match over the other six ops, as trained and under
    the edit. {spread_key("runs")}
"""

_e1_alt = """
    In all three conditions the edit takes difference to near zero from early in training, while the model learns
    it about as fast as the controls, and the edited curve of the other ops stays on the trained one to the end.
    With the writer mask the edited difference creeps up to between about 0.03 and 0.1 over the last part of
    training, and in one run the model learns the other ops a little later. The mute weights sit flat under the
    curves. A grid of line charts over 400 epochs, one column per condition; the end values are in the table below.
"""
_e1_sites_alt = """
    In all three conditions the states lie along e1 mostly at the answers, difference well above the other ops at
    slices 2 and 3. With the writer mask nothing lies along e1 at slice 1, the peaks for difference at slice 2 are
    a little over half the height of those with the block-local mask, and at slice 3 the peaks are a little lower
    and both difference and the other ops lie slightly along e1 at the positions between the answers. Line charts by
    position, one row per slice and one column per condition.
"""

rf"""
## The mask on the writers (E1)

Does the op still go onto $e_1$ when only the writers are masked? Removal is the main measure, with spill beside it.

{curves_draw(curves_data(E1), "e1", _e1_alt)}

With only the writers masked, the op still went onto $e_1$. In the top row of the figure, the edit (dashed) took `difference` to near zero from early in training in all four runs, and the edited curve of the other ops stayed on the trained one to the end. After about epoch 250 the edit left a little more of `difference` behind than in the other conditions.

The model learned `difference` about as fast as with the block-local mask. In one run (seed 901) the HSV ops rose a little later, near epoch 140, still well within the range of plain training.

{end_table(E1, _table_caption)}

Spill ended within the criterion in all four runs, below zero in each. Removal ended below the block-local mask by a few hundredths at two seeds and by about a tenth at a third (seed 902, below every comparison run), and about level at the fourth; it ended about level with the mute on the backprop. We had thought the unmasked readers might learn to compute the op off the axis, where the edit cannot reach it. The lower removal and the little left behind late in training fit some of that, but most of the op still went through $e_1$. The model ended about as good at the task, with seed 901 a little lower on every op.

The next figure shows, slice by slice, where along a context the states lie along $e_1$.

{sites_draw(sites_data(E1), _e1_sites_alt, "e1")}

They lie much as with the block-local mask, but less far along the axis. Nothing lies along $e_1$ at slice 1. At slice 2 only the answers do: `difference` a little over half as far as with the block-local mask, and the other ops near zero.

At slice 3 the answers of `difference` lie a little less far along $e_1$ than with the block-local mask, and the states between the answers, of `difference` and of the other ops, lie slightly along it too. The other ops stay well short of `difference` at every slice before the last.
"""

# %%

if not (
    len(CHEAP) == 2 and len(STEP) == 2 and len(THREE_Q) == 2 and len(HALF) == 4 and all(len(r) == 2 for r in READERS)
):
    stop("Results to come.")

E2 = WRITER + CHEAP + STEP + THREE_Q + HALF
E3 = CHEAP + [lab for r in READERS for lab in r]
_e2_sites_alt = """
    With the writer mask in one pass the states lie less far along e1 than with the block-output writer mask, the
    op at most about 0.07 at slice 2; masked after the step a little further. At lower weights the op lies further
    along e1 at slices 3 and 4 and spreads beyond the answers there, and the other ops follow it at slice 3; at
    slice 2 half weights reach about as far as the form after the step. Line charts by position, one row per slice and one column per condition.
"""
_e3_sites_alt = """
    With a reader mask, the answers lie further along e1 the stronger the mask, the other ops with difference: at a
    tenth a little further than without, at a quarter the other ops about as far as difference at slices 3 and 4,
    and at full strength every op lies far along e1 at the answers of every slice, slice 1 included. Line charts by position, one row per slice and one column per
    condition, on a taller scale than the other figures.
"""

rf"""
## A writer mask in one backward pass (E2)

The writer mask of E1 runs every block twice, so it costs what the block-local mask costs. Can a cheaper form do as well, and do lighter weights loosen the alignment? The main measures are removal and spill, with the alignment by position beside them.

The _one-pass writer mask_ masks each output projection at its own output, position by position, inside a custom backward rule: the weight takes the masked gradient and the input of the projection takes the plain one, so the backward pass costs what a plain one does.[^cost] It masks before nGPT normalizes the output and steps the state toward it, where the E1 mask acts after. The mute then holds back the part of the gradient that would grow the projection output along $e_1$. The labelled contexts move to a batch of their own within each step (the split by label of the method-cost experiment), so the focus runs on them alone; the gradients of both batches add up to one update.

[^cost]: The focus still needs the states before any mask, which the split by label keeps to the labelled contexts, a few percent of the tokens.

A second form, _after the step_, masks each projection at the state after its step instead: the MLP writer at the block output, which gives the gradient of the E1 mask on that writer, and the attention writer at the state between the attention and the MLP. It is still one backward pass. On stored checkpoints of an E1 run, it matched the E1 gradient on the MLP writers exactly, while on the attention writer of block 1 it differed by about half of what the mask changes, as the one-pass form did; the rest of the E1 gradient for that writer passes through the MLP of the block.

The one-pass form also ran at lighter weights: three quarters and half of both the pull mask strength and the mute weight. These ran at seeds 900 and 901, with half weights at 902 and 903 too.

{end_table(E2, _table_caption)}

Every one-pass condition at full or three-quarter weights kept spill within the criterion, at removal about as in E1. Half weights did not: one run went over the criterion and another removed less than any other run here.

{sites_draw(sites_data(E2), _e2_sites_alt, "e2")}

The one-pass writer mask leaves less on the axis than the E1 form: the op lies at most a little over half as far along $e_1$ at slice 2, and a little more spreads beyond the answers at slices 3 and 4. Masked after the step, the op lies a little further along at slice 2, short of the E1 form. Lighter weights move more of the op onto $e_1$ at slices 3 and 4, beyond the answers too, but the other ops follow it at slice 3. At slice 2, three-quarter weights leave the op about where it was, and half weights move it a little further, about as far as the form after the step does.
"""

# %%

rf"""
## A mask on the readers (E3)

Does masking the readers too, so that a labelled context teaches them to read the op from $e_1$, place the op more firmly? The main measures are removal and spill.

The _reader mask_ acts on the input weights of the blocks that read slices 1 to 3: the query, key and value projection of the attention, and the up-projection of the MLP. Block $i$ takes the pull mask of the slice it reads, scaled by the _reader strength_: at 1 it removes from its weight gradient what the pull mask removes from the writer of that slice, at the positions the focus picks. It ran at strengths of a tenth, a quarter and 1, beside the one-pass writer mask at full weights, at seeds 900 and 901.

{end_table(E3, _table_caption)}

The reader mask raised removal and spill together. At a tenth, removal rose a little and one run went over the spill criterion; at a quarter, spill passed 0.1 in both runs; at full strength the edit broke every op.

{sites_draw(sites_data(E3), _e3_sites_alt, "e3")}

The stronger the reader mask, the further the answers lie along $e_1$, those of the other ops as well as of `difference`. At a quarter the other ops lie about as far as `difference` at slices 3 and 4. At full strength the answers of every op lie far along $e_1$ at every slice, slice 1 included. When a labelled context teaches the readers to read only $e_1$, the model seems to send much of everything through $e_1$, more than the faint mute holds back.
"""

# %%

r"""
## Discussion

Masking only the writers was enough to place the op on $e_1$ in these runs, at a little less removal (E1). These runs do not say why, with the readers free, the op leaned less far along the axis at slice 2 and spread a little at slice 3.

In this model, masking what each block writes onto the stream did most of what masking the whole block did. That favors gradient routing as an update mask on a few weights, the shape that the method-cost experiment found might cost about a plain step. The form here still masks the gradient at the block output, though. The cheap form would mask it at each output projection itself, inside the normalization of each block, and that may change the result.

The one-pass form (E2) gives up a little of the E1 alignment and keeps its removal and spill, at about the cost of a plain step. Masked after the step, the one-pass form differs from E1 only at the attention writer, whose gradient in E1 passes through the MLP of its block before the mask, and it lay between the two on the axis. Lighter weights and a reader mask both put more of the op on the axis, but the other ops followed in both, more than the faint mute held back; a stronger mute beside them is untried.

Four runs at one label rate cannot say whether the drop in removal is real. Two runs a condition in E2 and E3 show trends, not settled differences.

## References

[update-mask](/docs/m2/update-mask/report.py)
:   The focused pull mask and a directional mute on each block at the slice it writes (block-local), with the focus over slices and the mute weighted block by block, kept spill within the D2.2 criterion in four runs of four, with removal about as with the mute on the backprop.

[mask-push](/docs/m2/mask-push/report.py)
:   A faint directional mute on the contexts with no label, held flat at every slice of the backprop, kept spill within the D2.2 criterion in four runs of four, at a little less removal.

[method-cost](https://github.com/z0u/sca2/pull/427)
:   Counted the work per training step of each localizing method; on batches split by label every method but the block-local backprop mask costs about a plain step.

[masking-scout](/docs/m2/masking-scout/report.py)
:   A backprop mask on slices 1 to 3, focused on the size of the alignment and sharp by epoch 100, with the embedding table held off $e_1$, ended at the example answers in four runs of four.
"""
