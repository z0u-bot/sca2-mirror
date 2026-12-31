# ruff: noqa: B018
# title: Update masks on the writers and readers of each block

# An exploratory study. `experiment.py` beside this script trains and scores the runs; the comparison runs come from
# the update-mask and mask-push experiments, at the same seeds.

r"""
# Update masks on the writers and readers of each block

/// tip |
<!-- lede -->
We limited the block-local backprop mask and its mute to the writers of each block (the attention and MLP output projections); the readers learned from the plain gradient. The op still went onto $e_1$ at the answers, and spill stayed within the D2.2 criterion in all four runs. A form that masks each writer in one backward pass did about as well. Lighter weights, or a light mask on the readers, put more of every op on the axis.
///

The [update-mask experiment](/docs/m2/update-mask/report.py) put a focused pull mask and a directional mute on every parameter of each block, at the slice that block writes. That placed the op on $e_1$ with spill within the D2.2 criterion in every run. Here we limit both to the writers of each block, the weights that put its output back onto the stream.[^stream] The readers, which take in the state, learn from the plain gradient (E1).

A mask on a few weights is an update mask, and the [method-cost experiment](https://github.com/z0u/sca2/pull/427) estimated that one might cost about as much as a plain step. E2 tries forms that mask the writers in one backward pass, and E3 adds a mask on the readers. There are 20 new runs, at seeds 900 to 903.

[^stream]: Stream: the residual stream, the running state that each block reads from and adds its output to.

## Observations

- [The mask on the writers (E1)](#the-mask-on-the-writers-e1): the op went onto $e_1$ at the answers and spill stayed within the criterion in four runs of four. The edit removed a little less than with the whole block masked, and the op lay less far along $e_1$ at slice 2.
- [A writer mask in one backward pass (E2)](#a-writer-mask-in-one-backward-pass-e2): spill stayed within the criterion at removal about as in E1, with the op less far along $e_1$. At half weights one run of four went over the criterion.
- [A mask on the readers (E3)](#a-mask-on-the-readers-e3): a mask on the readers raised removal and spill together. At a quarter strength spill passed 0.1, and at full strength the edit broke every op.
"""

# %%

import itertools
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


# One block, left to right: six boxes (readers, writers, and the normalize-and-step boxes) between the states. The
# step boxes hold no weights in this model: the step is a fixed fraction, 1/n_layer.
BOX_X = (1.25, 2.6, 4.0, 6.3, 7.65, 9.05)
BOX_KIND = ("r", "w", "s", "r", "w", "s")
BOX_LABEL = (
    "attention\n(q, k, v)",
    "attention\noutput",
    "normalize\n+ step",
    "MLP\nup",
    "MLP\ndown",
    "normalize\n+ step",
)
STATE_X = (0.0, 5.15, 10.2)
# Where a mask can act: at the output of each writer, at the state after each step, and, for the reader mask, at the
# state each reader reads.
AT = {"attn out": 3.3, "mid": 5.15, "mlp out": 8.35, "block out": 10.2, "attn in": 0.0, "mlp in": 5.15}
SLOT = {"attn in": 0, "attn out": 2, "mid": 3, "mlp in": 3, "mlp out": 5, "block out": 6}
WEIGHTS = frozenset({0, 1, 3, 4})
WRITERS = frozenset({1, 4})


def kind_ink(kind: str) -> str:
    return {"r": ink_other(), "w": ink_diff(), "s": light_dark("#888", "#888")}[kind]


# The forms, as drawn: the boxes whose weights take the masked gradient, and the masks as (where, boxes it reaches,
# how). "on": the masked gradient flows on back through the block, as far as `to` ("block" for the block input,
# "stream" for the blocks before). "rule": a custom backward rule hands the masked gradient to one weight alone.
FORMS: dict[str, dict] = {
    "all weights, through the stream": {
        "fill": WEIGHTS, "masks": [("block out", WEIGHTS, "stream")], "kinds": [FLAT_FAINT],
    },
    "whole block, at block output": {
        "fill": WEIGHTS, "masks": [("block out", WEIGHTS, "block")], "kinds": [ex.BASE],
    },
    "writers, at block output": {
        "fill": WRITERS, "masks": [("block out", WRITERS, "block")], "kinds": ["wr-mute-r2"],
    },
    "writers, at own output": {
        "fill": WRITERS, "masks": [("attn out", {1}, "rule"), ("mlp out", {4}, "rule")],
        "kinds": ["wu-mute-r2", "wu-mute-3q-r2", "wu-mute-half-r2"],
    },
    "writers, after each step": {
        "fill": WRITERS, "masks": [("mid", {1}, "rule"), ("block out", {4}, "rule")], "kinds": ["ws-mute-r2"],
    },
    "writers at own output + readers": {
        "fill": WEIGHTS,
        "masks": [("attn out", {1}, "rule"), ("mlp out", {4}, "rule"), ("attn in", {0}, "rule"), ("mlp in", {3}, "rule")],
        "kinds": ["wu-mute-wreaders-t-r2", "wu-mute-wreaders-q-r2", "wu-mute-wreaders-r2"],
    },
}  # fmt: skip


def draw_block(ax, fill=frozenset(), masks=(), labels=True, h=0.62) -> None:  # noqa: C901
    """One block on `ax`, with dots for the blocks around it: boxes filled where their weights take the masked
    gradient, a mark where each mask acts, and a line from each mark back to the boxes it reaches (solid where the
    masked gradient flows on back through the block, dotted where a backward rule hands it to one weight alone).
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fg = light_dark("#222", "#ddd")
    faint = light_dark("#999", "#777")
    w = 1.0
    size = 6.5 if labels else 5.5
    for k, (x, kind) in enumerate(zip(BOX_X, BOX_KIND, strict=True)):
        ink = kind_ink(kind)
        ax.add_patch(
            FancyBboxPatch((x - w / 2, -h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                           fc=(*plt.matplotlib.colors.to_rgb(ink), 0.28) if k in fill else "none", ec=ink, lw=1.1)
        )  # fmt: skip
        text = BOX_LABEL[k] if labels else {"r": "r", "w": "w", "s": "step"}[kind]
        ax.text(x, 0, text, ha="center", va="center", fontsize=size, color=fg)
    if labels:
        for x, label in zip(
            STATE_X, ("state in\n(slice $\\ell-1$)", "mid-block\nstate", "block output\n(slice $\\ell$)"), strict=True
        ):
            ax.text(x, 0, label, ha="center", va="center", fontsize=5.8, color=fg)
    else:
        for x in STATE_X:
            ax.plot([x], [0], marker="o", ms=2.5, color=fg)
    # The blocks before and after.
    out = 0.75 if labels else 0.45
    stream = any(how == "stream" for *_, how in masks)
    for x, heavy in ((STATE_X[0] - out, stream), (STATE_X[2] + out, False)):
        ax.text(
            x, 0, "···", ha="center", va="center", fontsize=9, color=ink_diff() if heavy else faint,
            fontweight="bold" if heavy else "normal",
        )  # fmt: skip

    def arrow(x0, x1, y0=0.0, y1=0.0, color=fg, lw=0.7, ls="-"):
        ax.add_patch(
            FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, linestyle=ls)
        )

    gap = (0.5 if labels else 0.08, w / 2 + 0.04)
    edges = [(STATE_X[0], gap[0]), *((x, gap[1]) for x in BOX_X[:3]), (STATE_X[1], gap[0])]
    edges += [*((x, gap[1]) for x in BOX_X[3:]), (STATE_X[2], gap[0])]
    for (x0, g0), (x1, g1) in itertools.pairwise(edges):
        arrow(x0 + g0, x1 - g1)
    # The state entering each step feeds it from above.
    for x0, x1 in ((STATE_X[0], BOX_X[2]), (STATE_X[1], BOX_X[5])):
        top = h / 2 + 0.38
        ax.plot([x0, x0, x1], [0.22 if labels else 0.05, top, top], color=fg, lw=0.7)
        arrow(x1, x1, top, h / 2 + 0.02)
    # The masks, and where the masked gradient goes.
    for i, (at, reach, how) in enumerate(masks):
        x = AT[at]
        ink = ink_other() if at.endswith("in") else ink_diff()
        ls = "-" if how != "rule" else (0, (1.2, 1.2))
        on_state = at in ("mid", "block out", "attn in", "mlp in")
        y = -h / 2 - 0.14 - 0.12 * (i % 2)
        ax.plot([x], [-0.12 if on_state else -h / 2 - 0.04], marker="^", ms=4, color=ink, zorder=5)
        targets = [BOX_X[k] for k in reach]
        left, right = min(*targets, x), max(*targets, x)
        if how == "block":
            left = STATE_X[0]
        ax.plot([x, x], [-0.18 if on_state else -h / 2 - 0.06, y], color=ink, lw=0.8, linestyle=ls)
        if how == "stream":
            arrow(x, STATE_X[0] - out + 0.2, y, y, color=ink, lw=0.8)
        else:
            ax.plot([left, right], [y, y], color=ink, lw=0.8, linestyle=ls)
        if how == "block":
            ax.plot([left, left], [y - 0.05, y + 0.05], color=ink, lw=0.8)
        for tx in targets:
            if abs(tx - x) < 1e-9:
                continue
            arrow(tx, tx, y, -h / 2 - 0.02, color=ink, lw=0.8, ls=ls)


def where_draw() -> str:
    """Draw one block of the model, with the places where each form masks the gradient."""

    @themed(
        name="writer-mask-where",
        alt_text="""
            One block drawn left to right, with dots for the blocks before and after: attention then MLP, each
            followed by a normalize-and-step box. The
            one-pass form masks each writer right at its output, before the step; the form after the step masks
            after each step; the E1 writer mask and the block-local mask mask only at the block output, after both
            sublayers.
        """,
        caption=r"""
            **Where each form masks the gradient, in block $\ell$.** Readers (r) in blue, writers (w) in red. Each
            step box normalizes the output of its sublayer and steps the state a fixed fraction of the way toward
            it. The block reads slice $\ell-1$ and writes slice $\ell$. A red mark names the forms that mask
            the gradient at that point, for the weights of the writer before it; the writer mask of E1 masks the
            gradient of both writers at the block output. A blue mark is the reader mask, at the state that the
            reader after it reads.
        """,
    )
    def _plot() -> plt.Figure:
        fg = light_dark("#222", "#ddd")
        fig, ax = plt.subplots(figsize=(7.2, 1.9), layout="constrained")
        ax.set_xlim(-1.05, 11.25)
        ax.set_ylim(-1.15, 1.35)
        ax.axis("off")
        draw_block(ax)
        for x, kind in zip(BOX_X, BOX_KIND, strict=True):
            if kind != "s":
                ax.text(x, 0.4, kind, ha="center", va="bottom", fontsize=7, color=kind_ink(kind), style="italic")
        ax.plot([BOX_X[0] - 0.55, BOX_X[0] - 0.55, BOX_X[-1] + 0.55, BOX_X[-1] + 0.55], [1.05, 1.15, 1.15, 1.05],
                color=fg, lw=0.6)  # fmt: skip
        ax.text((BOX_X[0] + BOX_X[-1]) / 2, 1.18, r"block $\ell$", ha="center", va="bottom", fontsize=7, color=fg)
        marks = [
            (AT["attn out"], "one-pass"),
            (AT["mid"], "after the step"),
            (AT["mlp out"], "one-pass"),
            (AT["block out"], "after the step,\nwriter mask (E1),\nblock-local mask"),
        ]
        for x, label in marks:
            ax.plot([x], [-0.42], marker="^", ms=4.5, color=ink_diff(), zorder=5)
            ax.text(x, -0.54, label, ha="center", va="top", fontsize=5.8, color=ink_diff())
        # The reader mask acts at the state each reader reads: below the red labels at the mid-block state.
        for x, y in ((STATE_X[0], -0.42), (STATE_X[1], -0.78)):
            ax.plot([x], [y], marker="^", ms=4.5, color=ink_other(), zorder=5)
            ax.text(x, y - 0.12, "reader mask (E3)", ha="center", va="top", fontsize=5.8, color=ink_other())
        return fig

    return _plot()


def forms_draw() -> str:
    """Draw one row per form: which weights take the masked gradient, and where it is masked."""

    @themed(
        name="writer-mask-forms",
        alt_text="""
            Six slim copies of the block, one per form. The stream-wide mask fills every reader and writer,
            and a solid line runs from the block output on out of the block into earlier blocks; for the
            block-local mask the same line stops at the block input. The E1 writer mask fills the two writers, both reached from the block output. The
            one-pass form fills the writers, each reached from its own output; the form after the step reaches the
            attention writer from the mid-block state and the MLP writer from the block output. These two are drawn
            with dotted lines. The last row adds the readers, each masked at the state it reads.
        """,
        caption="""
            **Which weights take the masked gradient, form by form.** One row per form, its boxes in the same
            places as in the diagram above: readers (r), writers (w), and the normalize-and-step boxes, which hold
            no weights. A filled box takes the masked gradient; an outlined one learns from the plain gradient. A
            mark shows where a mask acts (red for the pull mask and the mute, blue for the reader mask). A solid
            line under the row shows the masked gradient flowing on back through the block, to the block input
            (bar) or into the blocks before (arrow), with an arrow up into each box that takes it. A dotted line
            shows a backward rule that hands the masked gradient to one weight alone, while the gradient that flows
            on is plain.
        """,
    )
    def _plot() -> plt.Figure:
        fg = light_dark("#222", "#ddd")
        fig, axes = plt.subplots(len(FORMS), 1, figsize=(7.2, 0.72 * len(FORMS)), layout="constrained")
        for ax, (name, form) in zip(axes, FORMS.items(), strict=True):
            ax.set_xlim(-0.7, 10.9)
            ax.set_ylim(-0.62, 0.72)
            ax.axis("off")
            draw_block(ax, form["fill"], form["masks"], labels=False, h=0.42)
            ax.set_title(name, loc="left", fontsize=7, color=fg, pad=1)
        return fig

    return _plot()


def pictogram(name: str) -> str:
    """A small inline picture of a form for the conditions table: six squares in the order of the diagram, filled
    where the weights take the masked gradient, with a caret under each place a mask acts.
    """
    form = FORMS[name]
    colors = {"r": "#2166ac", "w": "#b2182b", "s": "#888888"}
    size, gap = 9, 3
    parts = []
    for k, kind in enumerate(BOX_KIND):
        x = 1 + k * (size + gap)
        fillc = colors[kind] if k in form["fill"] else "none"
        parts.append(
            f'<rect x="{x}" y="1" width="{size}" height="{size}" fill="{fillc}" fill-opacity="0.45" '
            f'stroke="{colors[kind]}" stroke-width="1.2"/>'
        )
    for at, *_ in form["masks"]:
        x = 1 + SLOT[at] * (size + gap) - gap / 2
        c = colors["r"] if at.endswith("in") else colors["w"]
        parts.append(f'<path d="M{x - 3},{size + 7} L{x + 3},{size + 7} L{x},{size + 3} Z" fill="{c}"/>')
    width = 6 * (size + gap) + 2
    # Dots for the blocks before and after, as in the figure; heavier on the left where the masked gradient goes on
    # into the blocks before.
    stream = any(how == "stream" for *_, how in form["masks"])
    parts = [f'<g transform="translate(14,0)">{"".join(parts)}</g>']
    dots = '<text x="{x}" y="{y}" font-size="{fs}" fill="{c}" font-weight="{fw}" text-anchor="middle">···</text>'
    parts += [
        dots.format(x=6, y=size + 1, fs=14, c=colors["w"], fw="bold")
        if stream
        else dots.format(x=6, y=size, fs=10, c="#999", fw="normal"),
        dots.format(x=width + 22, y=size, fs=10, c="#999", fw="normal"),
    ]
    width += 28
    return (
        f'<svg width="{width}" height="{size + 9}" viewBox="0 0 {width} {size + 9}" role="img" '
        f'aria-label="{name}" style="vertical-align: middle">{"".join(parts)}</svg>'
    )


# %%

rf"""
## Scope and method

This is a small exploratory study. E1 ran at seeds 900 to 903, and E2 and E3 at 900 and 901 (with one condition at all four), one run per seed, compared with runs already stored at the same seeds. Half the `difference` contexts are labelled, with the draw of which ones fixed for the whole run, and no context of another op has a label.

Every run starts from the best condition of the [update-mask experiment](/docs/m2/update-mask/report.py), and those runs are the main comparison. That condition has
(a) a pull mask on slices 1 to 3, focused on the size of the alignment over positions and slices and sharpening as its temperature falls from 1 to 0.1 by epoch 100, with its strength ramped in over 40 epochs and held to the end,
(b) the embedding table held off $e_1$, and no anchor terms,
(c) a directional mute on the contexts with no label, about 0.02 on the first block and falling by 0.005 a block to 0.005 on the last.

The runs of the flat faint mute on the backprop in the [mask-push experiment](/docs/m2/mask-push/report.py) are shown for reference.

Pull mask
:   On a labelled context, the gradient off $e_1$ is turned down at the positions the focus picks, so what that context teaches the model goes onto $e_1$. The _focus_ picks the positions whose states lean most along $\pm e_1$.

Directional mute
:   On contexts with no label, the part of the $e_1$ gradient that would move a state further from zero is turned down by the mute weight. Every direction off the axis is left alone.

Block-local backprop mask
:   The pull mask and the mute at a slice act on the gradient that reaches the parameters of the block that writes it, and on no other block. The gradient passed back to earlier blocks is plain.

### The conditions

The forms differ in where along the block they mask the gradient, and in which weights take the masked gradient. The diagram shows the places a mask can act, in one block; the gradient flows back from right to left.

{where_draw()}

The next figure draws each form on the same layout, so a row lines up with the diagram above. The further left a mark is, the more of the block the gradient has passed back through before it is masked.

{forms_draw()}

The table lists every condition, with a small copy of its row from that figure and the section that reports it.

| condition | form | each block runs | pull and mute weights | seeds | section |
| --- | --- | --- | --- | --- | --- |
| all weights, through the stream | {pictogram("all weights, through the stream")} | once | full | 900 to 903 | reference |
| whole block, at block output | {pictogram("whole block, at block output")} | twice | full | 900 to 903 | comparison |
| writers, at block output | {pictogram("writers, at block output")} | twice | full | 900 to 903 | E1 |
| writers, at own output | {pictogram("writers, at own output")} | once | full | 900, 901 | E2, E3 |
| writers, after each step | {pictogram("writers, after each step")} | once | full | 900, 901 | E2 |
| writers, at own output, ¾ and ½ weights | {pictogram("writers, at own output")} | once | ¾ or ½ | 900, 901 (½ to 903) | E2 |
| + readers at ⅒, ¼ and 1 | {pictogram("writers at own output + readers")} | once | full | 900, 901 | E3 |

/// caption
**The conditions.** One row per condition or group of conditions: its form (as in the figure above, with a caret under each place a mask acts), how many times each block runs in the forward pass, the pull mask strength and mute weight as a share of the update-mask values, and the seeds.
///

Writer mask
:   The block-local mask, reaching only the output projections of each block: the attention output and the MLP down-projection. Every other parameter of the block, the readers included, learns from the plain gradient. As with the block-local mask, each block runs twice in the forward pass; the first copy passes gradient only to the output projections, and the second to everything else. The pull mask is the focused one of (a), with the same schedule. The mask acts at the block output, so the masked gradient passes back through the last step of the block before it reaches the MLP writer, and through the MLP as well before it reaches the attention writer.

Split by label
:   Within each step, the labelled contexts move to a microbatch of their own, as in the [method-cost experiment](https://github.com/z0u/sca2/pull/427), so the focus runs on them alone. The gradients of the two microbatches add up to one update. The one-pass forms below run this way; the writer mask of E1 and the comparison runs do not.[^cost]

One-pass writer mask
:   Each block runs once, and a custom backward rule masks each output projection at its own output, position by position. The weight takes the masked gradient, and the input of the projection takes the plain one, so the backward pass costs what a plain one does. In the forward pass, this output comes before nGPT[^ngpt] normalizes it and steps the state toward it. So in the backward pass the gradient is masked after it has passed back through that step, where the writer mask of E1 masks it before. The mute holds back the part that would grow the projection output along $e_1$.

After the step
:   The one-pass writer mask, taken at the state after each step: the MLP writer at the block output, which gives it the same gradient as the writer mask of E1, and the attention writer at the state between the attention and the MLP.

Reader mask
:   Added to the one-pass writer mask: a mask on the input weights of the blocks that read slices 1 to 3, the query, key, and value projections of the attention and the up-projection of the MLP. Each block takes the focused pull mask of the slice it reads, scaled by the _reader strength_. At strength 1, it removes from its weight gradient what the pull mask removes from the writer of that slice.

[^cost]: The focus still needs the states before any mask, which the split by label keeps to the labelled contexts, a few percent of the tokens.

[^ngpt]: nGPT is the transformer variant we train: each block keeps the stream on the unit sphere, normalizing each sublayer output and stepping the state a fixed fraction of the way toward it (a quarter, with four blocks). The steps hold no weights here.

## The measurements

The measurements are those of the [masking scout](/docs/m2/masking-scout/report.py), taken on the held-out set at the end of training unless a figure shows them along training.

Expected match
:   How well the model completes the query of a context, against the answers that the examples allow; 1 is perfect. The score on an op is its expected match.

Removal
:   How far the $e_1$ edit moves the score on `difference` from its trained value toward the target null, as a share of that distance, net of the same edit along other axes. 1 is full removal.

Spill
:   The largest drop on another op under the edit, net in the same way. The D2.2 criterion is 0.02.

Alignment ($\alpha$)
:   The cosine between a state and $e_1$: 1 when the state points along $e_1$, 0 when it is at right angles to it, −1 when it points the opposite way.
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

With the readers unmasked, the labelled contexts teach each block to compute whatever helps the task, wherever it can; only the write onto the stream is held to $e_1$. Does the op still go onto the axis, and does the edit still remove it? Removal is the main measure, with spill beside it.

{curves_draw(curves_data(E1), "e1", _e1_alt)}

With only the writers masked, the op still went onto $e_1$. In the top row of the figure, the edit (dashed) took `difference` to near zero from early in training in all four runs, and the edited curve of the other ops stayed on the trained one to the end. After about epoch 250 the edit left a little more of `difference` behind than in the other conditions.

The model learned `difference` about as fast as with the block-local mask. In one run (seed 901) the HSV ops rose a little later, near epoch 140, still well within the range of plain training.

{end_table(E1, _table_caption)}

Spill ended within the criterion in all four runs, below zero in each. Removal ended below the block-local mask at three seeds: by a few hundredths at two, and by about a tenth at the third (seed 902, below every comparison run). At the fourth it ended about level. Against the mute on the backprop, removal ended about level.

We had thought the unmasked readers might learn to compute the op off the axis, where the edit cannot reach it. The lower removal and the little left behind late in training fit some of that, but most of the op still went through $e_1$. The model ended about as good at the task, with seed 901 a little lower on every op.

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

The writer mask of E1 runs every block twice, so it costs what the block-local mask costs. Can a form that runs each block once do as well, and what do lighter weights change? Two such forms ran: the one-pass writer mask and the form after the step. Removal and spill are the main measures, with the alignment by site beside them.

On stored checkpoints of an E1 run, the form after the step matched the E1 gradient on the MLP writers to float rounding. On the attention writer of block 1 it differed by about half of what the mask changes, as the one-pass form did. The rest of the E1 gradient for that writer passes through the MLP of the block.

The one-pass form also ran at three quarters and half of both the pull mask strength and the mute weight, at seeds 900 and 901 (half weights at 902 and 903 too).

{end_table(E2, _table_caption)}

Every one-pass condition at full or three-quarter weights kept spill within the criterion, at removal about as in E1. Half weights did not: one run went over the criterion and another removed less than any other run here.

{sites_draw(sites_data(E2), _e2_sites_alt, "e2")}

The one-pass writer mask leaves less on the axis than the E1 form: the op lies at most a little over half as far along $e_1$ at slice 2, and a little more spreads beyond the answers at slices 3 and 4. Masked after the step, the op lies a little further along at slice 2, short of the E1 form.

Lighter weights move more of the op onto $e_1$ at slices 3 and 4, beyond the answers too, but the other ops follow it at slice 3. At slice 2, three-quarter weights leave the op about where it was, and half weights move it about as far as the form after the step does.
"""

# %%

rf"""
## A mask on the readers (E3)

Does masking the readers too, so that a labelled context teaches them to read the op from $e_1$, place the op more firmly? The reader mask (see Scope and method) ran at strengths of a tenth, a quarter and 1, beside the one-pass writer mask at full weights, at seeds 900 and 901.

{end_table(E3, _table_caption)}

The reader mask raised removal and spill together. At a tenth, removal rose a little and one run went over the spill criterion; at a quarter, spill passed 0.1 in both runs; at full strength the edit broke every op.

{sites_draw(sites_data(E3), _e3_sites_alt, "e3")}

The stronger the reader mask, the further the answers lie along $e_1$, those of the other ops as well as of `difference`. At a quarter the other ops lie about as far as `difference` at slices 3 and 4. At full strength the answers of every op lie far along $e_1$ at every slice, slice 1 included.

When a labelled context teaches the readers to read only $e_1$, the model seems to send much of everything through $e_1$, more than the faint mute holds back.
"""

# %%

r"""
## Discussion

Masking only the writers was enough to place the op on $e_1$ in these runs, at a little less removal (E1). These runs do not say why, with the readers free, the op leaned less far along the axis at slice 2 and spread a little at slice 3.

In this model, masking what each block writes onto the stream did most of what masking the whole block did. That favors gradient routing as an update mask on a few weights. The one-pass form (E2), which masks each projection at its own output, gives up a little of the E1 alignment and keeps its removal and spill, at about the cost of a plain step. The form after the step differs from E1 only at the attention writer, and on the axis it lay between the other two.

Lighter weights and a reader mask both put more of the op on the axis, but the other ops followed in both, more than the faint mute held back. A stronger mute beside them is untried.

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
