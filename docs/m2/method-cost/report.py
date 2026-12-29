# ruff: noqa: B018
# title: The compute cost of each way of localizing

# An exploratory measurement: the compute a training step takes under each way of localizing the
# concept that the D2.3 threads have tried, on mixed batches as the runs train now and on batches split by label. The
# step costs come from XLA's cost analysis and from timing on one L40S at three model widths (experiment.py). E5 trains one recipe on split microbatches to compare with its runs on mixed batches.

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo
from mini.store import project_store
from mini.vis import light_dark, spread, themed


def fetch_json(ref: str) -> Any:
    store = project_store()
    art = store.get_refs([ref]).get(ref)
    assert art is not None, f"not published: {ref}"
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(store.get(art, Path(tmp) / "results.json")).read_text())


BODY = fetch_json(ex.RESULTS_REF)
DESIGN = BODY["design"]
WIDTHS: list[int] = DESIGN["widths"]
OURS, WIDEST = WIDTHS[0], WIDTHS[-1]
METHODS: list[dict] = DESIGN["methods"]
# REVIEW: the stored label says "update mask", as in the update-mask experiment. Renamed here because it masks the
# gradient at a state (the block output), as a backprop mask does, and that is why it costs a pass back through each
# block. Verify: `RouteSpec.block_local` in src/sca/routing.py.
RELABEL = {"Block-local update mask + mute": "Block-local backprop mask + mute"}
for m in METHODS:
    m["label"] = RELABEL.get(m["label"], m["label"])
# The methods by name, for the prose, in the stored order.
PLAIN, SCA, BP, BP_FLAT, BP_UPD, BLK, SGTM, SCA_READ, SCA_BP = (m["label"] for m in METHODS)
# Shown from the simplest method to the most involved: the plain step, the terms, the masks, the hybrids.
ORDER = (PLAIN, SCA, BP_FLAT, BP, BP_UPD, BLK, SGTM, SCA_BP, SCA_READ)
METHODS = sorted(METHODS, key=lambda m: ORDER.index(m["label"]))
KINDS = ("mixed", "labelled", "unlabelled")
SPILL_CRITERION = 0.02
"""The D2.2 criterion on spill (E5)."""


def step_of(m: dict, kind: str) -> str:
    """The key of the step *m* takes on a batch of *kind*."""
    return f"{m[kind]}@{kind}"


# --- Passes: floating-point work over that of one forward pass, with every activation stored ----------------------


def passes(width: int) -> dict[str, dict[str, float]]:
    stored = BODY["stored"][f"d{width}"]
    f = stored["forward"]["flops"]
    return {m["label"]: {k: stored[step_of(m, k)]["flops"] / f for k in KINDS} for m in METHODS}


PASSES = {w: passes(w) for w in WIDTHS}
PASS_GAP = max(
    abs(
        PASSES[OURS][m][k] / PASSES[OURS][METHODS[0]["label"]][k]
        - PASSES[WIDEST][m][k] / PASSES[WIDEST][METHODS[0]["label"]][k]
    )
    for m in PASSES[OURS]
    for k in KINDS
)  # the largest difference in cost relative to the plain step between our width and the widest


# --- Time: the steady time of a step over that of the plain step, in the same container ---------------------------


def time_ratios(width: int) -> dict[str, dict[str, float]]:
    tasks = [t for t in BODY["timed"].values() if t["width"] == width]
    out = {}
    for m in METHODS:
        out[m["label"]] = {
            k: float(np.median([t["steps"][step_of(m, k)]["ms"] / t["steps"][f"plain@{k}"]["ms"] for t in tasks]))
            for k in KINDS
        }
    return out


TIME = {w: time_ratios(w) for w in WIDTHS}
PLAIN_MS = {
    w: float(np.median([t["steps"]["plain@mixed"]["ms"] for t in BODY["timed"].values() if t["width"] == w]))
    for w in WIDTHS
}
N_TASKS = {w: sum(t["width"] == w for t in BODY["timed"].values()) for w in WIDTHS}


# --- Split batches -----------------------------------------------------------------------------------------------

PAD = BODY["padding"]
SHARE = {tag: float(np.mean([d["share"] for d in PAD["rates"][tag]])) for tag in DESIGN["rates"]}
SPLIT_PAD = max(d["split"]["pad"] for tag in DESIGN["rates"] for d in PAD["rates"][tag])
MIXED_PAD = max(d["mixed"]["pad"] for tag in DESIGN["rates"] for d in PAD["rates"][tag])


def split_cost(per_kind: dict[str, float], share: float) -> float:
    """The mean cost of a step when a share *share* of the batches is labelled and the rest unlabelled."""
    return share * per_kind["labelled"] + (1 - share) * per_kind["unlabelled"]


def one(x: float) -> str:
    return f"{x:.1f}"


def times(x: float) -> str:
    return f"{x:.2f}×"


# --- Figure ------------------------------------------------------------------------------------------------------

RULE = ("#555", "#bbb")
GHOST = ("#bbb", "#555")
MIXED_INK = ("#08519c", "#9ecae1")
SPLIT_INK = ("#bf812d", "#dfc27d")
WIDTH_MARK = {64: "o", 256: "s", 1024: "D"}


@memo
def cost_draw(alt_text: str, caption: str) -> str:
    @themed(name="method-cost", alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        fig, (ax_p, ax_t) = plt.subplots(1, 2, figsize=(6.6, 4.4), layout="constrained", sharey=True)
        fig.get_layout_engine().set(wspace=0.01)
        labels = [m["label"] for m in METHODS]
        y = np.arange(len(labels))[::-1]
        q = SHARE["r2"]
        for ax in (ax_p, ax_t):  # a rule between rows, so each method can be followed across both panels
            for b in y[1:] + 0.5:
                ax.axhline(b, color=light_dark(*GHOST), lw=0.4, zorder=0)
        pm = [PASSES[WIDEST][lab]["mixed"] for lab in labels]
        ps = [split_cost(PASSES[WIDEST][lab], q) for lab in labels]
        ax_p.barh(y + 0.18, pm, height=0.34, color=light_dark(*MIXED_INK), label="mixed batches")
        ax_p.barh(y - 0.18, ps, height=0.34, color=light_dark(*SPLIT_INK), label="split by label")
        for x in (3, 4, 5, 6):
            ax_p.axvline(x, color=light_dark(*GHOST), lw=0.4, zorder=0)
        ax_p.set_xlim(0, 6.5)
        ax_p.set_xlabel("pass units per step", fontsize=7)
        ax_p.set_yticks(y, labels, fontsize=6.5)
        ax_p.set_title(f"work, width {WIDEST}, activations stored", fontsize=7)
        ax_p.legend(fontsize=6, frameon=False, loc="lower right")
        ax_t.axvline(1, color=light_dark(*RULE), lw=0.6, zorder=0)
        for w in WIDTHS:
            tm = [TIME[w][lab]["mixed"] for lab in labels]
            ts = [split_cost(TIME[w][lab], q) for lab in labels]
            ax_t.scatter(tm, y + 0.18, s=12, marker=WIDTH_MARK[w], color=light_dark(*MIXED_INK), linewidths=0,
                         label=f"width {w}")  # fmt: skip
            ax_t.scatter(ts, y - 0.18, s=12, marker=WIDTH_MARK[w], facecolors="none",
                         edgecolors=light_dark(*SPLIT_INK), linewidths=0.8)  # fmt: skip
        ax_t.set_xlim(0.5, 2.3)
        ax_t.set_xlabel("time per step, relative to the plain step", fontsize=7)
        ax_t.set_title("time on an L40S, as built", fontsize=7)
        ax_t.legend(fontsize=6, frameon=False, loc="upper right")
        for ax in (ax_p, ax_t):
            ax.tick_params(labelsize=6)
        return fig

    return _plot()


def cost_figure() -> str:
    q = SHARE["r2"]
    alt = f"""
        Two panels side by side, one row per method, nine methods from the plain step at the top, through the loss terms
        and the masks, to the hybrids of terms and masks at the bottom, with a faint rule between rows. Left: horizontal
        bars of the work per step in pass units (one unit is the work of one forward pass), at width
        {WIDEST} with every activation stored, an upper bar for mixed batches and a lower bar for batches split by label
        with 1 in {1 / q:.0f} batches labelled. On mixed batches the plain step, the loss terms, the unfocused backprop
        mask and the loss terms with a backprop pull mask take three units; the focused backprop mask four; the
        block-local backprop mask, SGTM and the loss terms with a reader mask five; the focused backprop mask with an
        update mute six. Split by label, every method takes about three, except the block-local backprop mask at about
        four. Right: the time per step over the time of the plain step on an L40S at widths {OURS}, 256 and {WIDEST}
        (three marker shapes), filled for mixed batches and open for split ones. Mixed, the methods with extra units
        take from about 1.2 to about 2 times the plain step; split, all but the block-local backprop mask fall to
        about one.
    """
    return cost_draw(
        alt,
        f"""
        **The cost of a training step under each method**, simplest method first. Left: floating-point work per step
        in pass units, the work of one forward pass (XLA cost analysis), at width {WIDEST}, with every activation stored for the backward pass. Upper bar
        of each pair: on mixed batches, as the runs train now. Lower bar: on batches split by label, the mean over a stream in which
        1 in {1 / q:.0f} batches is labelled (the 1 in 2 label rate). Right: steady time per step over that of the
        plain step in the same container, on one L40S, as the steps are built (blocks recomputed in the backward
        pass, SGTM excepted), at three widths; filled markers mixed, open markers split.
        """,
    )


def mixed_table() -> str:
    """Passes per step with activations stored, and time per step over the plain step at each width, mixed."""
    head = "| method | units | " + " | ".join(f"width {w}" for w in WIDTHS) + " |\n"
    head += "|---|--:|" + "--:|" * len(WIDTHS) + "\n"
    rows = [
        f"| {m['label']} | {one(PASSES[WIDEST][m['label']]['mixed'])} | "
        + " | ".join(times(TIME[w][m["label"]]["mixed"]) for w in WIDTHS)
        + " |"
        for m in METHODS
    ]
    return head + "\n".join(rows)


def split_table() -> str:
    """Passes per step on each kind of split batch, and the time of a split stream over the plain step."""
    q = SHARE["r2"]
    head = "| method | labelled | unlabelled | " + " | ".join(f"width {w}" for w in WIDTHS) + " |\n"
    head += "|---|--:|--:|" + "--:|" * len(WIDTHS) + "\n"
    rows = [
        f"| {m['label']} | {one(PASSES[WIDEST][m['label']]['labelled'])} | "
        f"{one(PASSES[WIDEST][m['label']]['unlabelled'])} | "
        + " | ".join(times(split_cost(TIME[w][m["label"]], q)) for w in WIDTHS)
        + " |"
        for m in METHODS
    ]
    return head + "\n".join(rows)


EQ = BODY["equivalence"]
EQ_ROWS = {
    "plain": "Plain step (rounding alone)",
    "sca": "Loss terms (SCA recipe)",
    "bp-focus-mute": "Backprop mask, focused, directional mute",
    "blk-focus-mute": "Block-local backprop mask + mute",
    "bp-wrong": "Backprop recipe, plain step on the labelled microbatch",
}
EQ_SPLIT = max(EQ[k]["rel"] for k in ("sca", "bp-focus-mute", "blk-focus-mute"))


def sci(x: float) -> str:
    """A small number as a power of ten, for a table."""
    m, e = f"{x:.1e}".split("e")
    return f"{m} × 10<sup>{int(e)}</sup>".replace("-", "−")


def equiv_table() -> str:
    head = "| recipe | whole gradient | largest weight array |\n|---|--:|--:|\n"

    def cells(k: str, label: str) -> list[str]:
        out = [label, sci(EQ[k]["rel"]), sci(EQ[k]["worst"])]
        if k == "bp-wrong":  # the reference difference, muted so it reads apart from the recipes
            out = [f'<span style="opacity: 0.55">{c}</span>' for c in out]
        return out

    rows = ["| " + " | ".join(cells(k, label)) + " |" for k, label in EQ_ROWS.items()]
    return head + "\n".join(rows)


def by_label(label: str) -> dict:
    (m,) = [m for m in METHODS if m["label"] == label]
    return m


# %%

rf"""
# The compute cost of each way of localizing

/// tip |
<!-- lede -->
On the batches our runs train on, which mix labelled and unlabelled contexts, the loss terms cost what a plain training step costs. Most masks cost one or two pass units more, up to about twice the plain step. Split the batches by label, and every method we tried comes back to about the plain cost except the block-local backprop mask. Trained on batches split this way, the best backprop recipe ended where it did on mixed batches.
///

On our corpus the split loses nothing to padding.[^padding] If we split within each optimizer step, by microbatch (a slice of the batch whose gradient is summed with the others before the update), the update is the same as on the mixed batch.

[^padding]: Padding: empty slots left at the end of a window when the contexts don't fill it.


If the D2.3 methods all localized about as well, the cost of a training step could decide between them. They are
(a) the anchor terms in the loss,
(b) backprop masks, which act on the gradient at the states as it flows back through the stream,
(c) update masks, which act on the gradient of particular weights (SGTM is one), and
(d) hybrids of the terms with a mask.
The difference between (b) and (c) sets most of the cost below.

The [update-mask](#ref-update-mask) experiment has a block-local mask, which masks the gradient at each block output for the weights of that block alone. We count it as a backprop mask, since it acts on the gradient at the states.

Some methods run the model forward or backward more than once per step, so we count the work in each step analytically, from the compiled program, as well as timing it.

Only the last section trains models. Each method builds its training step as the runs build it ([masking-scout](#ref-masking-scout), [mask-push](#ref-mask-push), [update-mask](#ref-update-mask)), compiled on a batch of the recipe shape. We also build the step each method would take on an all-labelled batch and on an all-unlabelled one, to see what splitting by label would save.

## Observations

- [Work per step on mixed batches (E1)](#work-per-step-on-mixed-batches-e1): the loss terms and the unfocused backprop mask cost the same three pass units as a plain step (a pass unit is the work of one forward pass). The focused backprop mask adds one. Some methods keep the update from labelled contexts apart from the rest; each of these runs the backward pass twice, for five or six units. The block-local backprop mask also takes five, because it sends two gradients back through each block.
- [Time per step (E2)](#time-per-step-e2): once the recompute in the built steps is counted,[^recompute] the time follows the units, from about 1.2 to about 2 times the plain step. SGTM alone skips the recompute, so it looks cheaper than it is at the widest model. At our own small width, every method costs a little more relative to the plain step.
- [Split batches (E3)](#split-batches-e3): on a batch that is all labelled or all unlabelled, every update mask acts after a single backward pass, so every method but the block-local backprop mask takes three units on either kind. The focused backprop mask takes its extra pass only on the rare labelled batch. Packing whole contexts loses nothing on our corpus.
- [The same update from split microbatches (E4)](#the-same-update-from-split-microbatches-e4): split one step into microbatches by label, and their summed gradients match the gradient of the mixed step to within float rounding, for the SCA recipe, the best backprop recipe and the best block-local recipe.
- [Training on split microbatches (E5)](#training-on-split-microbatches-e5): trained this way for a full run, the best backprop recipe ended about where it did on mixed batches, in removal, spill and learning, at four seeds.

[^recompute]: Recompute: rather than storing each block's activations for the backward pass, the step runs the block forward again when it needs them. This saves memory at the cost of extra work.

## Scope and method

This is an exploratory measurement of the cost of one training step, with no preregistration and no gate. It says nothing about how well a method localizes, since the question assumes they all do about equally well; E5 checks only that splitting by label leaves one recipe where it was. It leaves out the cost of scoring and of the edit, which is the same for every method.

Every step runs on one synthetic batch of the recipe shape: 64 windows of {DESIGN["block"]} tokens, each holding {DESIGN["block"] // DESIGN["context_len"]} whole contexts of {DESIGN["context_len"]} tokens, with attention kept within each context as in the recipe. A mixed batch has 1 in {1 / DESIGN["label_share"]:.0f} contexts labelled, the share at the 1 in 2 label rate of the scout runs. No step depends on the values in a batch, so a synthetic batch costs what a real one does.

We time each step at the recipe width ({OURS}) and at two wider models of the same depth (256 and {WIDEST}), where the matrix products take more of the step.

Pass units
:   Work of a step in units of one forward pass, so a step of three units does three times the arithmetic of one forward pass. We take the floating-point work from XLA's count of the compiled step and divide by that of one forward pass. A plain step takes about three: one forward pass, and a backward pass about twice its size. We count with every activation stored for the backward pass. The counts barely change with width, since every extra pass is a whole pass of the model: divided by the count of the plain step, each count at width {OURS} is within {PASS_GAP:.2f} of the same count at width {WIDEST}. So we give the counts at width {WIDEST} alone.

Time per step
:   Time of a step relative to the plain step in the same container. We take the median over {DESIGN["repeats"]} runs of {DESIGN["scan"]} steps in one dispatch, as the training loop dispatches them, after a warm-up. The steps run as built. Every step but the SGTM step recomputes each block in the backward pass in place of storing its activations, which adds about one forward pass to each pass back. SGTM is the exception only because the masking scout wrote its forward pass separately (it switches heads and units on and off at each position), and that code stores its activations; nothing in the method needs it. The recipe width ran in {N_TASKS[OURS]} containers; the others in one each.

Removal and spill
:   The measures of the D2.2 edit of e₁, as the [mask-push](#ref-mask-push) experiment takes them (E5 only). Removal is the share of `difference` the edit takes away, net of the same edit along reference directions; spill is the largest net drop on another op. The D2.2 criterion asks for spill under {SPILL_CRITERION}.

Split batches
:   Every batch all labelled or all unlabelled. A split step is the step a method would take on such a batch. For an update mask, that means one backward pass and then the mask on the update. Where a method treats every context in a batch the same way, its split step is the plain step, plus the anti term or the mute if the method keeps them. The cost of a split stream is the mean over a stream with the same share of labelled contexts as the mixed one.

"""

# %%

rf"""
## Work per step on mixed batches (E1)

The left panel of the figure shows the work per step in pass units, with the upper bar of each pair for mixed batches, as the runs train now.

{cost_figure()}

The plain step, the loss terms and the two masks that need only a multiply on the way back all take about three units. The loss terms read one coordinate of each state, which adds almost no work ({times(PASSES[WIDEST][SCA]["mixed"] / PASSES[WIDEST][PLAIN]["mixed"])} the plain step). The unfocused backprop mask scales the gradient at each slice, which is about as cheap.

The focused backprop mask takes a fourth unit, for an extra forward pass. It places the mask by how far each state leans toward e₁, and gets those states from a separate forward pass with no gradient, before the pass that trains.

The update masks on mixed batches take five units. SGTM, the reader mask beside the loss terms, and the update mute all keep the update from labelled contexts apart from the rest. So the step runs the backward pass twice through one forward pass, masks one part, and then adds them. The focused backprop mask with an update mute pays both costs, for six.

The block-local backprop mask takes five units for a different reason. It masks the gradient at each block output, but only for the weights of that block, and most of those weights reach the output through attention and the MLP (the feed-forward half of a block). So the masked gradient travels back through the whole block.

The unmasked gradient travels back through the block too, on its way to the blocks before it. So each block runs backward twice, and the focus adds its forward pass on top.

The counts are about the same at every width we compiled, because every extra pass is a whole pass of the model and grows with it.
"""

# %%

rf"""
## Time per step (E2)

The right panel shows the time of each step relative to the plain step (filled markers), on one L40S, with the steps built as the runs build them.

At width {WIDEST} the time follows the units once the recompute is counted. Recompute adds about one forward pass to each backward pass, so the plain step takes about four units (three plus one), a method with two backward passes about seven (five plus two), and the focused backprop mask about five.

The times match: {times(TIME[WIDEST][BP]["mixed"])} the plain step for the focused backprop mask, {times(TIME[WIDEST][SCA_READ]["mixed"])} for the loss terms with a reader mask, and {times(TIME[WIDEST][BP_UPD]["mixed"])} for the focused mask with an update mute. SGTM looks cheaper ({times(TIME[WIDEST][SGTM]["mixed"])}) only because its separately written forward pass stores its activations in place of recomputing them. Counted like the rest (the left panel), it costs what the other update masks cost.

At our own width the plain step takes {PLAIN_MS[OURS]:.1f} ms, much of it spent launching many small operations. The masks and terms add small operations of their own, so every method costs a little more there relative to the plain step than at width {WIDEST} (the loss terms {times(TIME[OURS][SCA]["mixed"])}). SGTM costs much more there ({times(TIME[OURS][SGTM]["mixed"])}), since its forward pass switches heads and units on and off at every position.

The table gives the units (activations stored, width {WIDEST}) and the times at each width.

{mixed_table()}

/// caption
Work and time per step on mixed batches. Units: pass units per step at width {WIDEST}, every activation stored. Width columns: time per step over that of the plain step, as built, at each width. The figure above draws the same numbers.
///

Leaving SGTM aside, the ranking is the same at every width: the loss terms and the unfocused backprop mask cost about what the plain step costs, the focused backprop mask about a fifth more, and the methods with two backward passes or a doubled block close to twice as much.
"""

# %%

rf"""
## Split batches (E3)

The lower bars and open markers in the figure show each method on a stream of split batches, 1 in {1 / SHARE["r2"]:.0f} of them labelled.

On a batch that is all one kind, an update mask has no two parts to keep apart: it masks the whole update after one backward pass, or leaves it alone. So SGTM, the reader mask, and the update mute all take three units on either kind of batch. (In the table, split SGTM times come out below the plain step because its steps store their activations, as in E2.)

The focused backprop mask still reads the states first on a labelled batch, but an unlabelled batch needs no focus, so its extra pass comes once in {1 / SHARE["r2"]:.0f} steps. At the 1 in 50 rate of the fixed labels experiment it would come once in about {round(1 / SHARE["r50"], -1):.0f}.

The table gives the units on each kind of batch (activations stored, width {WIDEST}) and the time of a split stream at each width, relative to the plain step.

{split_table()}

/// caption
Work and time per step on batches split by label. Labelled and unlabelled: pass units per step on each kind of batch, at width {WIDEST}, every activation stored. Width columns: time of a split stream, 1 in {1 / SHARE["r2"]:.0f} batches labelled, over that of the plain step. The figure above draws the same numbers.
///

The block-local backprop mask still runs each block backward twice on every batch, so it takes about four units on split batches, against five on mixed ones. Its focus pass comes only on the labelled batches. Its mask acts on the gradient at the states, so it can't wait for one backward pass and then act on the weight gradients, as an update mask does.

On a labelled batch the mask needs the second pass. On an unlabelled batch the mute needs it, since this mute also acts on the gradient at the states, where the update mute acts on the weight gradients.

<!-- REVIEW: the split reader-mask step masks the whole update of a labelled batch, the loss terms included, where the mixed step keeps the terms off the mask. The terms on slices 2 to 4 reach the readers of the slice before, so the two steps differ slightly on labelled batches. Verify: `_one_pass_masked("readers", terms=True)` in experiment.py; a two-pass version would cost five passes on the labelled batches alone. -->
The split step of the loss terms with a reader mask differs a little from the mixed one: it masks the gradient of the loss terms on the readers along with the task gradient, where the mixed step leaves the terms unmasked. Keeping them unmasked would cost two backward passes again, but only on labelled batches.

Splitting by label means packing whole contexts into the windows, where the runs now take windows at random offsets that can cut a context short. Every context in our corpus is {DESIGN["context_len"]} tokens long, so {DESIGN["block"] // DESIGN["context_len"]} fill a window, and packing the two kinds apart leaves at most one partly filled window of each (less than {SPLIT_PAD:.3%} of the slots, at every label rate).

On text whose contexts vary in length, packing would leave some room at the end of each window, but about as much whether the batches are split or not.
"""

# %%

rf"""
## The same update from split microbatches (E4)

A split stream of whole batches would change what the optimizer sees: a labelled batch now and then, where the runs now see a few labelled contexts in every batch. We have not tested that.

A large run builds each optimizer step from many microbatches,[^microbatches] and the split can happen there instead. Each microbatch holds one kind of context and takes the cheap step built for its kind; its gradient is masked on the spot, then summed with the others into one update. Attention stays within a context, so the sum should equal the gradient of the mixed step, and the optimizer would take the same update.

[^microbatches]: Microbatches: slices of one batch whose gradients are summed before the optimizer step. This happens with gradient accumulation (one device, slices in turn) or with data-parallel replicas (copies of the model on several devices, each taking its own slice).

The check takes one mixed batch of {DESIGN["batch"]} windows at our own width, {DESIGN["n_lab_windows"]} of them holding only labelled contexts. We compare the gradient of the mixed step with the sum of the microbatch gradients, each weighted by its share of the tokens. The microbatches take the split steps of E3.

The anchor term is a mean over the labelled contexts, which all sit in the labelled microbatch, so that microbatch takes the pull at its usual weight divided by its share of the tokens.

<!-- No figure: the table has four rounding-sized values and one control two to five orders of magnitude larger; a chart would show only that one bar. -->

{equiv_table()}

/// caption
Size of the difference between the gradient of the mixed step and the gradient summed over split microbatches, over the size of the mixed gradient: over every weight, and for the single weight array where it is largest. The second column is there because a difference confined to a few weights could hide in the first. The plain step gives the size of float rounding alone. The last row, in gray, is a reference: it takes the plain step on the labelled microbatch in place of the backprop recipe, as a difference the check would catch.
///

In the table, compare each recipe with the plain row. For all three the difference is as small as for the plain step, so it comes from rounding alone (the sums are taken in a different order). Leaving the mask off the labelled microbatch, by contrast, moves the gradient by about {EQ["bp-wrong"]["rel"]:.0%} overall, and by much more on the weights it touches most.

<!-- REVIEW: the timings of E1 to E3 ran before the steps without a mute (`bp-focus`, `bp-flat`, `blk-focus`) stopped passing a symmetric 0.005 push; that changes one multiply on the way back and nothing in the cost, but it would have spoiled this check, so the check runs on the corrected steps. Verify: `_routed` in experiment.py. -->
So a run could take the cheap split steps without changing its training, as long as it splits the microbatches within a step and not the steps themselves. At our own size this would likely cost something, since two small dispatches take longer than one; we did not time it. Where a step is already built from many microbatches, it should cost nothing more.
"""

# --- Training on split microbatches (E5) ---------------------------------------------------------------------------

TRAINED = fetch_json(ex.TRAIN_RESULTS_REF)
OPS: list[str] = TRAINED["ops"]
D = OPS.index(TRAINED["anchored_op"])
OTHER = [o for o in range(len(OPS)) if o != D]
SPLIT_RUNS = sorted(TRAINED["runs"].values(), key=lambda r: r["model_seed"])
MIXED_KIND = "push-out-faint-flat-r2"
MIXED_RUNS = sorted(
    (r for r in fetch_json(ex.mp.RESULTS_REF)["runs"].values() if r["kind"] == MIXED_KIND),
    key=lambda r: r["model_seed"],
)
assert [r["model_seed"] for r in MIXED_RUNS] == [r["model_seed"] for r in SPLIT_RUNS] == list(ex.TRAIN_SEEDS)


def edit_measures(axes: dict) -> dict[str, float]:
    """The D2.2 measurements of the e₁ edit from the axis scoring of one run, as the mask-push experiment takes them."""
    drop, clean, null = np.array(axes["drop"]), np.array(axes["clean"]), np.array(axes["null"])
    net = drop[0] - np.median(drop[1:], axis=0)  # (doses, ops)
    way = clean[D] - null[D]
    return {
        "difference": float(clean[D]),
        "removal": float(net[-1, D] / way),
        "raw removal": float(drop[0, -1, D] / way),
        "baseline": float(np.median(drop[1:], axis=0)[-1, D] / way),
        "task": float(clean[OTHER].mean()),
        "spill": float(net[:, OTHER].max()),
    }


def reach_epoch(run: dict, level: float = 0.6) -> float:
    """The first recorded epoch at which expected match on `difference` (held-out sample) reaches *level*."""
    e = np.asarray(run["traj"]["eem_per_op"])[:, D]
    hit = np.flatnonzero(e >= level)
    return float(run["traj"]["epoch"][hit[0]]) if len(hit) else float("nan")


TRAIN_ARMS = {"mixed batches": MIXED_RUNS, "split microbatches": SPLIT_RUNS}
MEASURED = {
    arm: [edit_measures(r["axes"]) | {"reach": reach_epoch(r)} for r in runs] for arm, runs in TRAIN_ARMS.items()
}
WITHIN = {arm: sum(m["spill"] < SPILL_CRITERION for m in ms) for arm, ms in MEASURED.items()}
# The labelled lines of a split step: per step on average, and how many waited for the next step.
_traj = [r["traj"] for r in SPLIT_RUNS]
_steps_per_epoch = _traj[0]["step"][0] / _traj[0]["epoch"][0]
LINES_PER_STEP = float(np.mean([np.mean(t["split_lines"]) for t in _traj]) / _steps_per_epoch)
WAITED_SHARE = float(
    np.sum([np.sum(t["split_waited"]) for t in _traj]) / np.sum([np.sum(t["split_lines"]) for t in _traj])
)
MOST_WAITING = int(max(max(t["split_most_waiting"]) for t in _traj))


def train_table() -> str:
    keys = (("removal", "removal ↑"), ("raw removal", "raw removal"), ("baseline", "other axes"), ("spill", "spill ↓"), ("task", "task"),
            ("reach", "`diff` by epoch"))  # fmt: skip
    head = "| training | " + " | ".join(h for _, h in keys) + " |\n|---|" + "--:|" * len(keys) + "\n"
    rows = [
        f"| {arm} ({len(ms)} runs) | "
        + " | ".join(spread([m[k] for m in ms], ".0f" if k == "reach" else ".2f") for k, _ in keys)
        + " |"
        for arm, ms in MEASURED.items()
    ]
    return head + "\n".join(rows)


@memo
def train_draw(alt_text: str, caption: str) -> str:
    @themed(name="method-cost-train", alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.0), layout="constrained")
        arms = list(MEASURED)
        inks = (MIXED_INK, SPLIT_INK)
        for ax, key, title in zip(axes, ("removal", "spill"), ("removal (higher is better)", "spill (lower is better)"), strict=True):  # fmt: skip
            if key == "spill":
                ax.axvline(SPILL_CRITERION, color=light_dark(*RULE), lw=0.6, ls="--", zorder=0)
                ax.text(SPILL_CRITERION, 1.45, " criterion", fontsize=6, va="center", color=light_dark(*RULE))
            for i, (arm, ink) in enumerate(zip(arms, inks, strict=True)):
                for m in MEASURED[arm]:
                    ax.scatter(m[key], 1 - i, s=16, color=light_dark(*ink), alpha=0.8, linewidths=0)
            ax.set_yticks([1, 0], arms if key == "removal" else ["", ""], fontsize=6.5)
            ax.set_ylim(-0.6, 1.6)
            ax.set_title(title, fontsize=7)
            ax.tick_params(labelsize=6)
        return fig

    return _plot()


def train_figure() -> str:
    return train_draw(
        f"""
        Two panels side by side, each with two rows of four dots, one dot per run: the upper row for runs trained on
        mixed batches, the lower for runs trained on microbatches split by label. Left: removal by the e₁ edit, from
        about 0.8 to 0.9 in both rows, overlapping. Right: spill on the other ops, from about −0.01 to 0.03, with a
        dashed line at the D2.2 criterion of {SPILL_CRITERION}; {WITHIN["mixed batches"]} mixed runs and
        {WITHIN["split microbatches"]} split runs lie left of it.
        """,
        """
        **The same recipe trained on mixed batches and on split microbatches.** One dot per run, seeds 900 to 903.
        Left: removal, the share of `difference` the e₁ edit takes away, net of reference directions. Right: spill,
        the largest net drop on another op under the edit; dashed line, the D2.2 criterion.
        """,
    )


# %%

rf"""
## Training on split microbatches (E5)

Does a run trained on split microbatches end where a run on mixed batches does? E4 checked one step. Here we train for the full {ex.ms.EPOCHS} epochs on split microbatches, using the best backprop recipe of the [mask-push](#ref-mask-push) experiment: the focused mask with its flat faint directional mute. We compare these runs with the runs of that experiment on mixed batches, at the same four seeds. We look mainly at removal, with spill beside it.

Each step moves the labelled contexts of its batch into a microbatch of their own, one context per row with room for {ex.SPLIT_ROWS}, and blanks their places in the windows. A step held about {LINES_PER_STEP:.0f} labelled contexts on average. When more came than fit, the extra waited for the next step; that happened to {WAITED_SHARE:.2%} of them, never more than {MOST_WAITING} at once.

{train_figure()}

The runs ended about the same (figure above): removal over the same range, and spill within the D2.2 criterion in {WITHIN["mixed batches"]} mixed runs and {WITHIN["split microbatches"]} split runs of four. The table adds the score on the other ops, and how soon each run learned `difference`.

{train_table()}

/// caption
End of training, median with the extremes over four runs. Removal: share of `difference` the edit takes away, net of reference directions; raw removal: before that netting; other axes: the median share taken by the same edit along reference directions. Spill: largest net drop on another op under the edit (D2.2 criterion {SPILL_CRITERION}). Task: score on the other ops before the edit. `diff` by epoch: first epoch at which the score on `difference` reached 0.6.
///

Raw removal came out higher on split microbatches in every run. But the same edit along reference directions also took more of `difference` in three of the split runs, up to about twice as much, so net removal ended about the same. Four runs a side can't say whether that difference is real.

In exact arithmetic, the split runs would have followed the mixed ones step for step, except where a context waited. In floats the sums come out in a different order, and small differences grow over a long run, so each seed ends in a different place on the two kinds of batch. The differences we saw fit the spread between seeds, so for this recipe the split training looks like a fair stand-in for the mixed one.
"""

# %%

r"""
## Discussion

If the methods localized equally well, the loss terms would be the cheapest way to train, at the cost of a plain step on any batch. The unfocused backprop mask and the loss terms with a backprop pull mask cost about the same. Everything else costs a unit or two more on the mixed batches we train on now.

Most of that extra cost comes from how the steps are built. On split batches it mostly disappears (E3), and splitting the microbatches within each step leaves the update as it is (E4), so a run could take the cheap steps without changing its training. The extra cost could also shrink on mixed batches, in the two ways below, though we have not built or timed either.

The focused mask acts only on the way back, so its focus could come from the states of the training forward pass, which are known before the backward pass starts.

Attention stays within a context, so each weight gradient is a sum over contexts. One backward pass could keep two sums at each weight, one over the labelled contexts and one over the rest, giving both parts of an update mask. The only extra work would be a second weight gradient on the weights the mask touches. That second gradient also needs memory while the pass runs, as much as those weights take. This is less than the optimizer already keeps: two running averages for every weight.

The block-local backprop mask would keep about one extra pass, because it sends two different gradients back through each block. A custom optimizer would not help, since it sees only the finished weight gradients. The masked gradients of the weights inside a block need their own pass back through it. The output matrix of each block is the exception: its gradient comes straight from the gradient at the block output, so a mask there acts on weights, as an update mask does.

A block-local mask limited to those matrices would cost a plain step on split batches. We have not tested whether it would localize as well.

On real text, where a label might mark a passage within a longer document, splitting by label would mean cutting documents at the labels. The labelled part could keep the unlabelled text before it as context, with the gradient from that text masked out entirely. Labels on real documents may also be coarse, such as one label for a whole book, so a labelled window may hold none of the concept. The [SCA paper](https://arxiv.org/abs/2512.12469) of the first milestone found the method robust to label noise, which suggests coarse labels may be enough.
"""

# %%

r"""
## References

<a id="ref-masking-scout"></a>[masking-scout](/docs/m2/masking-scout/report.py)
:   On our task, SGTM and gradient routing on e₁ both localize the op; the best backprop mask focuses on the positions and slices that lean most toward e₁ and holds the embedding table off it.

<a id="ref-mask-push"></a>[mask-push](/docs/m2/mask-push/report.py)
:   A faint directional mute of the e₁ gradient on unlabelled contexts, flat over slices and training, keeps other ops off e₁ beside the focused backprop mask; an update mute on the writers does about as well on the scores.

<a id="ref-update-mask"></a>[update-mask](/docs/m2/update-mask/report.py)
:   A block-local form of the focused backprop mask, on the weights of each block alone, places the op as well, and with a per-block mute it keeps spill about as low as the flat mute of the mask-push experiment.

<a id="ref-fixed-labels"></a>[fixed labels](/docs/m2/fixed-labels/report.py)
:   The anchor holds with one label draw fixed per run at label rates down to 1 in 50.
"""
