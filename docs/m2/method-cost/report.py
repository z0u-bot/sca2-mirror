# ruff: noqa: B018
# title: The compute cost of each way of localizing

# An exploratory measurement, with no training: the compute a training step takes under each way of localizing the
# concept that the D2.3 threads have tried, on mixed batches as the runs train now and on batches split by label. The
# step costs come from XLA's cost analysis and from timing on one L40S at three model widths (experiment.py).

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo
from mini.store import project_store
from mini.vis import light_dark, themed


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
KINDS = ("mixed", "labelled", "unlabelled")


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
        fig, (ax_p, ax_t) = plt.subplots(1, 2, figsize=(6.6, 3.4), layout="constrained", sharey=True)
        labels = [m["label"] for m in METHODS]
        y = np.arange(len(labels))[::-1]
        q = SHARE["r2"]
        pm = [PASSES[WIDEST][lab]["mixed"] for lab in labels]
        ps = [split_cost(PASSES[WIDEST][lab], q) for lab in labels]
        ax_p.barh(y + 0.18, pm, height=0.34, color=light_dark(*MIXED_INK), label="mixed batches")
        ax_p.barh(y - 0.18, ps, height=0.34, color=light_dark(*SPLIT_INK), label="split by label")
        for x in (3, 4, 5, 6):
            ax_p.axvline(x, color=light_dark(*GHOST), lw=0.4, zorder=0)
        ax_p.set_xlim(0, 6.5)
        ax_p.set_xlabel("forward passes per step", fontsize=7)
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
        Two panels side by side, one row per method, nine methods from the plain step at the top to the loss terms
        with a backprop pull mask at the bottom. Left: horizontal bars of the work per step in forward passes, at width
        {WIDEST} with every activation stored, a dark bar for mixed batches and a light bar for batches split by label
        with 1 in {1 / q:.0f} batches labelled. On mixed batches the plain step, the loss terms, the unfocused backprop
        mask and the loss terms with a backprop pull mask take three passes; the focused backprop mask four; the
        block-local update mask, SGTM and the loss terms with a reader mask five; the focused backprop mask with an
        update mute six. Split by label, every method takes about three, except the block-local update mask at about
        four. Right: the time per step over the time of the plain step on an L40S at widths {OURS}, 256 and {WIDEST}
        (three marker shapes), filled for mixed batches and open for split ones. Mixed, the methods with extra passes
        take from about 1.2 to about 2 times the plain step; split, all but the block-local update mask fall to
        about one.
    """
    return cost_draw(
        alt,
        f"""
        **The cost of a training step under each method.** Left: floating-point work per step over that of one
        forward pass (XLA cost analysis), at width {WIDEST}, with every activation stored for the backward pass. Dark:
        on mixed batches, as the runs train now. Light: on batches split by label, the mean over a stream in which
        1 in {1 / q:.0f} batches is labelled (the 1 in 2 label rate). Right: steady time per step over that of the
        plain step in the same container, on one L40S, as the steps are built (blocks recomputed in the backward
        pass, SGTM excepted), at three widths; filled markers mixed, open markers split.
        """,
    )


def mixed_table() -> str:
    """Passes per step with activations stored, and time per step over the plain step at each width, mixed."""
    head = "| method | passes | " + " | ".join(f"width {w}" for w in WIDTHS) + " |\n"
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


def by_label(label: str) -> dict:
    (m,) = [m for m in METHODS if m["label"] == label]
    return m


# The methods by name, for the prose.
PLAIN, SCA, BP, BP_FLAT, BP_UPD, BLK, SGTM, SCA_READ, SCA_BP = (m["label"] for m in METHODS)

# %%

rf"""
# The compute cost of each way of localizing

/// tip |
<!-- lede -->
Today labelled and unlabelled contexts share a batch. On such batches the loss terms cost what a plain training step costs. Most of the masks take one or two extra passes through the model, up to about twice the plain step. If we split the batches by label, every method we tried comes back to about the plain cost except the block-local update mask. On our corpus the split loses nothing to padding.[^padding]

[^padding]: Padding: empty slots left at the end of a window when the contexts don't fill it.
///

The D2.3 threads have tried several ways of placing the concept on e₁: the anchor terms in the loss, masks on the gradient as it flows back through the stream (backprop masks), masks on the updates of particular weights (update masks, SGTM among them), and hybrids of the loss terms with a mask. If they all localized about as well, the cost of a training step could decide between them. Some of them run the model forward or backward more than once per step. So we count the work in each step, and we time it.

Nothing here trains a model. Each method builds its training step the way the runs build it ([masking-scout](#ref-masking-scout), [mask-push](#ref-mask-push), [update-mask](#ref-update-mask)). We compile that step on a batch of the recipe shape. We also build the step each method would take on an all-labelled batch and on an all-unlabelled one. That shows what splitting the batches by label would save.

## Observations

- [Passes per step on mixed batches (E1)](#passes-per-step-on-mixed-batches-e1): counted in forward passes, the loss terms and the unfocused backprop mask cost the same three passes as a plain step. The focused backprop mask adds a forward pass. Each method that keeps the update from labelled contexts apart from the update from the rest runs the backward pass twice, for five or six passes.
- [Time per step (E2)](#time-per-step-e2): the time follows the count of passes, from about 1.2 to about 2 times the plain step, once we count the recompute in the built steps.[^recompute] SGTM alone skips the recompute, so it looks cheaper than it is at the widest model. At our own small width, every method costs a little more relative to the plain step than at the widest.
- [Split batches (E3)](#split-batches-e3): on a batch that is all labelled or all unlabelled, every update mask acts after a single backward pass. So every method but the block-local one takes three passes on either kind. The focused backprop mask takes its extra pass only on the rare labelled batch. Packing whole contexts loses nothing on our corpus, labelled or not.

[^recompute]: Recompute: rather than storing each block's activations for the backward pass, the step runs the block forward again when it needs them. This saves memory at the cost of extra work.

## Scope and method

This is an exploratory measurement, with no preregistration and no gate. It covers the cost of one training step. It says nothing about how well a method localizes, since the question assumes they all do about equally well. It leaves out the cost of scoring and of the edit, which is the same for every method.

Every step runs on one synthetic batch of the recipe shape: 64 windows of {DESIGN["block"]} tokens. Each window holds {DESIGN["block"] // DESIGN["context_len"]} whole contexts of {DESIGN["context_len"]} tokens, and attention stays within each context, as in the recipe. A mixed batch has 1 in {1 / DESIGN["label_share"]:.0f} contexts labelled, the share at the 1 in 2 label rate of the scout runs. No step does anything that depends on the values in a batch, so a synthetic batch costs what a real one does. We time each step at the recipe width ({OURS}). We also time it at two wider models of the same depth (256 and {WIDEST}), where the matrix products take more of the step.

Forward passes per step
:   Work of a step in units of one forward pass. We take the floating-point work from XLA's count of the compiled step and divide by that of one forward pass. A plain step takes about three: one forward pass, and a backward pass about twice its size. We count with every activation stored for the backward pass, at width {WIDEST}. At width {OURS}, each count relative to the plain step is within {PASS_GAP:.2f} of it.

Time per step
:   Time of a step relative to the plain step in the same container. We take the median over {DESIGN["repeats"]} runs of {DESIGN["scan"]} steps in one dispatch, as the training loop dispatches them, after a warm-up. The steps run as built. Every step but the SGTM step recomputes each block in the backward pass in place of storing its activations, which adds about one forward pass to each pass back. The recipe width ran in {N_TASKS[OURS]} containers; the others in one each.

Split batches
:   Every batch all labelled or all unlabelled. A split step is the step a method would take on such a batch. For an update mask, that means one backward pass and then the mask on the update. Where a method treats every context in a batch the same way, its split step is the plain step, plus the anti term or the mute if the method keeps them. The cost of a split stream is the mean over a stream with the same share of labelled contexts as the mixed one.

"""

# %%

rf"""
## Passes per step on mixed batches (E1)

How many times does each method run the model forward and back in one step, as the runs train it now? The left panel of the figure shows the work per step in forward passes; the dark bars are mixed batches.

{cost_figure()}

The plain step, the loss terms and the two masks that need nothing more than a multiply on the way back all take about three passes. The loss terms read one coordinate of each state, which adds almost no work ({times(PASSES[WIDEST][SCA]["mixed"] / PASSES[WIDEST][PLAIN]["mixed"])} the plain step). The unfocused backprop mask scales the gradient at each slice, which is about as cheap.

The focused backprop mask takes a fourth pass. It decides where the mask acts from how far each state leans toward e₁. The step gets those states from a separate forward pass with no gradient, before the pass that trains.

The update masks on mixed batches take five passes. SGTM, the reader mask beside the loss terms, and the update mute all keep the update from labelled contexts apart from the update from the rest. So the step runs the backward pass twice through one forward pass, once for each part, and masks one part before adding them. The focused backprop mask with an update mute pays both costs, for six.

The block-local update mask takes five for another reason. Each block runs twice: one copy sends the masked gradient to its weights, and the other sends the plain gradient to the blocks before it. The focus adds its forward pass on top.

These counts are about the same at every width we compiled, because every extra pass is a whole pass of the model and grows with it.
"""

# %%

rf"""
## Time per step (E2)

Does the time of a step follow its count of passes? The right panel shows the time of each step relative to the plain step (filled markers), on one L40S, with the steps built as the runs build them.

At width {WIDEST} it does, once the recompute is counted. The built steps recompute each block on the way back. That adds about one forward pass to the plain step and to each extra backward pass alike. So a method with two backward passes takes about seven passes against four, and the focused backprop mask five against four. The times match: {times(TIME[WIDEST][BP]["mixed"])} the plain step for the focused backprop mask, {times(TIME[WIDEST][SCA_READ]["mixed"])} for the loss terms with a reader mask, and {times(TIME[WIDEST][BP_UPD]["mixed"])} for the focused mask with an update mute. SGTM looks cheaper ({times(TIME[WIDEST][SGTM]["mixed"])}) only because its forward pass is written separately and stores its activations in place of recomputing them. Counted the same way as the rest (the left panel), it costs what the other update masks cost.

At our own width the plain step takes {PLAIN_MS[OURS]:.1f} ms, much of it spent launching many small operations. The masks and terms add small operations of their own, so every method costs a little more there, relative to the plain step, than at width {WIDEST} (the loss terms {times(TIME[OURS][SCA]["mixed"])}). SGTM costs much more there ({times(TIME[OURS][SGTM]["mixed"])}), since its forward pass switches heads and units on and off at every position.

The table gives the passes (with activations stored, width {WIDEST}) and the times at each width.

{mixed_table()}

Leaving SGTM aside, the ranking is the same at every width: the loss terms and the unfocused backprop mask cost about what the plain step costs, the focused backprop mask about a fifth more, and the methods with two backward passes or a doubled block close to twice as much.
"""

# %%

rf"""
## Split batches (E3)

If every batch held only labelled or only unlabelled contexts, how much of that extra cost would go away? The light bars and open markers in the figure show each method on a stream of split batches, 1 in {1 / SHARE["r2"]:.0f} of them labelled.

On a batch that is all one kind, an update mask no longer has two parts to keep apart: it can mask the whole update after one backward pass, or leave it alone. So SGTM, the reader mask, and the update mute all take three passes on either kind of batch. (In the table, split SGTM times come out below the plain step for the reason E2 gives: its steps store their activations.) The focused backprop mask still reads the states first on a labelled batch, but an unlabelled batch needs no focus, so its extra pass comes once in {1 / SHARE["r2"]:.0f} steps. At the 1 in 50 rate of the fixed labels experiment it would come once in about {round(1 / SHARE["r50"], -1):.0f}.

The table gives the passes on each kind of batch (with activations stored, width {WIDEST}) and the time of a split stream at each width, relative to the plain step.

{split_table()}

The block-local update mask is the exception. It still runs each block twice on every batch. Its mute acts on the unlabelled contexts too, and on a labelled batch the masked gradient for the weights still differs from the plain one for the earlier blocks. It takes about four passes split, against five mixed.

<!-- REVIEW: the split reader-mask step masks the whole update of a labelled batch, the loss terms included, where the mixed step keeps the terms off the mask. The terms on slices 2 to 4 reach the readers of the slice before, so the two steps differ slightly on labelled batches. Verify: `_one_pass_masked("readers", terms=True)` in experiment.py; a two-pass version would cost five passes on the labelled batches alone. -->
The split step of the loss terms with a reader mask differs a little from the mixed one: it masks the gradient of the loss terms on the readers along with the task gradient, where the mixed step leaves the terms unmasked. Keeping them unmasked would cost two backward passes again, but only on labelled batches.

Splitting by label means packing whole contexts into the windows. The runs now take windows at random offsets, which can cut a context short. In our corpus every context is {DESIGN["context_len"]} tokens long, so {DESIGN["block"] // DESIGN["context_len"]} fill a window. Packing the labelled and unlabelled contexts apart leaves at most one partly filled window of each kind (less than {SPLIT_PAD:.3%} of the slots, at every label rate). On text whose contexts vary in length, packing would leave some room at the end of each window, but about as much whether the batches are split or not.
"""

# %%

r"""
## Discussion

If the methods localized equally well, the loss terms would be the cheapest way to train, at the cost of a plain step on any batch. The unfocused backprop mask and the loss terms with a backprop pull mask cost about the same. Everything else costs a pass or two more on the mixed batches we train on now.

Most of that extra cost comes from how the steps are built rather than from the methods themselves. On split batches it mostly disappears, as E3 shows. It could also shrink on mixed batches, though we have not built or timed these versions. The focused mask acts only on the way back, so its focus could come from the states of the training forward pass. Those are known before the backward pass starts. Also, attention stays within a context, so each weight gradient is a sum over contexts. One backward pass could then sum the labelled contexts and the rest separately at each weight, giving both parts of an update mask. That would add only the work of a second weight gradient on the weights the mask touches. The block-local update mask would keep about one extra pass whichever way it was built, because it sends two different gradients back through each block.

Splitting batches by label has costs of its own that this report does not measure. The optimizer would see a labelled batch only now and then, and all at once, where now it sees a few labelled contexts in every batch; whether that changes how well a method localizes would need training runs. And on real text, where a label might mark a passage within a longer document, splitting would mean cutting documents at the labels.
"""

# %%

r"""
## References

<a id="ref-masking-scout"></a>[masking-scout](/docs/m2/masking-scout/report.py)
:   On our task, SGTM and gradient routing on e₁ both localize the op; the best backprop mask focuses on the positions and slices that lean most toward e₁ and holds the embedding table off it.

<a id="ref-mask-push"></a>[mask-push](/docs/m2/mask-push/report.py)
:   A faint directional mute of the e₁ gradient on unlabelled contexts, flat over slices and training, keeps other ops off e₁ beside the focused backprop mask; an update mute on the writers does about as well on the scores.

<a id="ref-update-mask"></a>[update-mask](/docs/m2/update-mask/report.py)
:   Moving the focused mask from the backprop onto each block's own update places the op as well, and with a per-block mute it keeps spill about as low as the backprop mute.

<a id="ref-fixed-labels"></a>[fixed labels](/docs/m2/fixed-labels/report.py)
:   The anchor holds with one label draw fixed per run at label rates down to 1 in 50.
"""
