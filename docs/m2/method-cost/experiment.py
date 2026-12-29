"""Method cost: the compute a training step takes under each way of localizing the concept, on mixed batches as the
runs train now and on batches split by label.

The question (2026-12-29): if the loss terms (SCA), the backprop masks, the update masks and the hybrids all
localized the concept about as well, which would cost least? Some need extra forward or backward passes. Each
method is timed as the runs build it now, on mixed batches, where labelled and unlabelled contexts share
one batch; and split, where every batch is all labelled or all unlabelled, so each kind of batch can take a step
built for it alone.

Nothing here trains a model, and only the padding count reads the store. A step's cost does not depend on the values in a batch, so every
step runs on one synthetic batch of the recipe's shape: contexts of the corpus's lengths packed into rows, a share
of them labelled. Each task, one per card and model width, compiles every step, records XLA's cost analysis of it
(floating-point operations and bytes accessed), and times it in a scan of `SCAN` steps, as the training loop
dispatches them, over `REPEATS` dispatches after a warm-up. The padding that splitting by label would add is a count
over the context lengths of the corpus (`padding`), done on the host.

    bin/mini run docs/m2/method-cost/experiment.py --app modal --budget 1h
    bin/mini status method-cost
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from mini import Ctx, Experiment
from mini.orchestration import Pending

# --- Shapes ---------------------------------------------------------------------------------------------------------

BLOCK, BATCH, VOCAB = 96, 64, 128
"""The recipe's block size and batch size; the vocabulary rounded up as the recipe rounds it (to a multiple of 64)."""
N_LAYER = 4
OURS_WIDTH = 64
WIDTHS: tuple[int, ...] = (64, 256, 1024)
"""Residual widths timed: the recipe's model (64), and two wider ones of the same depth where the matrix products
take a larger share of the step. Heads stay 8 wide each; the MLP is four times the width."""
CONTEXT_LEN = 24
"""A context's length in tokens in the synthetic batch, about the corpus's mean (`padding` gives the real ones)."""
LABEL_SHARE = 1 / 14
"""The share of contexts labelled in a mixed batch: 1 in 2 of the anchored op's contexts, one op in seven."""
NEWLINE = 1
SCAN = 16
"""Steps per dispatch, as `sca.compute.training.SCAN_STEPS`."""
REPEATS = 30
"""Timed dispatches per step, after `WARMUP` untimed ones."""
WARMUP = 5
CARDS: tuple[str, ...] = ("L40S",)
REPLICAS: dict[int, int] = {64: 2, 256: 1, 1024: 1}
"""Containers per width; the recipe's width twice, to see the spread between containers."""


def model_config(width: int):
    from sca.config import ModelConfig

    return ModelConfig(
        vocab_size=VOCAB,
        block_size=BLOCK,
        n_embd=width,
        n_head=width // 8,
        n_head_dim=8,
        n_ff=4 * width,
        n_layer=N_LAYER,
        tie_embeddings=False,
        line_mask_token=NEWLINE,
    )


def synthetic_batch(rng: np.random.Generator, label_share: float) -> dict[str, np.ndarray]:
    """One batch of the recipe's shape: rows of whole contexts of `CONTEXT_LEN` tokens, each closed by a newline, a
    share *label_share* of them labelled. A share of 0 or 1 is a batch split by label.
    """
    per_row = BLOCK // CONTEXT_LEN
    x = rng.integers(2, VOCAB, size=(BATCH, BLOCK + 1))
    x[:, CONTEXT_LEN - 1 :: CONTEXT_LEN] = NEWLINE
    pos = np.arange(BLOCK)
    line_id = np.broadcast_to(np.minimum(pos // CONTEXT_LEN, per_row), (BATCH, BLOCK)).astype(np.int32)
    lab_lines = rng.random((BATCH, per_row + 1)) < label_share
    mask = np.take_along_axis(lab_lines, line_id, axis=1).astype(np.float32)
    return {
        "x": x[:, :BLOCK].astype(np.int32),
        "y": x[:, 1:].astype(np.int32),
        "mask": mask,
        "line_id": line_id,
        "retain": np.zeros((BATCH, BLOCK), np.float32),
    }


# --- The steps --------------------------------------------------------------------------------------------------------

TAU = 0.1
PULL_SLICES = (1, 2, 3)
N_LINES = BLOCK // 8 + 2


@dataclass(frozen=True)
class Method:
    """A way of localizing, as the runs build it on mixed batches (`mixed`), and its two steps on split batches
    (`labelled`, `unlabelled`). Each names a step builder in `STEPS`.
    """

    label: str
    family: str
    mixed: str
    labelled: str
    unlabelled: str
    note: str = ""


def _route_spec(**kw):
    from sca.routing import RouteSpec

    return RouteSpec(slices=PULL_SLICES, **kw)


_FOCUS = dict(tau=TAU, slice_tau=TAU, scheduled_focus=True, focus_selects=True, focus_selects_slices=True,
              focus_abs=True, clean_embedding=True)  # fmt: skip
"""The scout's best focused mask (`gr-select-slices-abs-100-r2`): |α| focus over positions and slices, clean
table."""


def _pull():
    from sca.anchoring import AnchorSpec

    return AnchorSpec(peak=1.0, warmup_epochs=0.0, anneal_start=1.0, anneal_end=1.0, tau=TAU, pool_slices=True,
                      slice_tau=TAU)  # fmt: skip


def _routed(spec_kw: dict, pull: bool = False):
    def build(optimizer, model):
        from sca.routing import make_routed_train_step

        step = make_routed_train_step(optimizer, _route_spec(**spec_kw), N_LINES, _pull() if pull else None)
        scheduled = pull or spec_kw.get("scheduled_focus", False)
        L1 = N_LAYER + 1

        def run(m, s, b):
            kw = {"taus": jnp_arr([1.0, TAU, TAU])} if scheduled else {}
            # The mute only where the spec has one; a step with neither mute nor anti term pushes nothing.
            if spec_kw.get("anti_term"):
                push = jnp_arr([0.1] * L1)
            elif spec_kw.get("push_outward") or spec_kw.get("update_mute"):
                push = jnp_arr([0.0] + [0.005] * N_LAYER)
            else:
                push = jnp_arr([0.0] * L1)
            m, s, *outs = step(m, s, b["x"], b["y"], b["mask"], b["line_id"], jnp_arr(1.0), push, None, None, **kw)
            return m, s, outs[0]

        return run

    return build


def jnp_arr(v):
    import jax.numpy as jnp

    return jnp.asarray(v, jnp.float32)


def _anchored(anchor: bool = True, anti: bool = True):
    """The recipe's anchored step (`make_anchored_train_step`: pooled pull over slices 1 to 3, anti term on every
    slice), or the plain step with one or both terms left out of the loss.
    """

    def build(optimizer, model):
        import equinox as eqx
        import jax.numpy as jnp

        from sca.anchoring import _take_slices, anti_subspace_term, make_anchored_train_step
        from sca.training.loop import cross_entropy

        if anchor:
            step = make_anchored_train_step(optimizer, tau=TAU, n_lines=N_LINES, slices=PULL_SLICES,
                                            anti_slices=tuple(range(N_LAYER + 1)), pool_slices=True, slice_tau=TAU)  # fmt: skip

            def run(m, s, b):
                m, s, task, *_ = step(m, s, b["x"], b["y"], b["mask"], b["line_id"], jnp_arr(1.0),
                                      jnp_arr([0.2] * (N_LAYER + 1)))  # fmt: skip
                return m, s, task

            return run

        def run(m, s, b):
            def loss(model):
                if not anti:
                    from sca.training.loop import loss_fn

                    return loss_fn(model, b["x"], b["y"])
                states, logits = model.stream_and_logits(b["x"])
                live = (b["x"] != 0).astype(states.dtype)
                return cross_entropy(logits, b["y"]) + anti_subspace_term(
                    _take_slices(states, None), live, slice_w=jnp.full(N_LAYER + 1, 0.2)
                )

            task, grads = eqx.filter_value_and_grad(loss)(m)
            updates, s = optimizer.update(grads, s, eqx.filter(m, eqx.is_inexact_array))
            return eqx.apply_updates(m, updates).normalize_weights(), s, task

        return run

    return build


def _one_pass_masked(kind: str, terms: bool = False):
    """A step on a batch split by label that masks the parameter update after one backward pass: what an update mask
    costs when the whole batch is labelled (`sgtm`, `readers`) or the whole batch is unlabelled (`writer-mute`).
    """

    def build(optimizer, model):
        import equinox as eqx
        import jax
        import jax.numpy as jnp

        from sca.anchoring import _take_slices, anti_subspace_term, pooled_anchor_term
        from sca.routing import SetAside, mute_writer_growth, reader_keep, set_aside_mask
        from sca.training.loop import cross_entropy

        if kind == "sgtm":
            keep = set_aside_mask(model, SetAside())
        elif kind == "readers":
            keep = reader_keep(model, _route_spec(reader_mask=True))
        else:
            keep = None

        def run(m, s, b):
            def loss(model):
                states, logits = model.stream_and_logits(b["x"])
                out = cross_entropy(logits, b["y"])
                if terms:
                    live = (b["x"] != 0).astype(states.dtype)
                    out = out + anti_subspace_term(states, live, slice_w=jnp.full(N_LAYER + 1, 0.2))
                    out = out + pooled_anchor_term(_take_slices(states, PULL_SLICES), b["mask"], b["line_id"],
                                                   N_LINES, TAU, pool_slices=True, slice_tau=TAU)  # fmt: skip
                return out

            task, grads = eqx.filter_value_and_grad(loss)(m)
            if kind == "writer-mute":
                grads = mute_writer_growth(grads, m, jnp_arr([0.0] + [0.4] * N_LAYER), (0,))
            else:
                grads = jax.tree.map(lambda g, k: g * k, grads, keep)
            updates, s = optimizer.update(grads, s, eqx.filter(m, eqx.is_inexact_array))
            return eqx.apply_updates(m, updates).normalize_weights(), s, task

        return run

    return build


def _sgtm(mixed: bool = True):
    """SGTM's step (`make_sgtm_train_step`) on a mixed batch; on an unlabelled batch, its forward pass (the
    set-aside parts off on retain-labelled contexts) with one plain backward pass.
    """

    def build(optimizer, model):
        import equinox as eqx

        from sca.routing import SetAside, make_sgtm_train_step, stream_and_logits_set_aside
        from sca.training.loop import cross_entropy

        spec = SetAside()
        if mixed:
            step = make_sgtm_train_step(optimizer, spec)

            def run(m, s, b):
                m, s, task, *_ = step(m, s, b["x"], b["y"], b["mask"], b["line_id"], jnp_arr(1.0), jnp_arr([0.0]),
                                      None, b["retain"])  # fmt: skip
                return m, s, task

            return run

        def run(m, s, b):
            def loss(model):
                _, logits = stream_and_logits_set_aside(model, b["x"], spec, b["retain"])
                return cross_entropy(logits, b["y"])

            task, grads = eqx.filter_value_and_grad(loss)(m)
            updates, s = optimizer.update(grads, s, eqx.filter(m, eqx.is_inexact_array))
            return eqx.apply_updates(m, updates).normalize_weights(), s, task

        return run

    return build


_MUTE = dict(push_unlabelled=True, push_outward=True)
STEPS: dict[str, Callable] = {
    "plain": _anchored(anchor=False, anti=False),
    "anti": _anchored(anchor=False, anti=True),
    "sca": _anchored(),
    "sca-onepass-readers": _one_pass_masked("readers", terms=True),
    "bp-focus-mute": _routed(_FOCUS | _MUTE),
    "bp-focus": _routed(_FOCUS),
    "bp-flat": _routed({}),
    "bp-mute": _routed(_MUTE),
    "bp-focus-updmute": _routed(_FOCUS | dict(update_mute=True)),
    "writer-mute": _one_pass_masked("writer-mute"),
    "blk-focus-mute": _routed(_FOCUS | _MUTE | dict(block_local=True)),
    "blk-mute": _routed(_MUTE | dict(block_local=True)),
    "blk-focus": _routed(_FOCUS | dict(block_local=True)),
    "sgtm": _sgtm(),
    "sgtm-unlab": _sgtm(mixed=False),
    "sgtm-lab": _one_pass_masked("sgtm"),
    "sca-readers": _routed(dict(anti_term=True, reader_mask=True), pull=True),
    "sca-bp": _routed(dict(anti_term=True), pull=True),
}
"""Step builders by name: `build(optimizer, model)` returns `run(model, opt_state, batch) → (model, opt_state,
loss)`."""

METHODS: tuple[Method, ...] = (
    Method("Plain step (no localizing)", "reference", "plain", "plain", "plain"),
    Method("Loss terms (SCA recipe)", "loss terms", "sca", "sca", "anti"),
    Method(
        "Backprop mask, focused, directional mute",
        "backprop mask",
        "bp-focus-mute",
        "bp-focus",
        "bp-mute",
        "mask-push `push-out-faint-flat-r2`",
    ),
    Method("Backprop mask, unfocused", "backprop mask", "bp-flat", "bp-flat", "plain", "scout `gr-e1` form"),
    Method(
        "Backprop mask + update mute on writers",
        "backprop + update",
        "bp-focus-updmute",
        "bp-focus",
        "writer-mute",
        "mask-push `update-out-heavier-r2`",
    ),
    Method(
        "Block-local update mask + mute",
        "update mask",
        "blk-focus-mute",
        "blk-focus",
        "blk-mute",
        "update-mask `upd-each-mute-r2`",
    ),
    Method("SGTM (set-aside parameters)", "update mask", "sgtm", "sgtm-lab", "sgtm-unlab", "scout `sgtm-r2`"),
    Method(
        "Loss terms + reader update mask",
        "hybrid",
        "sca-readers",
        "sca-onepass-readers",
        "anti",
        "scout `anchor-readers-r50`",
    ),
    Method("Loss terms + backprop pull mask", "hybrid", "sca-bp", "sca-bp", "anti", "scout `anchor-mask-r50`"),
)


# --- Measuring ----------------------------------------------------------------------------------------------------------


def _scanned(run):
    import equinox as eqx
    import jax

    @eqx.filter_jit
    def go(model, opt_state, batches):
        carry, static = eqx.partition((model, opt_state), eqx.is_array)

        def body(carry, b):
            m, s = eqx.combine(carry, static)
            m, s, loss = run(m, s, b)
            return eqx.filter((m, s), eqx.is_array), loss

        carry, losses = jax.lax.scan(body, carry, batches, length=SCAN)
        return (*eqx.combine(carry, static), losses)

    return go


def measure(width: int, names: tuple[str, ...] | None = None, repeats: int = REPEATS, time_it: bool = True) -> dict:
    """Cost analysis and steady time per step of each step in `STEPS` at residual *width*, on the batch kinds it
    meets (mixed, all labelled, all unlabelled).
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from sca.config import OptimizerConfig
    from sca.model import build_model
    from sca.training.optimizer import configure_optimizer

    model = build_model(model_config(width), key=jr.key(0))
    optimizer = configure_optimizer(model, OptimizerConfig(weight_decay=0, learning_rate=1e-3, betas=(0.9, 0.95)),
                                    1e-3)  # fmt: skip
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    rng = np.random.default_rng(0)
    kinds = {"mixed": LABEL_SHARE, "labelled": 1.0, "unlabelled": 0.0}
    stacked = {
        k: jax.tree.map(lambda *a: jnp.stack(a), *[synthetic_batch(rng, share) for _ in range(SCAN)])
        for k, share in kinds.items()
    }
    uses: dict[str, set[str]] = {}
    for m in METHODS:
        uses.setdefault(m.mixed, set()).add("mixed")
        uses.setdefault(m.labelled, set()).add("labelled")
        uses.setdefault(m.unlabelled, set()).add("unlabelled")
    # One forward pass alone, the unit the step costs are counted in.
    fwd = eqx.filter_jit(lambda m, x: m.stream_and_logits(x)[1])
    cost = fwd.lower(model, stacked["mixed"]["x"][0]).compile().compiled.cost_analysis()  # ty: ignore[missing-attribute]
    cost = cost[0] if isinstance(cost, list) else cost
    out = {"forward": {"flops": float(cost.get("flops", np.nan)), "bytes": float(cost.get("bytes accessed", np.nan))}}
    for name, ks in uses.items():
        if names is not None and name not in names:
            continue
        run = STEPS[name](optimizer, model)
        go = _scanned(run)
        one = eqx.filter_jit(run)
        for k in sorted(ks):
            # XLA's cost analysis counts the body of a loop once, so it reads a single step compiled alone.
            first = jax.tree.map(lambda a: a[0], stacked[k])
            cost = one.lower(model, opt_state, first).compile().compiled.cost_analysis()  # ty: ignore[missing-attribute]
            cost = cost[0] if isinstance(cost, list) else cost
            row = {"flops": float(cost.get("flops", np.nan)), "bytes": float(cost.get("bytes accessed", np.nan))}
            if time_it:
                m_, s_ = model, opt_state
                for _ in range(WARMUP):
                    m_, s_, losses = go(m_, s_, stacked[k])
                jax.block_until_ready(losses)
                times = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    m_, s_, losses = go(m_, s_, stacked[k])
                    jax.block_until_ready(losses)
                    times.append((time.perf_counter() - t0) / SCAN)
                row["ms"] = float(np.median(times) * 1e3)
                row["ms_all"] = [t * 1e3 for t in times]
            out[f"{name}@{k}"] = row
    return out


# --- Split microbatches: the same update as the mixed step ----------------------------------------------------------

EQUIV: dict[str, tuple[str, str, str]] = {
    "plain": ("plain", "plain", "plain"),
    "sca": ("sca", "sca", "sca"),
    "bp-focus-mute": ("bp-focus-mute", "bp-focus", "bp-mute"),
    "blk-focus-mute": ("blk-focus-mute", "blk-focus", "blk-mute"),
    "bp-wrong": ("bp-focus-mute", "plain", "bp-mute"),
}
"""Recipe → the steps it takes on the mixed batch, on the labelled microbatch and on the unlabelled one. The plain step
gives the size of the rounding alone; `bp-wrong` takes the plain step on the labelled microbatch, so it shows the size of a
difference the check would catch."""
N_LAB_WINDOWS = 4
"""Windows of the mixed batch whose contexts are all labelled (1 in 16 of the 64); the rest have none."""


def _capture():
    """An optimizer that leaves the model where it is and keeps the last gradient as its state."""
    import jax
    import jax.numpy as jnp
    import optax

    def init(params):
        return jax.tree.map(jnp.zeros_like, params)

    def update(updates, state, params=None):
        del state, params
        return jax.tree.map(jnp.zeros_like, updates), updates

    return optax.GradientTransformation(init, update)


def equivalence(width: int = 64, seed: int = 0) -> dict:
    """For each recipe in `EQUIV`, the gradient of one step on a mixed batch beside the gradient summed over two
    microbatches split by label, each taken by the step built for its kind and weighted by its share of the tokens.
    The mixed batch holds `N_LAB_WINDOWS` windows whose contexts are all labelled, and the rest unlabelled; the split
    puts each kind of window in a microbatch of its own, as gradient accumulation or a data-parallel replica would.

    The anchor term is a mean over the labelled contexts, which all sit in the labelled microbatch, so that
    microbatch takes the pull at its weight over its share. Returns the size of the difference over the size of the
    mixed gradient, over every weight and for the largest single array.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from sca.anchoring import make_anchored_train_step
    from sca.model import build_model

    model = build_model(model_config(width), key=jr.key(seed))
    opt = _capture()
    s0 = opt.init(eqx.filter(model, eqx.is_inexact_array))
    rng = np.random.default_rng(seed)
    b = synthetic_batch(rng, 0.0)
    b["mask"][:N_LAB_WINDOWS] = 1.0
    share = N_LAB_WINDOWS / BATCH
    parts = {
        "mixed": jax.tree.map(jnp.asarray, b),
        "labelled": jax.tree.map(lambda a: jnp.asarray(a[:N_LAB_WINDOWS]), b),
        "unlabelled": jax.tree.map(lambda a: jnp.asarray(a[N_LAB_WINDOWS:]), b),
    }
    sca_step = make_anchored_train_step(opt, tau=TAU, n_lines=N_LINES, slices=PULL_SLICES,
                                        anti_slices=tuple(range(N_LAYER + 1)), pool_slices=True, slice_tau=TAU)  # fmt: skip

    def grads(name: str, kind: str):
        if name == "sca":
            pull = {"mixed": 1.0, "labelled": 1.0 / share, "unlabelled": 0.0}[kind]
            batch = parts[kind]
            _, s, *_ = sca_step(model, s0, batch["x"], batch["y"], batch["mask"], batch["line_id"], jnp_arr(pull),
                                jnp_arr([0.2] * (N_LAYER + 1)))  # fmt: skip
            return s
        run = eqx.filter_jit(STEPS[name](opt, model))
        _, s, _ = run(model, s0, parts[kind])
        return s

    def norm(t) -> float:
        return float(jnp.sqrt(sum(jnp.sum(a.astype(jnp.float64) ** 2) for a in jax.tree.leaves(t))))

    out = {}
    for recipe, (mixed, lab, unlab) in EQUIV.items():
        g_mixed = grads(mixed if recipe != "sca" else "sca", "mixed")
        g_lab = grads(lab, "labelled")
        g_unlab = grads(unlab, "unlabelled")
        combo = jax.tree.map(lambda a, c: share * a + (1 - share) * c, g_lab, g_unlab)
        diff = jax.tree.map(jnp.subtract, g_mixed, combo)
        worst = max(
            float(jnp.linalg.norm(d.ravel()) / max(float(jnp.linalg.norm(m.ravel())), 1e-30))
            for d, m in zip(jax.tree.leaves(diff), jax.tree.leaves(g_mixed), strict=True)
            if float(jnp.linalg.norm(m.ravel())) > 0
        )
        out[recipe] = {"rel": norm(diff) / norm(g_mixed), "worst": worst, "norm": norm(g_mixed)}
    return out


def measure_stored(width: int) -> dict:
    """`measure`'s cost analysis with no recompute: the model's forward pass recomputes each block in the backward
    pass (`eqx.filter_checkpoint`) to save memory, in every step but SGTM's. This swaps the checkpoint for the plain
    call, in this process, so every step keeps its activations and none recomputes them.
    """
    import equinox

    equinox.filter_checkpoint = lambda f, **_: f  # ty: ignore[invalid-assignment] — a patch for the probe alone
    return measure(width, time_it=False)


def measure_task(card: str, width: int, replica: int = 0) -> dict:
    import jax

    return {"card": card, "width": width, "device": str(jax.devices()[0]), "steps": measure(width)}


# --- Padding from splitting by label ---------------------------------------------------------------------------------


def padding(context_len: np.ndarray, labelled: np.ndarray, block: int = BLOCK, seed: int = 0) -> dict:
    """The share of token slots left empty when the corpus's contexts are packed whole into rows of *block* tokens,
    in shuffled order, a new row whenever the next context does not fit: mixed, and with labelled and unlabelled
    contexts packed apart.
    """

    def pack(lens: np.ndarray) -> tuple[int, int]:
        rows, room = 0, 0
        for n in lens:
            if n > room:
                rows, room = rows + 1, block
            room -= n
        return rows, int(lens.sum())

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(context_len))
    lens, lab = context_len[order], labelled[order]
    out = {}
    for name, sel in {"mixed": np.ones_like(lab), "labelled": lab, "unlabelled": ~lab}.items():
        rows, toks = pack(lens[sel])
        out[name] = {"rows": rows, "tokens": toks, "pad": 1 - toks / (rows * block)}
    rows = out["labelled"]["rows"] + out["unlabelled"]["rows"]
    toks = out["labelled"]["tokens"] + out["unlabelled"]["tokens"]
    out["split"] = {"rows": rows, "tokens": toks, "pad": 1 - toks / (rows * block)}
    return out


RATES: dict[str, float] = {"r2": 0.5, "r10": 0.1, "r50": 0.02}
"""Label rates of the anchored op's contexts that the padding count covers: the scout's 1 in 2, and 1 in 10 and 1
in 50 of the fixed labels experiment."""
PAD_SEEDS = (0, 1, 2)


def padding_task(labels) -> dict:
    """`padding` over the corpus of the recipe (ex-2.2.21's labels: each context's op and length), at each rate in
    `RATES`, for a few shuffles.
    """
    from mini import get_data_dir
    from mini.store import get

    with np.load(get(labels, get_data_dir() / "method-cost" / "labels.npz")) as z:
        op_ids, context_len = z["op_ids"], z["context_len"]
    anchored = op_ids == fl.OP_NAMES.index(fl.ANCHORED_OP)
    out = {"n_contexts": int(len(op_ids)), "len_mean": float(context_len.mean()),
           "len_quantiles": np.quantile(context_len, [0, 0.1, 0.5, 0.9, 1]).tolist(), "rates": {}}  # fmt: skip
    for tag, rate in RATES.items():
        draws = []
        for seed in PAD_SEEDS:
            rng = np.random.default_rng([seed, 17])
            labelled = anchored & (rng.random(len(op_ids)) < rate)
            draws.append(padding(context_len, labelled, seed=seed) | {"share": float(labelled.mean())})
        out["rates"][tag] = draws
    return out


def _load_sibling(name: str, alias: str):
    """A sibling experiment's module, by path and left out of `sys.modules`, as the ex-2.2 experiments do."""
    import importlib.util
    import sys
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


fl = _load_sibling("fixed-labels", "method_cost_fl")


RESULTS_REF = "reports/m2/method-cost/results"


def publish(timed: dict, stored: dict, padded: dict, equiv: dict) -> dict:
    """Put the timings, the padding count and the design in one JSON artifact under `RESULTS_REF`."""
    import json

    from mini.store import put, set_ref

    design = {
        "block": BLOCK, "batch": BATCH, "vocab": VOCAB, "n_layer": N_LAYER, "widths": list(WIDTHS),
        "context_len": CONTEXT_LEN, "label_share": LABEL_SHARE, "scan": SCAN, "repeats": REPEATS,
        "methods": [m.__dict__ for m in METHODS], "rates": RATES, "n_lab_windows": N_LAB_WINDOWS,
    }  # fmt: skip
    body = {"design": design, "timed": timed, "stored": stored, "padding": padded, "equivalence": equiv}
    set_ref(RESULTS_REF, put(json.dumps(body).encode(), name="method-cost-results.json"))
    return {"n_tasks": len(timed)}


# --- Training on split batches (E5) -----------------------------------------------------------------------------------

ms = _load_sibling("masking-scout", "method_cost_ms")
mp = _load_sibling("mask-push", "method_cost_mp")

TRAIN_SEEDS: tuple[int, ...] = (900, 901, 902, 903)
"""The masking scout's seeds, where the comparison runs of the mask-push experiment were trained."""
SPLIT_ROWS = 24
"""Lines in the labelled microbatch of a split step. About 14 labelled lines come in a batch at 1 in 2 labels;
the rest wait for the next step (`train_routed(split_rows=...)`)."""

TRAIN_CONDITIONS: dict[str, dict[str, Any]] = {
    # The anchor (its pull and anti terms in the loss, on the recipe's schedules) with no mask, trained by the
    # masking scout's loop at 1 in 2, as the scout's `anchor-r50` was at 1 in 50. It takes three passes as it is.
    "anchor-r2": ms.CONDITIONS["anchor-r50"] | {"rate": "r2", "keep": True},
    # The best stream-wide recipe (the mask-push experiment's flat faint mute) on batches split by label.
    "split-faint-flat-r2": mp.CONDITIONS["push-out-faint-flat-r2"] | {"split_rows": SPLIT_ROWS},
}
TRAIN_STAGE = "smoke"
"""`smoke` (one split run, eight epochs, on the dev store) or `train` (every condition at every seed)."""
TRAIN_PREFIX = "reports/m2/method-cost/train"
TRAIN_RESULTS_REF = TRAIN_PREFIX + "/results"
TRAIN_SELECTION_REF = TRAIN_PREFIX + "/selection"


def train_label_of(condition: str, seed: int, epochs: int) -> str:
    return f"method-cost-{condition}-s{seed}" + ("" if epochs == ms.EPOCHS else f"-x{epochs}")


def publish_trained(rows: list[dict], draws: list[dict], trained: list[dict], scored: list[dict], axes: list[dict],
                    selection: list[dict]) -> dict:  # fmt: skip
    """Every run's checkpoint, trajectory and scores, under `TRAIN_PREFIX`, in the masking scout's layout."""
    import json

    from mini.store import put, set_ref

    axes_of = {a["label"]: a for a in axes}
    runs = {}
    for r, d, t, s in zip(rows, draws, trained, scored, strict=True):
        set_ref(f"{TRAIN_PREFIX}/checkpoints/{r['label']}", t["checkpoint"])
        if "kept_checkpoints" in t:
            set_ref(f"{TRAIN_PREFIX}/kept/{r['label']}", t["kept_checkpoints"])
        runs[r["label"]] = {
            "kind": r["kind"], "condition": r["condition"], "model_seed": r["model_seed"],
            "n_labelled": d["n_labelled"], "n_anchored": d["n_anchored"], "traj": t["traj"],
            "val_loss": t["val_loss"], "train_loss": t["train_loss"], "score": s, "axes": axes_of.get(r["label"]),
        }  # fmt: skip
    body = {"ops": list(ms.OP_NAMES), "anchored_op": ms.ANCHORED_OP, "runs": runs}
    set_ref(TRAIN_RESULTS_REF, put(json.dumps(body).encode(), name="method-cost-train-results.json"))
    sel = {"runs": {m["label"]: {k: v for k, v in m.items() if k != "label"} for m in selection}}
    set_ref(TRAIN_SELECTION_REF, put(json.dumps(sel).encode(), name="method-cost-train-selection.json"))
    return {"labels": list(runs)}


def train_runs(ctx: Ctx, runs: tuple[tuple[str, int], ...], epochs: int = ms.EPOCHS, publishes: bool = True) -> dict:
    """Draw each run's labels, train it to *epochs* with the masking scout's loop, score it, and publish."""
    resolved = ctx.run(fl.ex2222.resolve_reused, [], role="prep")
    seeds = sorted({s for _, s in runs})
    base = {
        r["model_seed"]: r for r in fl.rows_of(resolved["meta"], [(fl.DEFAULT_RATE, s) for s in seeds], None, epochs)
    }
    rows = [base[s] | {"kind": c, "condition": TRAIN_CONDITIONS[c], "label": train_label_of(c, s, epochs)} for c, s in runs]  # fmt: skip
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
        max(1, round(ms.fc.sps.TRAJ_STRIDE_EPOCHS * fl.ex2222.ex2217.epoch_length_of(resolved["meta"].total_tokens, r["config"])))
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
        return {"runs": [{k: s.get(k) for k in ("label", "clean", "null", "edit_e1")} for s in scored],
                "split": [{k: v for k, v in t["traj"].items() if k.startswith("split_")} for t in done]}  # fmt: skip
    axes = ctx.map(
        ms.fc.rb.axes_one,
        [t["checkpoint"] for t in done],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        [None] * n,
        role="measure",
    )
    masked = [i for i, r in enumerate(rows) if r["condition"].get("tau") is not None]
    selection = ctx.map(
        ms.selection_one,
        [done[i]["checkpoint"] for i in masked],
        [resolved["holdout"]] * len(masked),
        [rows[i]["label"] for i in masked],
        [rows[i]["condition"] for i in masked],
        [done[i].get("kept_checkpoints") for i in masked],
        [tuple(done[i].get("kept_epochs", ())) for i in masked],
        role="measure",
    )
    return ctx.run(publish_trained, rows, row_draws, done, scored, axes, selection, role="prep")


def train_main(ctx: Ctx) -> dict:
    if TRAIN_STAGE == "smoke":
        return train_runs(ctx, (("split-faint-flat-r2", TRAIN_SEEDS[0]),), epochs=8, publishes=False)
    return train_runs(ctx, tuple((c, s) for c in TRAIN_CONDITIONS for s in TRAIN_SEEDS))


def main(ctx: Ctx) -> dict:
    trained = train_main(ctx)
    if TRAIN_STAGE == "smoke":
        return trained
    return measure_main(ctx) | {"trained": trained}


def measure_main(ctx: Ctx) -> dict:
    resolved = ctx.run(fl.ex2222.resolve_reused, [], role="prep")
    padded = ctx.run(padding_task, resolved["labels"], role="prep")
    timed, waiting = {}, []
    for card in CARDS:
        for width in WIDTHS:
            for r in range(REPLICAS[width]):
                role = f"{card}-d{width}-r{r}"
                try:
                    timed[role] = ctx.run(measure_task, card, width, r, role=role)
                except Pending as e:
                    waiting.append(e)
    stored = {}
    for width in WIDTHS:
        try:
            stored[f"d{width}"] = ctx.run(measure_stored, width, role="count")
        except Pending as e:
            waiting.append(e)
    try:
        equiv = ctx.run(equivalence, OURS_WIDTH, role="count")
    except Pending as e:
        waiting.append(e)
    if waiting:
        raise waiting[0]
    return ctx.run(publish, timed, stored, padded, equiv, role="prep")


COMPUTE: dict[str, Any] = (
    {k: v for k, v in ms.COMPUTE.items() if k in ("train", "measure")}
    | {
        "prep": dict(cpu=2, timeout=1800),
        "count": dict(cpu=4, memory=16384, timeout=3600),
    }
    | {
        f"{card}-d{width}-r{r}": dict(gpu=card, timeout=3600)
        for card in CARDS
        for width in WIDTHS
        for r in range(REPLICAS[width])
    }
)

experiment = Experiment(name="method-cost", main=main, roles=COMPUTE)
