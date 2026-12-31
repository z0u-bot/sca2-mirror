"""Gradient routing on the residual stream, and SGTM's set-aside heads and units.

Two ways to localize a concept with a mask on the backward pass in place of a term in the loss, built to be compared with concept anchoring (`sca.anchoring`) on the same batches and labels.

- **GR on e₁** (`RouteSpec`, `make_routed_train_step`): the anchor with its two terms swapped for gradient masks. On a labelled context the gradient that flows back through the stream at the pulled slices keeps only its e₁ component, so what that context teaches the earlier blocks to write, they write onto e₁ (Cloud et al. 2024, the stream form of their California experiment). On every context the gradient through e₁ is scaled by `1 − push`: zero stops other contexts from teaching the blocks to write e₁, and a push above 1 sends them the other way, as a negative mask weight does in their Expand-Route-Ablate runs. Removal is the anchor's own edit.
- **SGTM** (Shilov, Cloud et al. 2025; `SetAside`, `make_sgtm_train_step`, `remove_set_aside`): one or more heads and a few MLP units in every block are set aside for the concept. A context labelled with it updates only those parameters; a context labelled as not having it runs with them switched off in the forward pass; every other context trains as usual. Removal switches them off for good.
- **The labels** (`sample_routed_batches`): the batches and concept labels of `sample_anchored_batches` at the same seed, draw for draw, with a second mask of the contexts labelled as not having the concept, from a draw fixed for the run.

A mask changes nothing in the forward pass, so every step here computes the same loss as the plain step; only where the update goes differs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, Bool, Float, Int, PyTree

from sca.anchoring import (
    ANCHOR_AXES,
    AnchorSpec,
    Crop,
    LabelSpec,
    _context_mask,
    _take_slices,
    anti_subspace_term,
    axes_alignment,
    clean_embedding_rows,
    pooled_anchor_term,
)
from sca.config import DataConfig, ModelConfig
from sca.model.ngpt import NGPT, Block, CausalSelfAttention
from sca.model._shared import merge_heads, normalize, split_heads
from sca.training.loop import cross_entropy

# =============================================================================================
# Gradient masks on the stream
# =============================================================================================


def route_gradient(x: Float[Array, "..."], m: Float[Array, "..."]) -> Float[Array, "..."]:
    """*x* unchanged in the forward pass; its gradient multiplied by *m* in the backward pass.

    The forward value is `x + 0`, the same bits as *x*, where `m·x + (1 − m)·stop_gradient(x)` would round. The
    gradient of `x − stop_gradient(x)` is 1, so the cotangent that reaches *x* is `1 + (m − 1) = m`.
    """
    return x + (x - jax.lax.stop_gradient(x)) * (m - 1.0)


@jax.custom_vjp
def mute_outward(x: Float[Array, "..."], w: Float[Array, "..."]) -> Float[Array, "..."]:
    """*x* unchanged in the forward pass; in the backward pass, each component of its gradient that points away from
    zero is multiplied by *w*, and the rest passes whole.

    A component points away from zero when a descent step along it would grow the size of that component of *x*:
    the step is the negative gradient, so that is where the gradient and *x* have opposite signs.
    """
    return x


def _mute_outward_fwd(x, w):
    return x, (x, w)


def _mute_outward_bwd(res, g):
    x, w = res
    return jnp.where(g * x < 0, g * w, g), jnp.zeros_like(w)


mute_outward.defvjp(_mute_outward_fwd, _mute_outward_bwd)


def gradient_gate(
    g: Float[Array, "S B T C"],
    r: Float[Array, "S B T"],
    member: Float[Array, "B T N"],
    tau: Float[Array, ""],
    on_axes: Float[Array, " C"] | None = None,
) -> Float[Array, "S B T"]:
    """The mask strength at each slice and position under a gradient focus (`RouteSpec.focus_gradient`): *r* scaled
    by `(s / s_lead)^(1/τ)`, where *s* is the score of the gradient *g* arriving at the state and *s_lead* the largest
    score in the same labelled line (*member*) over every slice given. The state with the largest score in its line
    has the whole strength. Positions outside every line get 0.

    The score is the size of the whole gradient; with *on_axes* given, it is the share along the axes, the size of
    the axis components over the size of the rest (`RouteSpec.focus_gradient_share`).
    """
    if on_axes is None:
        log_s = jnp.log(jnp.linalg.norm(g, axis=-1) + 1e-30)  # (S, B, T)
    else:
        along = jnp.linalg.norm(g * on_axes, axis=-1)
        rest = jnp.linalg.norm(g * (1.0 - on_axes), axis=-1)
        log_s = jnp.log(along + 1e-30) - jnp.log(rest + 1e-30)
    lead = jnp.where(member[None] > 0, log_s[..., None], -jnp.inf).max(axis=(0, 2))  # (B, N)
    lead_here = jnp.where(member > 0, lead[:, None, :], 0.0).sum(axis=-1)  # (B, T)
    inside = member.sum(axis=-1) > 0
    return jnp.where(inside, r * jnp.exp(jnp.minimum(log_s - lead_here, 0.0) / tau), 0.0)


def state_gradients(model: NGPT, x: Int[Array, "B T"], y: Int[Array, "B T"]) -> Float[Array, "L1 B T C"]:
    """The gradient of the plain task loss (`cross_entropy`) with respect to the state at every slice and position."""
    enc, allowed = model.transformer.rotary_enc, model.attention_mask(x)
    run_block = eqx.filter_checkpoint(lambda block, h: block(h, enc, allowed))

    def loss(taps):
        h = model.embed(x) + taps[0]
        for i, block in enumerate(model.transformer.blocks):
            h = run_block(block, h) + taps[i + 1]
        return cross_entropy((h @ model.transformer.readout.T) * model.s_z(), y)

    L1 = len(model.transformer.blocks) + 1
    return jax.grad(loss)(jnp.zeros((L1, *x.shape, model.transformer.wte.shape[1])))


@jax.custom_vjp
def route_by_gradient(
    x: Float[Array, "B T C"],
    r: Float[Array, "B T"],
    member: Float[Array, "B T N"],
    tau: Float[Array, ""],
    on_axes: Float[Array, " C"],
    share: Float[Array, ""],
) -> Float[Array, "B T C"]:
    """*x* unchanged in the forward pass; in the backward pass, the gradient off the axes is multiplied by
    `1 − gradient_gate(g, r, member, tau)`, set from the gradient *g* that arrives here, and the axis components
    pass whole. The gate never exceeds *r* ≤ 1, so no component is scaled up. With *share* nonzero, the gate scores
    the share of the gradient along the axes in place of its size.
    """
    return x


def _route_by_gradient_fwd(x, r, member, tau, on_axes, share):
    return x, (r, member, tau, on_axes, share)


def _route_by_gradient_bwd(res, g):
    r, member, tau, on_axes, share = res
    by_size = gradient_gate(g[None], r[None], member, tau)[0]
    by_share = gradient_gate(g[None], r[None], member, tau, on_axes)[0]
    gate = jnp.where(share > 0, by_share, by_size)
    keep = 1.0 - gate[..., None] * (1.0 - on_axes)
    zero = jax.tree.map(jnp.zeros_like, (r, member, tau, on_axes, share))
    return (g * keep, *zero)


route_by_gradient.defvjp(_route_by_gradient_fwd, _route_by_gradient_bwd)


def stream_and_logits_routed(
    model: NGPT,
    idx: Int[Array, "B T"],
    masks: Float[Array, "L1 B T C"],
    outward: Float[Array, "L1 B T C"] | None = None,
    block_local: bool = False,
    by_gradient: tuple | None = None,
    writers_only: bool = False,
) -> tuple[Float[Array, "L1 B T C"], Float[Array, "B T V"]]:
    """`NGPT.stream_and_logits` with a gradient mask on the state at every slice (`route_gradient`).

    The forward pass is the same as the model's own, value for value: the masks act only on the way back. A mask of
    ones everywhere is the plain gradient. *outward*, when given, scales only the components of the gradient that
    point away from zero (`mute_outward`), after *masks*.

    Under *block_local* the masks at slice *i + 1* reach only the parameters of block *i*, the block that writes
    that slice, and the gradient passed back to the block's input is plain (`RouteSpec.block_local`). With
    *writers_only* too, the masks reach only the block's output projections, and its other parameters learn from the
    plain gradient (`RouteSpec.writers_only`).

    *by_gradient*, when given, is `(r, member, tau, on_axes, pulled, share)` for a gradient focus
    (`RouteSpec.focus_gradient`): at each slice in *pulled*, `route_by_gradient` with strengths `r[i]`, inside
    *masks* (so it sees the gradient before the masks act, and after any mute).
    """

    def route(h, i):
        h = route_gradient(h, masks[i])
        if by_gradient is not None and i in by_gradient[4]:
            r, member, tau, on_axes, _, share = by_gradient
            h = route_by_gradient(h, r[i], member, tau, on_axes, share)
        return h if outward is None else mute_outward(h, outward[i])

    x = route(model.embed(idx), 0)
    states = [x]
    enc = model.transformer.rotary_enc
    allowed = model.attention_mask(idx)
    run_block = eqx.filter_checkpoint(lambda block, h: block(h, enc, allowed))
    for i, block in enumerate(model.transformer.blocks):
        if block_local:
            # Two copies of the block: one reaches the parameters through the masks, the other reaches the input
            # with the plain gradient. The second adds exactly zero in the forward pass.
            masked, plain = _split_writers(block) if writers_only else (block, _stop_params(block))
            to_params = route(run_block(masked, jax.lax.stop_gradient(x)), i + 1)
            to_input = run_block(plain, x)
            x = to_params + (to_input - jax.lax.stop_gradient(to_input))
        else:
            x = route(run_block(block, x), i + 1)
        states.append(x)
    return jnp.stack(states), (x @ model.transformer.readout.T) * model.s_z()


def _stop_params(module: PyTree) -> PyTree:
    """*module* with no gradient reaching its arrays."""
    return jax.tree.map(lambda a: jax.lax.stop_gradient(a) if eqx.is_inexact_array(a) else a, module)


def _block_writers(block: Block) -> tuple:
    return block.attn.proj.weight, block.mlp.proj.weight


def _split_writers(block: Block) -> tuple[Block, Block]:
    """Two copies of *block*: one where gradient reaches only the output projections, and one where it reaches
    every array but those.
    """
    stopped = _stop_params(block)
    only = eqx.tree_at(_block_writers, stopped, _block_writers(block))
    rest = eqx.tree_at(_block_writers, block, tuple(jax.lax.stop_gradient(w) for w in _block_writers(block)))
    return only, rest


@jax.custom_vjp
def masked_matmul(
    w: Float[Array, "out in"],
    h: Float[Array, "... in"],
    out_keep: Float[Array, "..."],
    in_keep: Float[Array, "..."],
    outward: Float[Array, "..."],
) -> Float[Array, "... out"]:
    """`h @ w.T`, with the gradient of *w* masked position by position and that of *h* plain.

    In the backward pass the cotangent `g` of the output reaches *h* whole. For *w* it is first scaled by
    *out_keep*, then its components that would grow the size of the output (`g · y < 0`) by *outward*, and it meets
    `h · in_keep` in place of *h*. Each keep broadcasts against the output (*out_keep*, *outward*) or the input
    (*in_keep*); a scalar 1 leaves that part plain. It costs what the plain product costs.
    """
    return h @ w.T


def _masked_matmul_fwd(w, h, out_keep, in_keep, outward):
    y = h @ w.T
    return y, (w, h, y, out_keep, in_keep, outward)


def _masked_matmul_bwd(res, g):
    w, h, y, out_keep, in_keep, outward = res
    gw = g * out_keep
    gw = jnp.where(gw * y < 0, gw * outward, gw)
    dw = jnp.einsum("...o,...i->oi", gw, h * in_keep)
    return dw, g @ w, jnp.zeros_like(out_keep), jnp.zeros_like(in_keep), jnp.zeros_like(outward)


masked_matmul.defvjp(_masked_matmul_fwd, _masked_matmul_bwd)


class _MaskedLinear(eqx.Module):
    """A bias-free `Linear` whose weight gradient is masked (`masked_matmul`)."""

    weight: Float[Array, "out in"]
    out_keep: Array
    in_keep: Array
    outward: Array

    def __call__(self, x):
        return masked_matmul(self.weight, x, self.out_keep, self.in_keep, self.outward)


def _masked(linear, out_keep=None, in_keep=None, outward=None):
    """*linear* with its weight gradient masked (`masked_matmul`). A projection split by rows (`_RowSplit`) takes
    the masks of each group of rows on that group's weight.
    """
    if isinstance(linear, _RowSplit):
        n = linear.n

        def cut(a, rows):
            return a if a is None or jnp.ndim(a) == 0 else a[rows]

        head, rest = slice(None, n), slice(n, None)
        return _RowSplit(
            _masked(linear.first, cut(out_keep, head), cut(in_keep, head), cut(outward, head)),
            _masked(linear.rest, cut(out_keep, rest), cut(in_keep, rest), cut(outward, rest)),
            n,
        )
    if linear.bias is not None:
        raise ValueError("weight masks need bias-free projections")
    one = jnp.ones(())
    return _MaskedLinear(
        linear.weight,
        one if out_keep is None else out_keep,
        one if in_keep is None else in_keep,
        one if outward is None else outward,
    )


def _ngpt_step(h, y, alpha):
    """The residual step of nGPT (`Block._step`): a lerp toward the normalized sublayer output, normalized."""
    return normalize(h + alpha * (normalize(y) - h))


@jax.custom_vjp
def masked_write(
    h: Float[Array, "B T C"],
    z: Float[Array, "B T F"],
    w: Float[Array, "C F"],
    alpha: Float[Array, "..."],
    keep: Float[Array, "..."],
    outward: Float[Array, "..."],
) -> Float[Array, "B T C"]:
    """One write onto the stream, `_ngpt_step(h, z @ w.T, alpha)`, with the weight gradient of the projection *w*
    masked at the state after the step and every other gradient plain.

    In the backward pass the cotangent `g` of the new state is pulled back through the step twice: whole, to give
    the gradients of *h*, *alpha* and (through *w*) *z*; and scaled by *keep*, then with its components that would
    grow the size of the new state (`g · out < 0`) scaled by *outward*, to give the gradient of *w*. The step acts
    position by position, so both pullbacks are elementwise and cost no matmul beyond the plain backward.
    """
    return _ngpt_step(h, z @ w.T, alpha)


def _masked_write_fwd(h, z, w, alpha, keep, outward):
    y = z @ w.T
    out = _ngpt_step(h, y, alpha)
    return out, (h, z, w, y, alpha, keep, outward, out)


def _masked_write_bwd(res, g):
    h, z, w, y, alpha, keep, outward, out = res
    _, pull = jax.vjp(_ngpt_step, h, y, alpha)
    dh, dy, da = pull(g)
    gm = g * keep
    gm = jnp.where(gm * out < 0, gm * outward, gm)
    _, dym, _ = pull(gm)
    dw = jnp.einsum("...o,...i->oi", dym, z)
    return dh, dy @ w, dw, da, jnp.zeros_like(keep), jnp.zeros_like(outward)


masked_write.defvjp(_masked_write_fwd, _masked_write_bwd)


def _alpha_of(block: Block, s) -> Array:
    return jnp.asarray(block.alpha, jnp.float32) if s is None else s()


def _block_written(block: Block, h, enc, allowed, keep, outward) -> Float[Array, "B T C"]:
    """`Block.__call__` with each output projection masked at the state after its step (`masked_write`): the
    attention writer at the state between the attention and the MLP, the MLP writer at the block output.
    """
    attn = block.attn
    q, k, v = jnp.split(attn.qkv(h), [attn.n_kq_tot, 2 * attn.n_kq_tot], axis=-1)
    q, k = enc(split_heads(q, attn.n_head), split_heads(k, attn.n_head))
    q, k, v = normalize(q), normalize(k), split_heads(v, attn.n_head)
    att = (q @ k.swapaxes(-2, -1)) * attn.s_qk()
    att = jax.nn.softmax(jnp.where(allowed[:, None], att, -jnp.inf), axis=-1)
    h = masked_write(h, merge_heads(att @ v), attn.proj.weight, _alpha_of(block, block.s_attn), keep, outward)
    mlp = block.mlp
    a = jax.nn.gelu(mlp.fc(h) * (mlp.s_u() * mlp.su_base), approximate=False)
    return masked_write(h, a, mlp.proj.weight, _alpha_of(block, block.s_mlp), keep, outward)


def _weight_masked_block(block: Block, writer_keep, writer_outward, reader_keep_) -> Block:
    """*block* with weight masks on its output projections (*writer_keep*, *writer_outward*) and on its readers
    (*reader_keep_*); `None` leaves that side plain.
    """
    if writer_keep is not None:
        block = eqx.tree_at(
            lambda b: (b.attn.proj, b.mlp.proj),
            block,
            tuple(_masked(lin, writer_keep, None, writer_outward) for lin in (block.attn.proj, block.mlp.proj)),
        )
    if reader_keep_ is not None:
        block = eqx.tree_at(
            lambda b: (b.attn.qkv, b.mlp.fc),
            block,
            tuple(_masked(lin, None, reader_keep_) for lin in (block.attn.qkv, block.mlp.fc)),
        )
    return block


def stream_and_logits_weight_masked(
    model: NGPT,
    idx: Int[Array, "B T"],
    writer_keep: Float[Array, "L1 B T C"] | None,
    writer_outward: Float[Array, "L1 B T C"] | None,
    reader_labelled: Float[Array, "B T"] | None,
    reader_blocks: tuple[int, ...] = (),
    axes: tuple[int, ...] = ANCHOR_AXES,
    reader_masks: Float[Array, "L1 B T C"] | None = None,
    after_step: bool = False,
) -> tuple[Float[Array, "L1 B T C"], Float[Array, "B T V"]]:
    """`NGPT.stream_and_logits` with masks on weight gradients alone (`RouteSpec.writer_update`,
    `RouteSpec.reader_update`). The forward pass is the model's own, and the gradient through the stream is plain.

    The output projections of block *i* take *writer_keep* and *writer_outward* at slice *i + 1*. The readers of
    each block in *reader_blocks* (query, key and value; MLP up-projection) take their weight gradient from only
    the *axes* components of their input, in proportion to *reader_labelled* at each position. With
    *reader_masks* in place of *reader_labelled*, block *i* takes `reader_masks[i]` on its input instead: the pull
    mask of the slice it reads, so the readers are masked where and as strongly as the writer of that slice.
    Under *after_step* the writers are masked at the state after their step in place of at the projection output
    (`masked_write`).
    """
    x = model.embed(idx)
    states = [x]
    enc = model.transformer.rotary_enc
    allowed = model.attention_mask(idx)
    run_block = eqx.filter_checkpoint(lambda block, h: block(h, enc, allowed))
    written = eqx.filter_checkpoint(lambda block, h, k, o: _block_written(block, h, enc, allowed, k, o))
    reader_keep_ = None
    if reader_labelled is not None:
        cols = jnp.zeros(x.shape[-1]).at[jnp.asarray(axes)].set(1.0)
        reader_keep_ = 1.0 - reader_labelled[..., None] * (1.0 - cols)  # (B, T, C)
    for i, block in enumerate(model.transformer.blocks):
        rk = reader_keep_ if reader_masks is None else reader_masks[i]
        plain_writers = writer_keep is None or after_step
        block = _weight_masked_block(
            block,
            None if plain_writers else writer_keep[i + 1],
            None if plain_writers or writer_outward is None else writer_outward[i + 1],
            rk if i in reader_blocks else None,
        )
        if after_step and writer_keep is not None:
            ok = writer_keep[i + 1]
            ow = jnp.ones(()) if writer_outward is None else writer_outward[i + 1]
            x = written(block, x, ok, ow)
        else:
            x = run_block(block, x)
        states.append(x)
    return jnp.stack(states), (x @ model.transformer.readout.T) * model.s_z()


@dataclass(frozen=True)
class RouteSpec:
    """GR on e₁: where the masks act, and how the pull mask is shared out over a labelled context.

    *slices* are the slices the pull mask acts on (the anchor's `anchor_slices`), and *push_slices* the ones the
    push acts on (the anchor's anti slices; `None` is every slice). *axes* is the anchored direction, as for the
    anchor.

    *tau* and *slice_tau* focus the pull mask the way the anchor pools its pull. With *tau* set, each labelled
    context shares its e₁ gradient out over its positions by the softmin of `1 − cos` at that temperature (the
    weights `pooled_anchor_term` puts on its positions), scaled so the weights average 1 over the context: positions
    whose state already leans toward e₁ take more of the routed gradient. With *slice_tau* set too, the slices are
    weighted the same way, by the softmin over slices of each slice's pooled `1 − cos`. `None` shares it evenly.
    Focusing reads the stream once more without gradients, so it costs a forward pass.

    *shield_embedding* stops a labelled context from updating the embedding table: its gradient at the embedding
    slice is scaled by `1 − route`, on every component. Without it the table receives, from a labelled context, only
    the gradient that came back along the axes, much of it straight down the residual path onto the axis components
    of the token embeddings.

    *anti_term* makes the push the anchor's own anti-subspace term in the loss (`anti_subspace_term`, weighted per
    slice by the push vector) in place of a mask on the gradient through the axes: the hybrid of the pull mask with
    the anchor's geometric push.

    *reader_mask* limits what a labelled context teaches the readers of the pulled slices (`reader_keep`): its task
    loss updates their input weights only where they read the axes. It is a mask on parameter gradients, as SGTM's
    are, where the pull mask is a mask on the gradient through the states; the two can be used together.
    """

    slices: tuple[int, ...] = (1, 2, 3)
    push_slices: tuple[int, ...] | None = None
    axes: tuple[int, ...] = ANCHOR_AXES
    tau: float | None = None
    slice_tau: float | None = None
    scheduled_focus: bool = False
    """Whether the two focusing temperatures move over training. The step then takes them as an input (`taus`),
    and `tau` and `slice_tau` fix only the form of the focus, so `tau` must be set."""
    focus_selects: bool = False
    """Whether the focus weights decide where the pull mask is on, in place of how the e₁ gradient is shared out.
    Each weight is divided by the largest in its context and slice, and the mask strength at a position is scaled
    by the result: the position that leans most toward e₁ has the whole mask, and a position that leans little
    keeps nearly all of its gradient, off the axes too. The axis components keep their plain gradient everywhere.
    The weights of the slices (`slice_tau`) cancel in the division, so they have no effect here. Needs `tau`."""
    focus_selects_slices: bool = False
    """Under `focus_selects`, divide each weight by the largest in its context over every pulled slice, where the
    default divides slice by slice. The weights of the slices then count: only the slice that leans most toward e₁
    has a position with the whole mask, and a slice with no lean keeps nearly all of its gradient. Needs
    `slice_tau`."""
    focus_abs: bool = False
    """Focus on the size of the alignment in place of its signed value, so that a state along −e₁ can lead its
    context as one along e₁ can. Routing does not set the sign of what it places on the axis."""
    shield_embedding: bool = False
    clean_embedding: bool = False
    """Hold the embedding table off the axis for the whole run: after every step the anchor-axis component of every
    token embedding is zeroed and the embeddings are put back on the sphere (`clean_embedding_rows`).
    `train_routed` does the same to the initial table, so no token embedding ever has a component on the axis."""
    push_outward: bool = False
    """Whether the push turns down only the part of the axis gradient that points away from zero (`mute_outward`),
    so a context keeps the gradient that would move its state toward zero on the axis and loses some of what would
    move it further out. The default turns down the axis gradient whichever way it points."""
    push_unlabelled: bool = False
    """Whether the push acts on the unlabelled contexts alone. By default it turns down the e₁ gradient at every
    position the pull mask leaves partly open, those of labelled contexts included; with this set, a labelled
    context keeps its whole e₁ gradient wherever the pull mask does not act."""
    writer_decay: bool = False
    """Whether the push vector acts as a decay on the writers in place of a mask: after each update, the e₁ rows
    (`axes`) of the output projections of block *b* (attention and MLP), which write slice *b + 1*, are scaled by
    `1 − push[b + 1]`, before the weights are renormalized. It acts on every step whatever the labels; the caller
    scales the push by the learning rate (`train_routed`), as decoupled weight decay is."""
    update_mute: bool = False
    """Whether the push vector mutes the update of the writers in place of the backprop: the task gradient of the
    contexts with no label (`labelled == 0`) is taken apart from that of the labelled ones, and on the e₁ rows of
    the output projections of block *b* its part that would move a weight away from zero (`g · w < 0`) is scaled
    by `1 − push[b + 1]`. The labelled contexts and every other weight keep their whole gradient."""
    block_local: bool = False
    """Whether the masks act on each block's own update alone: the masks at slice *i + 1* (the pull mask, and the
    push or its outward form) scale the gradient that reaches the parameters of block *i*, which writes that slice,
    and the gradient passed back to earlier blocks is plain. The masks then act once on each block, where on the
    backprop the mask at a slice reaches every block before it, compounding with depth. The embedding table keeps
    the mask at slice 0 as before. It costs a second forward pass of each block."""
    focus_gradient: bool = False
    """Whether the size of the gradient arriving at each state sets the pull mask strength there, in place of its
    alignment with e₁: within each labelled line and pulled slice, the state with the largest gradient has the
    whole mask, and another state `(s / s_lead)^(1/τ)` of it (`route_by_gradient`). It is read inside the backward
    pass, so it costs nothing more, and each slice is normalized on its own. Needs `tau` (the schedule of τ, as
    for the alignment focus); `slice_tau`, `focus_selects` and `focus_abs` are unused."""
    focus_gradient_share: bool = False
    """Under `focus_gradient`, score each state by the share of its gradient along the axes (the size of the axis
    components over the size of the rest) in place of the size of the whole gradient. The scores spread wider than
    the alignment, so the same sharpness needs a higher `tau`."""
    focus_gradient_slices: bool = False
    """Under `focus_gradient`, take the leader over every pulled slice of the line, so that only the slice with the
    largest gradient has a state with the whole mask. One backward pass cannot do this (the deeper slices are masked
    before the earlier slices' gradients exist), so the step first runs a plain backward pass for the gradients
    (`state_gradients`), costing a forward and a backward more."""
    writers_only: bool = False
    """Under `block_local`, whether the masks reach only the block's output projections (attention and MLP), the
    weights that write onto the stream. The block's readers (the attention's query, key and value projection and the
    MLP's up-projection) and its gains learn from the plain gradient, as the earlier blocks do."""
    anti_term: bool = False
    reader_mask: bool = False
    writer_update: bool = False
    """Whether the masks act on the writers' weight gradients alone, in place of the gradient through the states:
    the masks at slice *i + 1* (the pull mask, and the push or its outward form) scale, position by position, the
    gradient that reaches the weights of the output projections of block *i* (attention and MLP), taken at the
    projection outputs. Every other weight, and the gradient passed back through the stream, is plain. An outward
    push then mutes the part that would grow the size of the projection output along the axes. It runs in one
    backward pass (`masked_matmul`); the masks act before nGPT normalizes and interpolates the output, where
    `block_local` masks act after."""
    reader_update: bool = False
    """Whether a labelled position teaches the readers of the pulled slices only through the axes, position by
    position: the query, key and value projection and the MLP up-projection of block *i*, for *i* in `slices`,
    take their weight gradient from the axis components of their input at the positions weighted by `labelled`,
    and from every component elsewhere. The one-pass, per-position form of `reader_mask` (`masked_matmul`)."""
    reader_scale: float = 1.0
    """Under `reader_weighted`, the share of the pull mask that the readers take: their mask removes this share of
    what the pull mask removes from the writer of the slice they read."""
    writer_step: bool = False
    """Under `writer_update`, whether each writer is masked at the state after its nGPT step in place of at its
    projection output: the attention writer at the state between the attention and the MLP, the MLP writer at the
    block output. For the MLP writer this is the weight gradient of `writers_only`; for the attention writer it
    masks after the pullback through the MLP where `writers_only` masks before. One backward pass
    (`masked_write`)."""
    reader_weighted: bool = False
    """Under `reader_update`, whether the readers of block *i* take the pull mask of slice *i* on their input, in
    place of a whole mask at every labelled position: scaled by the route strength and the focus, as the writer of
    that slice is."""


def reader_keep(model: NGPT, spec: RouteSpec) -> PyTree:
    """A pytree like the model's trainable arrays: what a labelled context may update under `spec.reader_mask`.

    It is 1 everywhere except on the input weights of the blocks that read a pulled slice (block *i* reads slice
    *i*): the query, key and value projection of the attention and the up-projection of the MLP, which reads the
    state after the attention step. There it is 1 on the columns that read `spec.axes` and 0 on every other
    column, so a labelled context teaches those readers only how to use the axes.
    """
    params = eqx.filter(model, eqx.is_inexact_array)
    keep = jax.tree.map(jnp.ones_like, params)
    blocks = model.transformer.blocks
    for i in sorted(set(spec.slices)):
        if i >= len(blocks):
            continue
        cols = jnp.zeros(blocks[i].attn.qkv.weight.shape[1]).at[jnp.asarray(spec.axes)].set(1.0)
        keep = eqx.tree_at(
            lambda m, i=i: (m.transformer.blocks[i].attn.qkv.weight, m.transformer.blocks[i].mlp.fc.weight),
            keep,
            (
                jnp.broadcast_to(cols[None, :], blocks[i].attn.qkv.weight.shape),
                jnp.broadcast_to(cols[None, :], blocks[i].mlp.fc.weight.shape),
            ),
        )
    return keep


def _writer_rows(model: PyTree) -> list:
    """The output projections of every block, in block order: attention then MLP."""
    return [w for b in model.transformer.blocks for w in (b.attn.proj.weight, b.mlp.proj.weight)]


def _writer_keep(model: NGPT, push: Float[Array, " L1"]) -> list:
    return [1.0 - push[b + 1] for b in range(len(model.transformer.blocks)) for _ in range(2)]


def decay_writer_rows(model: NGPT, push: Float[Array, " L1"], axes: tuple[int, ...]) -> NGPT:
    """Scale the e₁ rows of the writers of block *b* by `1 − push[b + 1]` (see `RouteSpec.writer_decay`)."""
    rows = jnp.asarray(axes)
    new = [w.at[rows].multiply(k) for w, k in zip(_writer_rows(model), _writer_keep(model, push), strict=True)]
    return eqx.tree_at(_writer_rows, model, new)


def mute_writer_growth(grads: PyTree, model: NGPT, push: Float[Array, " L1"], axes: tuple[int, ...]) -> PyTree:
    """Scale the part of *grads* on the writers' e₁ rows that would move a weight away from zero by
    `1 − push[b + 1]` (see `RouteSpec.update_mute`). *grads* has the structure of the model's trainable arrays.
    """
    rows = jnp.asarray(axes)

    def one(g, w, k):
        gr, wr = g[rows], w[rows]
        return g.at[rows].set(jnp.where(gr * wr < 0, gr * k, gr))

    keep = _writer_keep(model, push)
    new = [one(g, w, k) for g, w, k in zip(_writer_rows(grads), _writer_rows(model), keep, strict=True)]
    return eqx.tree_at(_writer_rows, grads, new)


def _focus_weights(
    cos: Float[Array, "S B T"],
    member: Bool[Array, "B T N"],
    tau: float | Float[Array, ""],
    slice_tau: float | Float[Array, ""] | None,
) -> Float[Array, "S B T"]:
    """The pull mask weight of each labelled position and slice, averaging 1 over each line (see `RouteSpec`).

    *member* says which labelled line each position belongs to. Positions outside every labelled line get 0.
    """
    x = 1.0 - cos  # (S, B, T)
    sel = member[None]  # (1, B, T, N)
    count = member.sum(axis=1)  # (B, N)
    labeled = count > 0
    xw = jnp.where(sel, x[..., None], jnp.inf)  # (S, B, T, N)
    lmin = jnp.where(labeled, xw.min(axis=2), 0.0)  # (S, B, N)
    z = jnp.where(sel, jnp.exp(-(x[..., None] - lmin[:, :, None, :]) / tau), 0.0)  # (S, B, T, N)
    zsum = z.sum(axis=2)  # (S, B, N)
    w_pos = z / jnp.where(labeled, zsum, 1.0)[:, :, None, :] * count[None, :, None, :]  # mean 1 per line and slice
    if slice_tau is None:
        w = w_pos
    else:
        pooled = lmin - tau * jnp.log(jnp.where(labeled, zsum / jnp.maximum(count, 1), 1.0))  # (S, B, N)
        p = jax.nn.softmax(-pooled / slice_tau, axis=0) * cos.shape[0]  # mean 1 over slices
        w = w_pos * p[:, :, None, :]
    return w.sum(axis=-1)  # each position is in one line at most


def routing_masks(
    states: Float[Array, "L1 B T C"],
    labelled: Float[Array, "B T"],
    line_id: Int[Array, "B T"],
    n_lines: int,
    route: Float[Array, ""],
    push: Float[Array, " L1"],
    spec: RouteSpec,
    focus_taus: tuple[Float[Array, ""], Float[Array, ""]] | None = None,
    gate: Float[Array, "S B T"] | None = None,
) -> Float[Array, "L1 B T C"]:
    """The gradient mask at every slice, position and component, for GR on e₁.

    *labelled* is the weight of the routing at each position: 1 on a labelled context the crop policy keeps, 0
    elsewhere. *route* is the scheduled strength of the pull mask, from 0 (no routing) to 1 (the gradient off the
    axes removed). At a labelled position of a pulled slice the off-axis components keep `1 − r` of their gradient
    and the axis components `(1 − r)(1 − push) + r·focus`, where `r = route × labelled`; everywhere else the axis
    components keep `1 − push` (on unlabelled contexts alone, under `spec.push_unlabelled`) and the rest all of it.
    *push* has one entry per slice, zero where it does not act.
    *states* are read for focusing only, without gradients. *focus_taus* gives the two focusing temperatures
    (positions, slices) at this step, in place of `spec.tau` and `spec.slice_tau` (`RouteSpec.scheduled_focus`).
    Under `spec.focus_selects` the focus scales `r` at each position and the focus in the formula is 1.
    Under `spec.focus_gradient`, *gate* (from `gradient_gate`, one row per pulled slice) replaces `r` at the pulled
    slices; without it the pull mask is left to `route_by_gradient` and `r` is 0 here.
    """
    L1, B, T, C = states.shape
    on_axes = jnp.zeros(C).at[jnp.asarray(spec.axes)].set(1.0)
    pulled = np.zeros(L1, np.float32)
    pulled[list(spec.slices)] = 1.0
    r = route * labelled[None] * jnp.asarray(pulled)[:, None, None]  # (L1, B, T)
    if spec.focus_gradient and gate is not None:
        r = jnp.zeros_like(r).at[jnp.asarray(tuple(sorted(spec.slices)))].set(gate)  # from `gradient_gate`
        focus = jnp.ones((L1, B, T))
    elif spec.focus_gradient:
        r = jnp.zeros_like(r)  # the pull mask acts in the backward pass, from the gradient (`route_by_gradient`)
        focus = jnp.ones((L1, B, T))
    elif spec.tau is None:
        focus = jnp.ones((L1, B, T))
    else:
        sel = tuple(sorted(spec.slices))
        cos = axes_alignment(jax.lax.stop_gradient(states[jnp.asarray(sel)]), spec.axes)  # (S, B, T)
        if spec.focus_abs:
            cos = jnp.abs(cos)
        member = (line_id[..., None] == jnp.arange(n_lines)) & (labelled[..., None] > 0)
        tau, slice_tau = (spec.tau, spec.slice_tau) if focus_taus is None else focus_taus
        w = _focus_weights(cos, member, tau, None if spec.slice_tau is None else slice_tau)
        if spec.focus_selects:
            top = jnp.where(member[None], w[..., None], 0.0).max(axis=2)  # (S, B, N): the largest weight of each line
            if spec.focus_selects_slices:
                top = jnp.broadcast_to(top.max(axis=0, keepdims=True), top.shape)
            top_here = (member[None] * top[:, :, None, :]).sum(axis=-1)  # (S, B, T)
            r = r.at[jnp.asarray(sel)].multiply(w / jnp.maximum(top_here, 1e-12))
            focus = jnp.ones((L1, B, T))
        else:
            focus = jnp.ones((L1, B, T)).at[jnp.asarray(sel)].set(w)
    keep = 1.0 - push[:, None, None]  # (L1, 1, 1)
    if spec.push_unlabelled:
        keep = jnp.where(labelled[None] > 0, 1.0, keep)  # (L1, B, T)
    axis_w = (1.0 - r) * keep + r * focus
    off_w = 1.0 - r
    masks = off_w[..., None] * (1.0 - on_axes) + axis_w[..., None] * on_axes
    if spec.shield_embedding:
        masks = masks.at[0].multiply((1.0 - route * labelled)[..., None])
    return masks


def outward_masks(
    push: Float[Array, " L1"], labelled: Float[Array, "B T"], width: int, spec: RouteSpec
) -> Float[Array, "L1 B T C"]:
    """The weights `mute_outward` puts on the gradient at every slice, position and component, for a push under
    `spec.push_outward`: `1 − push` on the axis components (of the unlabelled positions alone, under
    `spec.push_unlabelled`), and 1 everywhere else.
    """
    on_axes = jnp.zeros(width).at[jnp.asarray(spec.axes)].set(1.0)
    open_to = (labelled <= 0) if spec.push_unlabelled else jnp.ones_like(labelled, dtype=bool)
    muted = push[:, None, None] * open_to[None]  # (L1, B, T)
    return 1.0 - muted[..., None] * on_axes


def _join_two_part(g_rest: PyTree, g_lab: PyTree, model: NGPT, spec: RouteSpec, push: Float[Array, " L1"]) -> PyTree:
    """Sum the two parts of the gradient, muting the rest on the writers (`update_mute`) or keeping the labelled part
    off the readers' other input columns (`reader_mask`).
    """
    if spec.update_mute:
        return jax.tree.map(jnp.add, mute_writer_growth(g_rest, model, push, spec.axes), g_lab)
    return jax.tree.map(lambda a, b, k: a + b * k, g_rest, g_lab, reader_keep(model, spec))


def _two_part_grads(model: NGPT, x, y, lab, masks, outward, terms, block_local: bool = False,
                    writers_only: bool = False) -> tuple:  # fmt: skip
    """The gradients of the task loss on the positions weighted by *lab* and on the rest (with the *terms* on the
    states), from one forward pass; also the task loss and the states.
    """
    params, static = eqx.partition(model, eqx.is_inexact_array)
    scored = (y != 0).astype(jnp.float32)
    n = jnp.maximum(jnp.sum(scored), 1.0)
    lab = lab * scored

    def parts(p):
        states, logits = stream_and_logits_routed(
            eqx.combine(p, static), x, masks, outward, block_local, writers_only=writers_only
        )
        losses = _per_token_ce(logits, y)
        extra = terms(states)
        return (jnp.sum(losses * (scored - lab)) / n + extra, jnp.sum(losses * lab) / n), (states, extra)

    (rest, lab_loss), pullback, (states, extra) = jax.vjp(parts, params, has_aux=True)
    (g_rest,) = pullback((jnp.ones(()), jnp.zeros(())))
    (g_lab,) = pullback((jnp.zeros(()), jnp.ones(())))
    return g_rest, g_lab, rest + lab_loss - extra, states


def _gradient_gate_over_slices(model, x, y, spec: RouteSpec, labelled, line_id, n_lines: int, route, focus_taus):
    """The pull mask strengths of a gradient focus over slices (`RouteSpec.focus_gradient_slices`), from a plain
    backward pass, or `None` without one.
    """
    if not spec.focus_gradient_slices:
        return None
    pulled = jnp.asarray(tuple(sorted(spec.slices)))
    g = jax.lax.stop_gradient(state_gradients(model, x, y))[pulled]
    member = ((line_id[..., None] == jnp.arange(n_lines)) & (labelled[..., None] > 0)).astype(jnp.float32)
    tau = jnp.asarray(spec.tau) if focus_taus is None else focus_taus[0]
    r = jnp.broadcast_to(route * labelled, g.shape[:-1])
    on_axes = jnp.zeros(g.shape[-1]).at[jnp.asarray(spec.axes)].set(1.0) if spec.focus_gradient_share else None
    return gradient_gate(g, r, member, tau, on_axes)


def _by_gradient(spec: RouteSpec, labelled, line_id, n_lines: int, route, focus_taus, L1: int, width: int):
    """The arguments `stream_and_logits_routed` takes for a gradient focus, or `None` without one."""
    if not spec.focus_gradient or spec.focus_gradient_slices:
        return None
    member = ((line_id[..., None] == jnp.arange(n_lines)) & (labelled[..., None] > 0)).astype(jnp.float32)
    tau = jnp.asarray(spec.tau) if focus_taus is None else focus_taus[0]
    pulled = tuple(sorted(spec.slices))
    r_all = jnp.zeros((L1, *labelled.shape)).at[jnp.asarray(pulled)].set(route * labelled)
    on_axes = jnp.zeros(width).at[jnp.asarray(spec.axes)].set(1.0)
    return r_all, member, tau, on_axes, pulled, jnp.asarray(float(spec.focus_gradient_share))


def _check_spec(spec: RouteSpec, pull: AnchorSpec | None) -> None:  # noqa: C901
    if pull is not None and pull.tau is None:
        raise ValueError("the pull term needs a pooled anchor (tau set)")
    if (spec.scheduled_focus or spec.focus_selects) and spec.tau is None:
        raise ValueError("a scheduled or selecting focus needs a focused mask (tau set)")
    if spec.writers_only and not spec.block_local:
        raise ValueError("writers_only needs block_local")
    if (spec.focus_gradient_slices or spec.focus_gradient_share) and not spec.focus_gradient:
        raise ValueError("a gradient focus over slices needs focus_gradient")
    if spec.focus_gradient and (spec.tau is None or spec.focus_selects or spec.update_mute or spec.reader_mask):
        raise ValueError("a gradient focus needs tau set, and works with neither a selecting focus nor two-part grads")
    if spec.focus_selects_slices and not (spec.focus_selects and spec.slice_tau is not None):
        raise ValueError("selecting over slices needs a selecting focus with slice_tau set")
    if spec.focus_gradient and (spec.writer_update or spec.reader_update or spec.writers_only):
        raise ValueError("a gradient focus reads the stream masks; it does not work with the weight masks")
    if spec.writer_step and not spec.writer_update:
        raise ValueError("writer_step needs writer_update")
    if spec.writer_step and spec.update_mute:
        raise ValueError("writer_step masks the writers itself; it takes no update_mute")
    if spec.reader_weighted and not spec.reader_update:
        raise ValueError("reader_weighted needs reader_update")
    if (spec.writer_update or spec.reader_update) and spec.block_local:
        raise ValueError("weight masks and block-local masks are two forms of the same mask; pick one")


def _routed_grads(spec: RouteSpec, n_lines: int, pull: AnchorSpec | None, two_part: bool = True):  # noqa: C901
    """The gradient of one routed step (`make_routed_train_step`), before the optimizer: a function of the model and
    the step inputs that returns the gradient, the task loss, the states, the routing weight of each position
    (`labelled`), the live positions and the push vector as placed on its slices. Without *two_part*, the gradient
    is pulled back once, and `update_mute` and `reader_mask` are left to the caller.
    """
    _check_spec(spec, pull)
    pull_w = None if pull is None or pull.slice_w is None else jnp.asarray(pull.slice_w, dtype=jnp.float32)
    push_sel = None if spec.push_slices is None else tuple(sorted(spec.push_slices))
    pull_sel = tuple(sorted(spec.slices))
    weight_masks = spec.writer_update or spec.reader_update

    def grads_of(model, x, y, mask, line_id, route, push, line_w, taus):
        L1 = len(model.transformer.blocks) + 1
        push_v = push if push_sel is None else push * jnp.zeros(L1).at[jnp.asarray(push_sel)].set(1.0)
        labelled = mask if line_w is None else mask * jnp.take_along_axis(line_w, line_id, axis=1)
        live = (x != 0).astype(jnp.float32)
        if spec.tau is not None and not spec.focus_gradient:
            states0 = jax.lax.stop_gradient(model.residual_stream(x))
        else:
            states0 = jnp.zeros((L1, *x.shape, model.transformer.wte.shape[1]))

        off_mask = spec.anti_term or spec.push_outward or spec.writer_decay or spec.update_mute
        mask_push = jnp.zeros_like(push_v) if off_mask else push_v
        focus_taus = (taus[1], taus[2]) if spec.scheduled_focus and taus is not None else None
        gate = _gradient_gate_over_slices(model, x, y, spec, labelled, line_id, n_lines, route, focus_taus)
        masks = routing_masks(states0, labelled, line_id, n_lines, route, mask_push, spec, focus_taus, gate)
        outward = outward_masks(push_v, labelled, states0.shape[-1], spec) if spec.push_outward else None
        by_gradient = _by_gradient(spec, labelled, line_id, n_lines, route, focus_taus, L1, states0.shape[-1])

        def terms(states):
            loss = jnp.zeros(())
            if spec.anti_term:
                loss = loss + anti_subspace_term(states, live, spec.axes, slice_w=push_v)
            if pull is not None and taus is not None:
                term = pooled_anchor_term(
                    _take_slices(states, pull_sel),
                    mask,
                    line_id,
                    n_lines,
                    taus[1],
                    spec.axes,
                    line_w,
                    None,
                    pull.hinge,
                    pull.pool_slices,
                    None if pull.slice_tau is None else taus[2],
                    pull_w,
                )
                loss = loss + taus[0] * term
            return loss

        def stream(m):
            if weight_masks:
                return stream_and_logits_weight_masked(
                    m,
                    x,
                    masks if spec.writer_update else None,
                    outward if spec.writer_update else None,
                    labelled if spec.reader_update and not spec.reader_weighted else None,
                    pull_sel,
                    spec.axes,
                    1.0 - spec.reader_scale * (1.0 - masks) if spec.reader_update and spec.reader_weighted else None,
                    spec.writer_step,
                )
            return stream_and_logits_routed(
                m, x, masks, outward, spec.block_local, by_gradient, writers_only=spec.writers_only
            )

        def loss_fn(m):
            states, logits = stream(m)
            task = cross_entropy(logits, y)
            return task + terms(states), (task, states)

        if two_part and (spec.update_mute or spec.reader_mask):
            if weight_masks:
                raise ValueError("the two-part masks need the stream masks; use the weight-mask forms alone")
            # The task loss in two parts by position, pulled back separately through one forward pass, as in the
            # SGTM step: the labelled contexts, and the rest with the terms on the states. Under `reader_mask` the
            # labelled part is kept off the readers' other input columns; under `update_mute` the rest is muted on
            # the writers.
            lab = (labelled > 0).astype(jnp.float32) if spec.update_mute else labelled
            g_rest, g_lab, task, states = _two_part_grads(
                model, x, y, lab, masks, outward, terms, spec.block_local, spec.writers_only
            )
            grads = _join_two_part(g_rest, g_lab, model, spec, push_v)
        else:
            (_, (task, states)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        return grads, task, states, labelled, live, push_v

    return grads_of


def _finish_step(model, opt_state, grads, optimizer, spec: RouteSpec, push_v):
    """Apply *grads* and the steps that follow every update: renormalizing, and the decay or the clean table."""
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
    model = eqx.apply_updates(model, updates)
    if spec.writer_decay:
        model = decay_writer_rows(model, push_v, spec.axes)
    model = model.normalize_weights()
    if spec.clean_embedding:
        model = clean_embedding_rows(model, jnp.arange(model.transformer.wte.shape[0]))
    return model, opt_state


def _views(states, labelled, live, spec: RouteSpec) -> tuple:
    """The two readings with no gradient: the mean `1 − cos` over the labelled positions at the pulled slices, and
    the mean `cos²` over every live position at the push slices. Each is a sum, the positions it counts, and the
    slices it counts over.
    """
    pull_sel = tuple(sorted(spec.slices))
    push_sel = None if spec.push_slices is None else tuple(sorted(spec.push_slices))
    cos = axes_alignment(jax.lax.stop_gradient(states), spec.axes)  # (L1, B, T)
    pulled = cos[jnp.asarray(pull_sel)]
    anti_cos = cos if push_sel is None else cos[jnp.asarray(push_sel)]
    return (
        (jnp.sum((1.0 - pulled) * labelled), jnp.sum(labelled), len(pull_sel)),
        (jnp.sum(anti_cos**2 * live), jnp.sum(live), anti_cos.shape[0]),
    )


def _mean_of(view) -> Float[Array, ""]:
    total, count, n_slices = view
    return total / (n_slices * (count + 1e-8))


def make_routed_train_step(
    optimizer: optax.GradientTransformation, spec: RouteSpec, n_lines: int, pull: AnchorSpec | None = None
):
    """Build a jitted training step for GR on e₁: cross-entropy alone, with the gradient masked by `routing_masks`.

    The step takes the anchored step's batch, `(x, y, mask, line_id)`, then the scheduled *route* strength and the
    *push* vector (one entry per slice), then the crop policy's line weights and, unused here, the retain mask, so
    `sca.compute.routing.train_routed` drives it and SGTM's step through one loop. It returns the model, the
    optimizer state, the task loss, and two readings with no gradient: the mean `1 − cos` over the labelled
    positions at the pulled slices (the anchor term's view), and the mean `cos²` over every live position at the
    push slices (the anti term's view).

    *pull* adds the anchor's own pull to the loss beside the masks: `pooled_anchor_term` on the slices the pull mask
    acts on, pooled as *pull* says (it needs `tau` set). The step then takes `taus`, a vector of the pull weight and
    the two pooling temperatures at this step. Under `spec.scheduled_focus` the step takes `taus` too, and the
    same two temperatures focus the mask. With `spec.anti_term` as well, and the masks at a route strength of
    zero, the step is the anchored step.
    """
    grads_of = _routed_grads(spec, n_lines, pull)

    @eqx.filter_jit
    def train_step(
        model: NGPT,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        mask: Float[Array, "B T"],
        line_id: Int[Array, "B T"],
        route: Float[Array, ""],
        push: Float[Array, " L1"],
        line_w: Float[Array, "B N"] | None = None,
        retain: Float[Array, "B T"] | None = None,
        taus: Float[Array, " 3"] | None = None,
    ):
        del retain
        if (pull is not None or spec.scheduled_focus) != (taus is not None):
            raise ValueError("pass taus exactly when the step has a pull term or a scheduled focus")
        grads, task, states, labelled, live, push_v = grads_of(model, x, y, mask, line_id, route, push, line_w, taus)
        model, opt_state = _finish_step(model, opt_state, grads, optimizer, spec, push_v)
        pull_view, anti_view = _views(states, labelled, live, spec)
        return model, opt_state, task, _mean_of(pull_view), _mean_of(anti_view)

    return train_step


# =============================================================================================
# SGTM: set-aside heads and units
# =============================================================================================


@dataclass(frozen=True)
class SetAside:
    """The heads and MLP units SGTM sets aside for the concept, the same in every block named.

    *heads* and *units* are indices within a block; *blocks* are 0-based block indices, `None` for every block.
    The default, one head of eight and eight MLP units of 256, is SGTM's one head and about 3% of the MLP; one head
    here is an eighth of the attention, where SGTM's was a thirty-second.

    Every other parameter (the embedding and readout tables, the scalar gains) is a retain parameter, as in SGTM's
    default.
    """

    heads: tuple[int, ...] = (0,)
    units: tuple[int, ...] = field(default_factory=lambda: tuple(range(8)))
    blocks: tuple[int, ...] | None = None

    def in_block(self, i: int) -> bool:
        return self.blocks is None or i in self.blocks


def _gated_attention(
    attn: CausalSelfAttention,
    x: Float[Array, "B T C"],
    enc,
    allowed: Bool[Array, "B T T"],
    head_gate: Float[Array, "B T H"] | None,
) -> Float[Array, "B T C"]:
    """`CausalSelfAttention.__call__` with each head's output at each position multiplied by *head_gate*."""
    _B, T, _C = x.shape
    q, k, v = jnp.split(attn.qkv(x), [attn.n_kq_tot, 2 * attn.n_kq_tot], axis=-1)
    q = split_heads(q, attn.n_head)
    k = split_heads(k, attn.n_head)
    v = split_heads(v, attn.n_head)
    q, k = enc(q, k)
    q = normalize(q)
    k = normalize(k)
    att = (q @ k.swapaxes(-2, -1)) * attn.s_qk()
    att = jnp.where(allowed[:, None], att, -jnp.inf)
    att = jax.nn.softmax(att, axis=-1)
    y = att @ v  # (B, H, T, D)
    if head_gate is not None:
        y = y * head_gate.swapaxes(1, 2)[..., None]
    return attn.proj(merge_heads(y))


def _gated_block(
    block: Block,
    h: Float[Array, "B T C"],
    enc,
    allowed: Bool[Array, "B T T"],
    head_gate: Float[Array, "B T H"] | None,
    unit_gate: Float[Array, "B T F"] | None,
) -> Float[Array, "B T C"]:
    """`Block.__call__` with the set-aside heads and units gated per position."""
    h = block._step(h, _gated_attention(block.attn, h, enc, allowed, head_gate), block.s_attn)
    mlp = block.mlp
    a = jax.nn.gelu(mlp.fc(h) * (mlp.s_u() * mlp.su_base), approximate=False)
    if unit_gate is not None:
        a = a * unit_gate
    return block._step(h, mlp.proj(a), block.s_mlp)


def _gates(spec: SetAside, off: Float[Array, "B T"], n_head: int, n_ff: int):
    """The per-position head and unit gates: 1 everywhere except the set-aside parts where *off* is 1."""
    head_set = jnp.zeros(n_head).at[jnp.asarray(spec.heads)].set(1.0)
    unit_set = jnp.zeros(n_ff).at[jnp.asarray(spec.units)].set(1.0)
    return 1.0 - off[..., None] * head_set, 1.0 - off[..., None] * unit_set


def stream_and_logits_set_aside(
    model: NGPT, idx: Int[Array, "B T"], spec: SetAside, off: Float[Array, "B T"] | None
) -> tuple[Float[Array, "L1 B T C"], Float[Array, "B T V"]]:
    """The stream and logits with the set-aside heads and units switched off where *off* is 1 (SGTM's forward mask
    on retain-labelled contexts). `None` is the model's own forward pass.
    """
    x = model.embed(idx)
    states = [x]
    enc = model.transformer.rotary_enc
    allowed = model.attention_mask(idx)
    blocks = model.transformer.blocks
    if off is None:
        hg = ug = None
    else:
        hg, ug = _gates(spec, off, blocks[0].attn.n_head, blocks[0].mlp.fc.weight.shape[0])
    for i, block in enumerate(blocks):
        on = off is not None and spec.in_block(i)
        x = _gated_block(block, x, enc, allowed, hg if on else None, ug if on else None)
        states.append(x)
    return jnp.stack(states), (x @ model.transformer.readout.T) * model.s_z()


def set_aside_mask(model: NGPT, spec: SetAside) -> PyTree:
    """A pytree like the model's trainable arrays, 1 on the set-aside parameters and 0 on every other.

    Per block: the query, key and value rows of each set-aside head, its columns of the output projection, and the
    up-projection rows and down-projection columns of each set-aside unit.
    """
    params = eqx.filter(model, eqx.is_inexact_array)
    mask = jax.tree.map(jnp.zeros_like, params)
    for i, b in enumerate(model.transformer.blocks):
        if not spec.in_block(i):
            continue
        a, mlp = b.attn, b.mlp
        d = a.n_kq_tot // a.n_head
        rows = np.zeros(a.qkv.weight.shape[0], np.float32)
        cols = np.zeros(a.proj.weight.shape[1], np.float32)
        for h in spec.heads:
            for part in range(3):
                rows[part * a.n_kq_tot + h * d : part * a.n_kq_tot + (h + 1) * d] = 1.0
            cols[h * d : (h + 1) * d] = 1.0
        units = np.zeros(mlp.fc.weight.shape[0], np.float32)
        units[list(spec.units)] = 1.0
        mask = eqx.tree_at(
            lambda m, i=i: (
                m.transformer.blocks[i].attn.qkv.weight,
                m.transformer.blocks[i].attn.proj.weight,
                m.transformer.blocks[i].mlp.fc.weight,
                m.transformer.blocks[i].mlp.proj.weight,
            ),
            mask,
            (
                jnp.broadcast_to(jnp.asarray(rows)[:, None], a.qkv.weight.shape),
                jnp.broadcast_to(jnp.asarray(cols)[None, :], a.proj.weight.shape),
                jnp.broadcast_to(jnp.asarray(units)[:, None], mlp.fc.weight.shape),
                jnp.broadcast_to(jnp.asarray(units)[None, :], mlp.proj.weight.shape),
            ),
        )
    return mask


def _per_token_ce(logits: Float[Array, "B T V"], targets: Int[Array, "B T"]) -> Float[Array, "B T"]:
    """`sca.training.loop.cross_entropy` before its mean: the loss at every position."""
    target = targets[..., None] == jnp.arange(logits.shape[-1])
    return jax.nn.logsumexp(logits, axis=-1) - jnp.where(target, logits, 0.0).sum(-1)


def make_sgtm_train_step(optimizer: optax.GradientTransformation, spec: SetAside):
    """Build a jitted training step for SGTM.

    The loss is the plain cross-entropy over the batch, from one forward pass in which the retain-labelled contexts
    (*retain*) run with the set-aside parts switched off. It is split in two by position: the labelled contexts
    (*mask*) and the rest. Each part is pulled back separately through that one forward pass, and the gradient of
    the labelled part is kept on the set-aside parameters only, so a labelled context updates nothing else. The sum
    of the two is the plain gradient wherever no context is labelled.

    With Adam, a parameter whose gradient is masked on a step still moves by its momentum from earlier steps. SGTM
    masks the gradient before the optimizer too, so this is the method as published.

    The call shape is `make_routed_train_step`'s; *route*, *push*, *line_id* and *line_w* are unused. It returns the
    model, the optimizer state, the task loss, the loss on the labelled positions, and the share of live positions
    that ran with the set-aside parts switched off.
    """

    @eqx.filter_jit
    def train_step(
        model: NGPT,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        mask: Float[Array, "B T"],
        line_id: Int[Array, "B T"],
        route: Float[Array, ""],
        push: Float[Array, " L1"],
        line_w: Float[Array, "B N"] | None = None,
        retain: Float[Array, "B T"] | None = None,
    ):
        del line_id, route, push, line_w
        off = jnp.zeros(x.shape) if retain is None else retain
        live = (y != 0).astype(jnp.float32)
        n = jnp.maximum(jnp.sum(live), 1.0)
        forget = mask * live
        params, static = eqx.partition(model, eqx.is_inexact_array)

        def parts(p):
            _, logits = stream_and_logits_set_aside(eqx.combine(p, static), x, spec, off)
            losses = _per_token_ce(logits, y)
            return jnp.sum(losses * (live - forget)) / n, jnp.sum(losses * forget) / n

        (rest, fgt), pullback = jax.vjp(parts, params)
        (g_rest,) = pullback((jnp.ones(()), jnp.zeros(())))
        (g_fgt,) = pullback((jnp.zeros(()), jnp.ones(())))
        keep = set_aside_mask(model, spec)
        grads = jax.tree.map(lambda a, b, k: a + b * k, g_rest, g_fgt, keep)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        model = eqx.apply_updates(model, updates)
        model = model.normalize_weights()
        share_off = jnp.sum(off * (x != 0)) / jnp.maximum(jnp.sum(x != 0), 1)
        return model, opt_state, rest + fgt, fgt, share_off

    return train_step


def remove_set_aside(model: NGPT, spec: SetAside, dose: float = 1.0) -> NGPT:
    """The model with the set-aside heads and units turned down by *dose*: SGTM's removal, graded.

    Scales the output-projection columns of each set-aside head and the down-projection columns of each set-aside
    unit by `1 − dose`, which is the forward mask of `stream_and_logits_set_aside` at every position (the sub-module
    output is linear in those columns). The weights are not put back on the sphere, so call this on a trained model
    and score it; do not train it further.
    """
    keep = 1.0 - dose
    for i, b in enumerate(model.transformer.blocks):
        if not spec.in_block(i):
            continue
        d = b.attn.n_kq_tot // b.attn.n_head
        cols = np.ones(b.attn.proj.weight.shape[1], np.float32)
        for h in spec.heads:
            cols[h * d : (h + 1) * d] = keep
        units = np.ones(b.mlp.proj.weight.shape[1], np.float32)
        units[list(spec.units)] = keep
        model = eqx.tree_at(
            lambda m, i=i: (m.transformer.blocks[i].attn.proj.weight, m.transformer.blocks[i].mlp.proj.weight),
            model,
            (b.attn.proj.weight * jnp.asarray(cols)[None, :], b.mlp.proj.weight * jnp.asarray(units)[None, :]),
        )
    return model


# =============================================================================================
# Labels
# =============================================================================================


def retain_draw(context_op: np.ndarray, anchored_op_id: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """A fixed draw of retain labels: each context whose op is not the anchored one is labelled with probability
    *rate*, once for the run. Indexed like *context_op*.
    """
    return (rng.random(len(context_op)) < rate) & (context_op != anchored_op_id)


def sample_routed_batches(
    data: Int[np.ndarray, " T"],
    data_config: DataConfig,
    model_config: ModelConfig,
    n_batches: int,
    rng: np.random.Generator,
    spec: LabelSpec,
    newline_id: int,
    min_line_tokens: int,
    crop: Crop | None = None,
    retain: np.ndarray | None = None,
    loss_mask: Int[np.ndarray, " T"] | None = None,
    roles: tuple[int, ...] | None = None,
    role_period: int = 0,
) -> Iterator[tuple]:
    """Yield *n_batches* of `(x, y, mask, line_id, line_w, retain_mask)` for the in-context grammar.

    `sample_anchored_batches` yields the first five under `context` keying with `lines=True` and this
    *crop* (all ones for `None`), drawn the same way from *rng*, so a run here sees the batches and concept labels
    of an anchored run at the same seed. *retain* is a boolean per context (`retain_draw`), or `None` for none; the
    retain mask is 1 at every position of a context it labels, and it draws nothing from *rng*.

    *roles* limits the concept mask to some positions of a labelled context: those whose offset from the start of
    the context, modulo *role_period* (the tokens per equation), is in *roles*. It uses the layout of the corpus,
    which real text does not give, so it serves as an oracle. `None` keeps every position; the draws are the same.
    """
    if spec.keying != "context":
        raise ValueError("sample_routed_batches needs context keying")

    block_size = model_config.block_size
    n_starts = len(data) - block_size - 1
    if n_starts < 1:
        raise ValueError(f"Corpus of {len(data)} tokens is too short for block size {block_size}")
    offsets = np.arange(block_size)
    n_lines = block_size // min_line_tokens + 2
    line_starts, ends, line_of = _line_table(data, newline_id)

    for _ in range(n_batches):
        starts = rng.integers(0, n_starts, size=data_config.batch_size)
        absolute = starts[:, None] + offsets
        x, y = data[absolute], data[absolute + 1]
        if data_config.padding_chance:
            for i in np.flatnonzero(rng.random(len(starts)) < data_config.padding_chance):
                pad_length = int(rng.integers(1, block_size // 3))
                x[i, :pad_length] = 0
                if pad_length > 1:
                    y[i, : pad_length - 1] = 0
        line = line_of[absolute]
        role = absolute - line_starts[line]
        line_tokens = ends[line] - line_starts[line]
        local = line - line[:, :1]
        if loss_mask is not None:
            y = np.where(loss_mask[np.minimum(absolute + 1, len(data) - 1)], 0, y)
        mask = _context_mask(spec, rng, line, local, role, n_lines, absolute) & (x != 0)
        if roles is not None:
            mask &= np.isin(role % role_period, roles)
        line_w = (
            np.ones((x.shape[0], n_lines), np.float32)
            if crop is None
            else _line_weights_in_order(crop, x, local, role, n_lines, line_tokens)
        )
        retain_mask = np.zeros(x.shape, bool) if retain is None else retain[line] & (x != 0)
        yield (
            x,
            y,
            mask.astype(np.float32),
            local.astype(np.int32),
            line_w.astype(np.float32),
            retain_mask.astype(np.float32),
        )


_LINE_TABLE: list = []
"""The last corpus `_line_table` read, with its table: one run trains on one corpus, epoch after epoch."""


def _line_table(data: np.ndarray, newline_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where each line of *data* starts and ends, and the line of every token, so a window looks its lines up in
    place of searching for them. Kept from one call to the next while the corpus is the same array.
    """
    from sca.data.incontext import line_boundaries

    if _LINE_TABLE and _LINE_TABLE[0] is data and _LINE_TABLE[1] == newline_id:
        return _LINE_TABLE[2]
    line_starts = line_boundaries(data, newline_id)
    ends = np.concatenate([line_starts[1:], [len(data)]])
    is_start = np.zeros(len(data), np.int32)
    is_start[line_starts] = 1
    line_of = (np.cumsum(is_start, dtype=np.int32) - 1).astype(np.int64)
    _LINE_TABLE[:] = [data, newline_id, (line_starts, ends, line_of)]
    return line_starts, ends, line_of


def _line_weights_in_order(crop: Crop, x, local, role, n_lines: int, line_tokens: np.ndarray) -> np.ndarray:
    """`sca.anchoring._line_weights` for windows cut from the corpus, where the positions of a line sit side by
    side with their roles rising: the first and last role in view of each line are then those at the two ends of
    its run of seen positions, read off directly in place of a minimum and a maximum taken position by position.
    """
    from sca.anchoring import crop_weight

    B = x.shape[0]
    seen = x != 0
    key = (np.arange(B)[:, None] * n_lines + local)[seen]
    edge = np.flatnonzero(key[1:] != key[:-1]) + 1
    head, tail = np.concatenate([[0], edge]), np.concatenate([edge, [len(key)]]) - 1
    seen_role = role[seen]
    first = np.full(B * n_lines, int(np.max(line_tokens)), np.int64)
    last = np.full(B * n_lines, -1, np.int64)
    lt = np.zeros(B * n_lines, np.int64)
    if len(key):
        at = key[head]
        first[at], last[at], lt[at] = (
            seen_role[head],
            seen_role[tail],
            np.broadcast_to(line_tokens, x.shape)[seen][head],
        )
    return crop_weight(crop, first.reshape(B, n_lines), last.reshape(B, n_lines), lt.reshape(B, n_lines))


# =============================================================================================
# Batches split by label
# =============================================================================================


def split_by_label(batch: tuple[np.ndarray, ...], slot: int) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Take the labelled lines out of a batch of `sample_routed_batches`.

    Every line with a routing weight (`mask` times its line weight) is copied to a row of its own, *slot* tokens
    long, from the start of the row, and its place in the batch is blanked (token 0, no target, no label), keeping
    its closing newline so the lines after it stay apart. Attention stays within a line and the positions are
    rotary, so each line gives the same gradient in either place.

    Returns the blanked batch, and the labelled lines as `(x, y, mask, line_w)`, one row each, with the line weight
    of each line.
    """
    x, y, mask, line_id, line_w, retain = batch
    B, T = x.shape
    lab_line = labelled_lines(mask, line_id, line_w)
    moved = np.argwhere(lab_line)
    order = np.full(line_w.shape, -1)
    order[moved[:, 0], moved[:, 1]] = np.arange(len(moved))
    k = order[np.arange(B)[:, None], line_id]  # (B, T): the row of each moved position, −1 where it stays
    sel = k >= 0
    # Each position's place in its line: the lines of a window come in order, so a line starts where the id changes.
    opens = np.ones((B, T), bool)
    opens[:, 1:] = line_id[:, 1:] != line_id[:, :-1]
    rank = np.arange(T)[None, :] - np.maximum.accumulate(np.where(opens, np.arange(T)[None, :], 0), axis=1)
    b_idx, t_idx = np.nonzero(sel)
    kk, rr = k[b_idx, t_idx], rank[b_idx, t_idx]
    if len(rr) and rr.max() >= slot:
        raise ValueError(f"a labelled line is longer than the slot ({slot} tokens)")
    lx = np.zeros((len(moved), slot), x.dtype)
    ly = np.zeros((len(moved), slot), y.dtype)
    lmask = np.zeros((len(moved), slot), mask.dtype)
    lx[kk, rr], ly[kk, rr], lmask[kk, rr] = x[b_idx, t_idx], y[b_idx, t_idx], mask[b_idx, t_idx]
    lw = line_w[moved[:, 0], moved[:, 1]]

    ux = x.copy()
    ends = _line_ends(line_id)
    ux[sel & ~ends] = 0
    uy = np.where(sel, 0, y).astype(y.dtype)
    umask = np.where(sel, 0, mask).astype(mask.dtype)
    return (ux, uy, umask, line_id, line_w, retain), (lx, ly, lmask, lw)


def labelled_lines(mask: np.ndarray, line_id: np.ndarray, line_w: np.ndarray) -> np.ndarray:
    """Whether each line of each window has a routing weight somewhere, shaped like *line_w*."""
    rows, cols = np.nonzero(mask * line_w[np.arange(len(mask))[:, None], line_id] > 0)
    out = np.zeros(line_w.shape, bool)
    out[rows, line_id[rows, cols]] = True
    return out


def _line_ends(line_id: np.ndarray) -> np.ndarray:
    """Whether each position is the last of its line in the window."""
    last = np.ones(line_id.shape, bool)
    last[:, :-1] = line_id[:, 1:] != line_id[:, :-1]
    return last


def pack_lines(lines: tuple[np.ndarray, ...], rows: int, n_lines: int) -> tuple[tuple[np.ndarray, ...], int]:
    """The labelled microbatch: the first *rows* of *lines* (`split_by_label`), padded with empty rows, as
    `(x, y, mask, line_id, line_w)` with one line per row; and how many lines did not fit.
    """
    lx, ly, lmask, lw = (a[:rows] for a in lines)
    n, slot = len(lx), lines[0].shape[1]
    pad = rows - n

    def padded(a):
        return np.concatenate([a, np.zeros((pad, *a.shape[1:]), a.dtype)])

    line_w = np.zeros((rows, n_lines), np.float32)
    line_w[:n, 0] = lw
    return (padded(lx), padded(ly), padded(lmask), np.zeros((rows, slot), np.int32), line_w), len(lines[0]) - n


class _RowSplit(eqx.Module):
    """A projection with one weight for the first *n* rows of a batch and another, of the same value, for the rest,
    so the two groups of rows give separate weight gradients from one backward pass.
    """

    first: eqx.Module
    rest: eqx.Module
    n: int = eqx.field(static=True)

    def __call__(self, x):
        return jnp.concatenate([self.first(x[: self.n]), self.rest(x[self.n :])])  # ty: ignore[not-callable]


def _split_targets(spec: RouteSpec, i: int):
    """Where block *i* takes separate weights for the labelled rows: the writers under `update_mute`, and the
    readers of a pulled slice under `reader_mask`.
    """
    writers, readers = spec.update_mute, spec.reader_mask and i in spec.slices

    def where(b):
        return ((b.attn.proj, b.mlp.proj) if writers else ()) + ((b.attn.qkv, b.mlp.fc) if readers else ())

    return where, writers, readers


def _fuse_lines(a: Array, per_row: int, width: int) -> Array:
    """The rows of a labelled microbatch, one slot each, laid *per_row* to a row of *width* (zeros fill the rest)."""
    rows, slot = a.shape[:2]
    n = -(-rows // per_row)
    a = jnp.concatenate([a, jnp.zeros((n * per_row - rows, *a.shape[1:]), a.dtype)])
    a = a.reshape(n, per_row * slot, *a.shape[2:])
    return jnp.concatenate([a, jnp.zeros((n, width - per_row * slot, *a.shape[2:]), a.dtype)], axis=1)


def _split_grads(spec: RouteSpec, n_lines: int, checkpoint: bool):  # noqa: C901
    """The gradient of one split step (`make_split_routed_step`), before the optimizer, from one forward and one
    backward pass over both microbatches. It returns what `_routed_grads` returns, on the joined batch.

    The backward pass is written out block by block: each block is pulled back on its own, and the masks act on
    the gradient passed between them. So the focus of the pull mask can read the states of the same forward pass,
    which a mask written into the forward pass could not (the mask at a slice depends on the slices after it).
    """
    from dataclasses import replace

    unlab_spec = replace(spec, tau=None, slice_tau=None, scheduled_focus=False, focus_selects=False,
                         focus_selects_slices=False, reader_update=False, reader_weighted=False)  # fmt: skip
    push_sel = None if spec.push_slices is None else tuple(sorted(spec.push_slices))
    pull_sel = tuple(sorted(spec.slices))
    weight_masks = spec.writer_update or spec.reader_update
    off_mask = spec.push_outward or spec.writer_decay or spec.update_mute

    def grads_of(model, x, y, line_id, route, push, line_w, lx, ly, lmask, lline_id, lline_w, taus):  # noqa: C901
        blocks = model.transformer.blocks
        L1, (B, T), slot = len(blocks) + 1, x.shape, lx.shape[1]
        C = model.transformer.wte.shape[1]
        if slot > T:
            raise ValueError(f"a slot of {slot} tokens does not fit a window of {T}")
        per_row = T // slot
        push_v = push if push_sel is None else push * jnp.zeros(L1).at[jnp.asarray(push_sel)].set(1.0)
        mask_push = jnp.zeros_like(push_v) if off_mask else push_v
        focus_taus = (taus[1], taus[2]) if spec.scheduled_focus and taus is not None else None

        # The joined batch: the unlabelled rows, then the labelled lines, `per_row` slots to a row. A position
        # attends within its own slot, so each labelled line sees what it saw in a row of its own.
        fuse = lambda a: _fuse_lines(a, per_row, T)  # noqa: E731
        lab_l = fuse(lmask * jnp.take_along_axis(lline_w, lline_id, axis=1))
        idx = jnp.concatenate([x, fuse(lx)])
        targets = jnp.concatenate([y, fuse(ly)])
        labelled = jnp.concatenate([jnp.zeros((B, T), lab_l.dtype), lab_l])
        live = (idx != 0).astype(jnp.float32)
        slot_of = jnp.arange(T) // slot
        in_slot = jnp.arange(T) < per_row * slot
        # Each slot numbers its lines from its own first id, so no two slots of a row share a line.
        lid_l = jnp.where(in_slot, jnp.minimum(slot_of, per_row - 1) * n_lines + fuse(lline_id), 0)
        own_slot = (jnp.arange(B + len(lab_l)) < B)[:, None, None] | (slot_of[:, None] == slot_of[None, :])
        allowed = model.attention_mask(idx) & own_slot

        def masks_of(states_l):
            unlab = routing_masks(jnp.zeros((L1, B, T, C)), jnp.zeros((B, T)), line_id, n_lines, route, mask_push,
                                  unlab_spec)  # fmt: skip
            lab = routing_masks(states_l, lab_l, lid_l, per_row * n_lines, route, mask_push, spec, focus_taus)
            return jnp.concatenate([unlab, lab], axis=1)

        outward = outward_masks(push_v, labelled, C, spec) if spec.push_outward else None
        masks = None
        if spec.tau is None:
            masks = masks_of(jnp.zeros((L1, len(lab_l), T, C)))
        elif weight_masks:
            # The weight masks are read inside the blocks, on the way forward, so their focus reads the states
            # of a pass of its own, over the labelled lines alone.
            states_l = jax.lax.stop_gradient(model.residual_stream(lx))
            masks = masks_of(jax.vmap(fuse)(states_l))
        reader_keep_ = None
        if spec.reader_update:
            cols = jnp.zeros(C).at[jnp.asarray(spec.axes)].set(1.0)
            reader_keep_ = 1.0 - labelled[..., None] * (1.0 - cols)

        params, static = eqx.partition(model, eqx.is_inexact_array)
        enc = model.transformer.rotary_enc
        h, embed_back = jax.vjp(lambda p: eqx.combine(p, static).embed(idx), params)
        states, backs = [h], []
        for i, block in enumerate(blocks):
            where, _, _ = _split_targets(spec, i)
            lab_w = tuple(lin.weight for lin in where(block))
            bp, bs = eqx.partition(block, eqx.is_inexact_array)

            def run(bp, lab_w, h, i=i, bs=bs, where=where):
                b = eqx.combine(bp, bs)
                if lab_w:
                    halves = tuple(
                        _RowSplit(lin, eqx.tree_at(lambda m: m.weight, lin, w), B)
                        for lin, w in zip(where(b), lab_w, strict=True)
                    )
                    b = eqx.tree_at(where, b, halves)
                if weight_masks:
                    assert masks is not None
                    rk = None
                    if spec.reader_update and i in pull_sel:
                        # Weighted: the readers of block i take the pull mask of slice i, the slice they read.
                        rk = 1.0 - spec.reader_scale * (1.0 - masks[i]) if spec.reader_weighted else reader_keep_
                    proj_masked = spec.writer_update and not spec.writer_step
                    b = _weight_masked_block(
                        b,
                        masks[i + 1] if proj_masked else None,
                        outward[i + 1] if proj_masked and outward is not None else None,
                        rk,
                    )
                    if spec.writer_step:
                        ow = jnp.ones(()) if outward is None else outward[i + 1]
                        return _block_written(b, h, enc, allowed, masks[i + 1], ow)
                return b(h, enc, allowed)

            h, back = jax.vjp(jax.checkpoint(run) if checkpoint else run, bp, lab_w, h)
            states.append(h)
            backs.append(back)

        def tail(p, h):
            m = eqx.combine(p, static)
            return cross_entropy((h @ m.transformer.readout.T) * m.s_z(), targets)

        task, tail_back = jax.vjp(tail, params, h)
        stream = jnp.stack(states)
        if masks is None:
            masks = masks_of(jax.lax.stop_gradient(stream[:, B:]))
        # Slices where the mask is 1 everywhere whatever the inputs, so the gradient passes as it is.
        plain = {i for i in range(L1) if off_mask and i not in pull_sel and not (i == 0 and spec.shield_embedding)}

        def routed(ct, i):
            """The gradient at slice *i* after the masks (`route_gradient`, `mute_outward`)."""
            if weight_masks:
                return ct
            if outward is not None:
                ct = jnp.where(ct * states[i] < 0, ct * outward[i], ct)
            return ct if i in plain else ct * masks[i]

        grads, ct = tail_back(jnp.ones(()))
        block_grads = []
        for i in reversed(range(len(blocks))):
            g, g_lab, ct_in = backs[i](routed(ct, i + 1))
            if spec.block_local and not weight_masks:
                # The masks reach this block's parameters alone; its input takes the plain gradient.
                _, _, ct_in = backs[i](ct)
            ct = ct_in
            block_grads.append(_join_rows(g, g_lab, blocks[i], i, spec, push_v))
        (g_embed,) = embed_back(routed(ct, 0))
        grads = jax.tree.map(jnp.add, grads, g_embed)
        grads = eqx.tree_at(lambda m: list(m.transformer.blocks), grads, block_grads[::-1])
        return grads, task, stream, labelled, live, push_v

    return grads_of


def _join_rows(g: PyTree, g_lab: tuple, block: Block, i: int, spec: RouteSpec, push_v: Float[Array, " L1"]) -> PyTree:
    """The gradient of block *i* from its two groups of rows: *g* holds the unlabelled rows' part on the weights
    that were split (`_split_targets`) and the whole gradient elsewhere, *g_lab* the labelled rows' part. Under
    `update_mute` the unlabelled part is muted on the writers; under `reader_mask` the labelled part is kept off
    the readers' other input columns.
    """
    where, writers, readers = _split_targets(spec, i)
    if not g_lab:
        return g
    rows = jnp.asarray(spec.axes)
    parts = [lin.weight for lin in where(g)]
    weights = [lin.weight for lin in where(block)]
    out = []
    for k, (a, b, w) in enumerate(zip(parts, g_lab, weights, strict=True)):
        if writers and k < 2:
            ar, wr = a[rows], w[rows]
            a = a.at[rows].set(jnp.where(ar * wr < 0, ar * (1.0 - push_v[i + 1]), ar))
            out.append(a + b)
        else:
            out.append(a + b * jnp.zeros(w.shape[1]).at[rows].set(1.0))
    return eqx.tree_at(lambda m: [lin.weight for lin in where(m)], g, out)


def _split_step_by_passes(optimizer: optax.GradientTransformation, spec: RouteSpec, n_lines: int):
    """`make_split_routed_step` for a gradient focus (`RouteSpec.focus_gradient`), which reads the gradient inside
    a backward pass through the model and so can't use the block-by-block pass of `_split_grads`: one backward pass
    for each microbatch, the labelled one under the pull mask and the unlabelled one under the push alone.
    """
    from dataclasses import replace

    unlab_spec = replace(
        spec,
        tau=None,
        slice_tau=None,
        scheduled_focus=False,
        focus_selects=False,
        focus_selects_slices=False,
        focus_gradient=False,
        focus_gradient_slices=False,
        focus_gradient_share=False,
        reader_update=False,
        reader_weighted=False,
    )
    lab_grads = _routed_grads(spec, n_lines, None, two_part=False)
    unlab_grads = _routed_grads(unlab_spec, n_lines, None, two_part=False)

    @eqx.filter_jit
    def train_step(model, opt_state, x, y, mask, line_id, route, push, line_w, retain, lx, ly, lmask, lline_id,
                   lline_w, taus=None):  # fmt: skip
        del retain
        if spec.scheduled_focus != (taus is not None):
            raise ValueError("pass taus exactly when the step has a scheduled focus")
        g_u, t_u, st_u, lab_u, live_u, push_v = unlab_grads(
            model, x, y, jnp.zeros_like(mask), line_id, route, push, line_w, None
        )
        g_l, t_l, st_l, lab_l, live_l, _ = lab_grads(model, lx, ly, lmask, lline_id, route, push, lline_w, taus)
        n_u = jnp.sum(y != 0).astype(jnp.float32)
        n_l = jnp.sum(ly != 0).astype(jnp.float32)
        n = jnp.maximum(n_u + n_l, 1.0)
        grads = jax.tree.map(lambda a, b: (n_u * a + n_l * b) / n, g_u, g_l)
        task = (n_u * t_u + n_l * t_l) / n
        model, opt_state = _finish_step(model, opt_state, grads, optimizer, spec, push_v)
        pull_view, anti_l = _views(st_l, lab_l, live_l, spec)
        _, anti_u = _views(st_u, lab_u, live_u, spec)
        anti = (anti_u[0] + anti_l[0], anti_u[1] + anti_l[1], anti_u[2])
        return model, opt_state, task, _mean_of(pull_view), _mean_of(anti)

    return train_step


def make_split_routed_step(
    optimizer: optax.GradientTransformation, spec: RouteSpec, n_lines: int, checkpoint: bool = True
):
    """`make_routed_train_step` on a batch split by label (`split_by_label`): one optimizer update from the
    unlabelled microbatch and the labelled one, each under the masks of its kind.

    The two microbatches run through the model as one batch, in one forward and one backward pass: the labelled
    lines are laid end to end in rows of their own after the unlabelled rows, and attention keeps each to itself.
    The unlabelled rows take the push alone; the labelled rows take the pull mask, whose focus reads the states
    of the same forward pass. Under `update_mute` the gradient of the unlabelled rows is muted on the writers, and
    under `reader_mask` that of the labelled rows is kept off the readers' other input columns: those weights are
    used once for each group of rows, so each group gives a gradient of its own. These match the mixed step when
    labelled lines have a line weight of 1. The loss terms (`anti_term`) are not split: they cost what a plain step
    does on mixed batches.

    The step takes the routed step's inputs (on the batch with the labelled lines blanked), then the labelled
    microbatch's `(x, y, mask, line_id, line_w)` (`pack_lines`), then `taus` under `scheduled_focus`.

    *checkpoint* makes the backward pass recompute each block's activations in place of storing them, as the
    model's own training path does. At the recipe's size on an L40S that is the faster of the two (the step then
    works within the card's cache, `docs/m2/split-speed`).
    """
    if spec.anti_term:
        raise ValueError("the loss terms need no split; train them on mixed batches")
    _check_spec(spec, None)
    if spec.focus_gradient:
        return _split_step_by_passes(optimizer, spec, n_lines)
    grads_of = _split_grads(spec, n_lines, checkpoint)

    @eqx.filter_jit
    def train_step(model, opt_state, x, y, mask, line_id, route, push, line_w, retain, lx, ly, lmask, lline_id,
                   lline_w, taus=None):  # fmt: skip
        del mask, retain  # the labelled lines are out of this batch, so nothing in it is routed
        if spec.scheduled_focus != (taus is not None):
            raise ValueError("pass taus exactly when the step has a scheduled focus")
        grads, task, states, labelled, live, push_v = grads_of(
            model, x, y, line_id, route, push, line_w, lx, ly, lmask, lline_id, lline_w, taus
        )
        model, opt_state = _finish_step(model, opt_state, grads, optimizer, spec, push_v)
        pull_view, anti_view = _views(states, labelled, live, spec)
        return model, opt_state, task, _mean_of(pull_view), _mean_of(anti_view)

    return train_step
