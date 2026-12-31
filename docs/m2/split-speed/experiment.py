"""Split speed: the split step (`sca.routing.make_split_routed_step`) timed before and after it was rebuilt as one
pass over both microbatches, alone and inside the training loop.

The step first ran the two microbatches as two programs: the unlabelled windows forward and backward, then the
labelled lines forward for the focus of the mask, forward again, and backward. At the recipe's width a step's time
goes mostly to launching many small operations (`docs/m2/pack-hlo`), so the labelled microbatch cost about as much
as the unlabelled one with a tenth of its tokens. The rebuilt step lays the labelled lines in rows after the
unlabelled ones and runs one forward and one backward pass over both, written out block by block so the focus can
read the states of that same forward pass.

Two kinds of task, on one L40S each:

- `time_steps` times each step alone on synthetic batches, as the method-cost experiment does: the step as it was
  (`old_split_step`, kept here for the comparison), the new one with and without recomputed activations, the mixed
  step of the same recipe, and the plain step.
- `loop_one` trains the split recipe of the method-cost experiment through the real loop for `STOP` epochs, with the
  old or the new step, and times the steps between trajectory records, the host's batch draw and its split.

No report reads the results and nothing is published under a ref. The run is on the production profile all the
same, since `loop_one` needs the recipe's corpus and the dev store holds only a small one.

    bin/mini run docs/m2/split-speed/experiment.py --app modal --budget 1h
    bin/mini status split-speed
"""

from __future__ import annotations

import importlib.util
import sys
import time
from typing import Any

import numpy as np

from mini import Ctx, Experiment
from mini.orchestration import Pending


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


mc = _load_sibling("method-cost", "split_speed_mc")
ms, fl = mc.ms, mc.fl

ROWS = mc.SPLIT_ROWS
PUSH = 0.005
RECIPES: dict[str, dict[str, Any]] = {
    # The mask-push experiment's flat faint directional mute on the focused backprop mask (the method-cost run).
    "stream": mc._FOCUS | {"push_outward": True, "push_unlabelled": True},
    # The update-mask experiment's block-local form of the same masks.
    "block-local": mc._FOCUS | {"push_outward": True, "push_unlabelled": True, "block_local": True},
    # The masks on the writers' weight gradients alone.
    "writers": mc._FOCUS | {"push_outward": True, "push_unlabelled": True, "writer_update": True},
    # The focused mask with the mute on the writers' update.
    "update-mute": mc._FOCUS | {"update_mute": True},
    # The stream recipe built up a part at a time, to see what each part costs: the focus alone (with a push on
    # every context, as a mask), the focus that selects positions and slices, and the clean embedding table. The
    # stream recipe then swaps the push for the outward mute on unlabelled contexts.
    "part-focus": {"tau": mc.TAU, "slice_tau": mc.TAU, "scheduled_focus": True},
    "part-select": {k: v for k, v in mc._FOCUS.items() if k != "clean_embedding"},
    "part-clean": mc._FOCUS,
}
"""Recipe → the `RouteSpec` options timed."""
MAIN_RECIPES: tuple[str, ...] = ("stream", "block-local", "writers", "update-mute")
BASE_FLAGS = "--xla_cpu_enable_concurrency_optimized_scheduler=false"
"""The project's `XLA_FLAGS` (`[tool.mini] env`)."""
STEP_VARIANTS: dict[str, dict[str, Any]] = {
    "base": dict(recipes=MAIN_RECIPES),
    "parts": dict(recipes=("part-focus", "part-select", "part-clean")),
    # XLA replays runs of kernels as CUDA graphs (command buffers), by default without loops. The loop dispatches
    # 16 steps as one scan, so this lets a graph span the scan. (Unrolling the loop as well,
    # `--xla_gpu_command_buffer_unroll_loops=true`, failed with a CUDA error: child graph nodes not supported.)
    "while": dict(recipes=("stream",), flags="--xla_gpu_enable_command_buffer=+WHILE"),
}
"""One `time_steps` task per entry, each in a container of its own: the recipes it times, and the XLA flags it adds
to the project's."""

STOP = 24
"""Epochs trained by each `loop_one` task, of the unchanged 400-epoch schedule."""
SEED = 900
LOOPS: tuple[str, ...] = ("old", "new", "new-recompute")
"""The steps `loop_one` trains with."""


def old_split_step(optimizer, spec, n_lines: int):
    """The split step as it was before the rebuild: the two microbatches as two programs, their gradients summed
    by share of the scored tokens.
    """
    from dataclasses import replace

    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from sca import routing as r

    unlab_spec = replace(spec, tau=None, slice_tau=None, scheduled_focus=False, focus_selects=False,
                         focus_selects_slices=False, reader_update=False)  # fmt: skip
    lab_grads = r._routed_grads(spec, n_lines, None, two_part=False)
    unlab_grads = r._routed_grads(unlab_spec, n_lines, None, two_part=False)

    @eqx.filter_jit
    def train_step(model, opt_state, x, y, mask, line_id, route, push, line_w, retain, lx, ly, lmask, lline_id,
                   lline_w, taus=None):  # fmt: skip
        del retain
        g_u, t_u, st_u, lab_u, live_u, push_v = unlab_grads(
            model, x, y, jnp.zeros_like(mask), line_id, route, push, line_w, None
        )
        g_l, t_l, st_l, lab_l, live_l, _ = lab_grads(model, lx, ly, lmask, lline_id, route, push, lline_w, taus)
        if spec.update_mute:
            g_u = r.mute_writer_growth(g_u, model, push_v, spec.axes)
        if spec.reader_mask:
            g_l = jax.tree.map(jnp.multiply, g_l, r.reader_keep(model, spec))
        n_u = jnp.sum(y != 0).astype(jnp.float32)
        n_l = jnp.sum(ly != 0).astype(jnp.float32)
        n = jnp.maximum(n_u + n_l, 1.0)
        grads = jax.tree.map(lambda a, b: (n_u * a + n_l * b) / n, g_u, g_l)
        task = (n_u * t_u + n_l * t_l) / n
        model, opt_state = r._finish_step(model, opt_state, grads, optimizer, spec, push_v)
        pull_view, anti_l = r._views(st_l, lab_l, live_l, spec)
        _, anti_u = r._views(st_u, lab_u, live_u, spec)
        anti = (anti_u[0] + anti_l[0], anti_u[1] + anti_l[1], anti_u[2])
        return model, opt_state, task, r._mean_of(pull_view), r._mean_of(anti)

    return train_step


def _split_step(kind: str, optimizer, spec, n_lines: int):
    from sca.routing import make_split_routed_step

    if kind == "old":
        return old_split_step(optimizer, spec, n_lines)
    return make_split_routed_step(optimizer, spec, n_lines, checkpoint=kind == "new-recompute")


def time_steps(card: str, variant: str, recipes: tuple[str, ...] = tuple(RECIPES)) -> dict:  # noqa: C901
    """Steady time per step, in a scan of 16 as the loop dispatches them, of the plain step and of each recipe's
    mixed step and split steps, on synthetic batches of the recipe's shape. Also the size of the difference between
    the old and new split gradients over one batch, and between the old split gradient and the mixed one, which the
    method-cost experiment found equal up to rounding on the CPU: on the card that second difference is the size of
    rounding between two programs.
    """
    del card, variant
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from sca.compute.training import SCAN_STEPS, _scanned
    from sca.config import OptimizerConfig
    from sca.model import build_model
    from sca.routing import RouteSpec, make_routed_train_step, pack_lines, split_by_label
    from sca.training.optimizer import configure_optimizer
    from mini.runs import gpu_name

    model = build_model(mc.model_config(mc.OURS_WIDTH), key=jr.key(0))
    optimizer = configure_optimizer(model, OptimizerConfig(weight_decay=0, learning_rate=1e-3, betas=(0.9, 0.95)),
                                    1e-3)  # fmt: skip
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    rng = np.random.default_rng(0)
    mixed, split = [], []
    for _ in range(SCAN_STEPS):
        b = mc.synthetic_batch(rng, mc.LABEL_SHARE)
        batch = (b["x"], b["y"], b["mask"], b["line_id"], np.ones((mc.BATCH, mc.N_LINES), np.float32), b["retain"])
        rest, lines = split_by_label(batch, mc.CONTEXT_LEN)
        packed, _ = pack_lines(lines, ROWS, mc.N_LINES)
        mixed.append(batch)
        split.append((*rest, *packed))

    def stacked(batches):
        return tuple(np.stack([b[f] for b in batches]) for f in range(len(batches[0])))

    L1 = mc.N_LAYER + 1
    weights = (
        np.ones(SCAN_STEPS, np.float32),
        np.tile(np.asarray([0.0] + [PUSH] * mc.N_LAYER, np.float32), (SCAN_STEPS, 1)),
        np.tile(np.asarray([1.0, mc.TAU, mc.TAU], np.float32), (SCAN_STEPS, 1)),
        np.ones(SCAN_STEPS, bool),
    )
    assert weights[1].shape[1] == L1

    def timed(inner, batches, scheduled: bool = True) -> dict:
        run = _scanned(lambda *a, **kw: (*inner(*a, **kw), 0.0, 0.0, 0.0), SCAN_STEPS, scheduled_tau=scheduled)
        t0 = time.perf_counter()
        m, s = model, opt_state
        for _ in range(mc.WARMUP):
            m, s, outs = run(m, s, batches, *weights)
        jax.block_until_ready(outs)
        first = time.perf_counter() - t0
        times = []
        for _ in range(mc.REPEATS):
            t0 = time.perf_counter()
            m, s, outs = run(m, s, batches, *weights)
            jax.block_until_ready(outs)
            times.append((time.perf_counter() - t0) / SCAN_STEPS * 1e3)
        return {"ms": float(np.median(times)), "ms_min": float(np.min(times)), "warm_s": first,
                "loss": float(np.asarray(outs)[-1, 0])}  # fmt: skip

    def capture():
        import optax

        def update(updates, state, params=None):
            del state, params
            return jax.tree.map(jnp.zeros_like, updates), updates

        return optax.GradientTransformation(lambda params: jax.tree.map(jnp.zeros_like, params), update)

    def grads(kind: str, spec, batch):
        opt = capture()
        step = _split_step(kind, opt, spec, mc.N_LINES)
        args = (*batch[:4], jnp.asarray(1.0), jnp.asarray(weights[1][0]), *batch[4:])
        _, g, *_ = step(
            model, opt.init(eqx.filter(model, eqx.is_inexact_array)), *args, taus=jnp.asarray(weights[2][0])
        )
        return g

    def gap(a, b) -> float:
        la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
        num = sum(float(jnp.sum((p - q) ** 2)) for p, q in zip(la, lb, strict=True))
        return float(np.sqrt(num / sum(float(jnp.sum(q**2)) for q in lb)))

    plain = make_routed_train_step(optimizer, RouteSpec(slices=mc.PULL_SLICES), mc.N_LINES)
    out: dict[str, Any] = {"gpu": gpu_name(), "plain": timed(plain, stacked(mixed), scheduled=False)}
    for name in recipes:
        spec = mc._route_spec(**RECIPES[name])
        row = {"mixed": timed(make_routed_train_step(optimizer, spec, mc.N_LINES), stacked(mixed))}
        for kind in LOOPS:
            row[kind] = timed(_split_step(kind, optimizer, spec, mc.N_LINES), stacked(split))
        old = grads("old", spec, split[0])
        opt = capture()
        b = mixed[0]
        _, whole, *_ = make_routed_train_step(opt, spec, mc.N_LINES)(
            model, opt.init(eqx.filter(model, eqx.is_inexact_array)), *b[:4], jnp.asarray(1.0),
            jnp.asarray(weights[1][0]), *b[4:], taus=jnp.asarray(weights[2][0]),
        )  # fmt: skip
        row["gap_old_mixed"] = gap(old, whole)
        row["gap_new"] = gap(grads("new", spec, split[0]), old)
        row["gap_recompute"] = gap(grads("new-recompute", spec, split[0]), old)
        out[name] = row
    return out


def loop_one(kind: str, config, condition: dict, anchor: dict, anti: dict, corpus, labels, probes, holdout,
             traj_stride: int, label: str, model_seed: int) -> dict:  # fmt: skip
    """Train *condition* for `STOP` epochs with the masking scout's task, with the old or the new split step, and
    time it: the steps between trajectory records, the host's batch draw, and its split. The scout's own work at
    each record (`on_record`) runs under a profiler.
    """
    import jax

    import sca.compute.routing as loop
    from mini.runs import gpu_name

    import cProfile
    import io
    import pstats

    profile = cProfile.Profile()
    spent = {"draw": 0.0, "split": 0.0, "record": 0.0}
    marks: list[tuple[float, int]] = []
    n_batches = [0]

    def clocked(gen, key: str, counts: bool = False):
        while True:
            t0 = time.perf_counter()
            try:
                item = next(gen)
            except StopIteration:
                return
            spent[key] += time.perf_counter() - t0
            n_batches[0] += counts
            yield item

    train = loop.train_routed

    def train_stopped(*a, on_record=None, **kw):
        assert on_record is not None

        def recorded(index, model):
            t0 = time.perf_counter()
            jax.block_until_ready(jax.tree.leaves(model))
            profile.enable()
            on_record(index, model)
            profile.disable()
            marks.append((time.perf_counter(), index))
            spent["record"] += time.perf_counter() - t0

        return train(*a, on_record=recorded, stop_epoch=STOP, **kw)

    originals = {
        k: getattr(loop, k)
        for k in ("make_split_routed_step", "sample_routed_batches", "_split_batches", "train_routed")
    }
    sample, split = originals["sample_routed_batches"], originals["_split_batches"]
    patches = {
        "make_split_routed_step": lambda opt, spec, n_lines: _split_step(kind, opt, spec, n_lines),
        "sample_routed_batches": lambda *a, **kw: clocked(sample(*a, **kw), "draw", counts=True),
        # The split's clock runs while it draws from the sampler, so the draw is taken off below.
        "_split_batches": lambda batches, *a, **kw: clocked(split(batches, *a, **kw), "split"),
        "train_routed": train_stopped,
    }
    for k, v in patches.items():
        setattr(loop, k, v)
    t0 = time.perf_counter()
    try:
        done = ms.train_one(config, condition, anchor, anti, corpus, labels, probes, holdout, traj_stride, label,
                            model_seed)  # fmt: skip
    finally:
        for k, v in originals.items():
            setattr(loop, k, v)
    total = time.perf_counter() - t0
    (t_first, i_first), (t_last, i_last) = marks[1], marks[-2]
    steps = (i_last - i_first) * traj_stride
    traj = done["traj"]
    text = io.StringIO()
    pstats.Stats(profile, stream=text).sort_stats("cumulative").print_stats(30)
    return {
        "record_profile": text.getvalue(),
        "kind": kind,
        "gpu": gpu_name(),
        "total_s": total,
        "ms_per_step": (t_last - t_first) / steps * 1e3,
        "steps_timed": steps,
        "draw_ms": spent["draw"] / n_batches[0] * 1e3,
        "split_ms": (spent["split"] - spent["draw"]) / n_batches[0] * 1e3,
        "record_ms": spent["record"] / len(marks) * 1e3,
        "records": len(marks),
        "val_loss": done["val_loss"],
        "train_loss": done["train_loss"],
        "m_op1": traj["m_op1"],
        "eem_per_op": traj["eem_per_op"],
        "split_lines": traj["split_lines"],
    }


def main(ctx: Ctx) -> dict:
    waiting = []
    steps = {}
    for name, variant in STEP_VARIANTS.items():
        try:
            steps[name] = ctx.run(time_steps, "L40S", name, variant["recipes"], role=f"steps-{name}")
        except Pending as e:
            waiting.append(e)
    loops = {}
    try:
        resolved = ctx.run(fl.ex2222.resolve_reused, [], role="prep")
        (row,) = fl.rows_of(resolved["meta"], [(fl.DEFAULT_RATE, SEED)], None, ms.EPOCHS)
        condition = mc.TRAIN_CONDITIONS["split-faint-flat-r2"]
        draw = ctx.run(fl.draw_labels, resolved["labels"], SEED, ms.RATES[condition["rate"]],
                       "" if condition["rate"] == fl.DEFAULT_RATE else f"-{condition['rate']}",
                       role="prep")  # fmt: skip
        stride = max(1, round(ms.fc.sps.TRAJ_STRIDE_EPOCHS
                              * fl.ex2222.ex2217.epoch_length_of(resolved["meta"].total_tokens, row["config"])))  # fmt: skip
        for kind in LOOPS:
            try:
                loops[kind] = ctx.run(
                    loop_one, kind, row["config"], condition, row["anchor"], row["anti"], resolved["corpus"],
                    draw["labels"], resolved["probes"], resolved["holdout"], stride, f"split-speed-{kind}", SEED,
                    role=f"loop-{kind}",
                )  # fmt: skip
            except Pending as e:
                waiting.append(e)
    except Pending as e:
        waiting.append(e)
    if waiting:
        raise waiting[0]
    return {"steps": steps, "loops": loops}


COMPUTE: dict[str, Any] = (
    {"prep": dict(cpu=2, timeout=1800)}
    | {
        f"steps-{name}": dict(gpu="L40S", timeout=2400)
        | ({"env": {"XLA_FLAGS": f"{BASE_FLAGS} {v['flags']}"}} if "flags" in v else {})
        for name, v in STEP_VARIANTS.items()
    }
    | {f"loop-{k}": dict(gpu="L40S", timeout=1800) for k in LOOPS}
)

experiment = Experiment(name="split-speed", main=main, roles=COMPUTE)
