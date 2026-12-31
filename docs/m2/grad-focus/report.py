# ruff: noqa: B018
# title: A gradient focus for the update mask

# A small curiosity study: two to four runs and a short note, much shorter than the usual exploratory report.
# `experiment.py` beside this script trains and scores the runs; the comparison runs come from the update-mask
# experiment, at the same seeds.

r"""
# A gradient focus for the update mask

/// tip |
<!-- lede -->
We chose where the update mask acts by looking at the task gradient at each state, rather than at how far the state leans along $e_1$. When the focus used the size of the gradient, the mask went to an `=` state, and little of the op went onto $e_1$. When it used the share of the gradient along $e_1$, the mask went mostly to the answers, and the edit removed most of the op (a little less than with the base focus). A flat mask with no focus at all did as well as the best focus in two runs; it started strong and eased to 0.05. Lowering the peak to 0.3 removed the early dip in the flat mask and sped up learning under the share focus. But each left one run of two short on the edit.
///

The best mask so far, from the [update-mask experiment](/docs/m2/update-mask/report.py), picks where to act on a labelled `difference` context by how far each state already lies along $e_1$. The task gradient needs no existing lean to start from, and we hoped it would find the states the answer depends on.

Focus
:   The rule that sets how strongly the mask acts at each state of a labelled context. The state with the highest score, the leader, gets the whole mask, and the others get less, the lower their score.

Size focus
:   A focus that scores each state by the size of the task gradient arriving at it, with the leader taken over every position and slice of the context (E1).

Share focus
:   A focus that scores each state by the size of the task gradient along $e_1$ over the size of the rest, with a leader at each slice (E2).

Flat mask
:   The mask with no focus: full strength at every position of a labelled context, at slices 1 to 3 (E2).

Under the size focus, the mask went to an `=` state at every checkpoint in both runs. That state was mostly at slice 1, and most often in the first example. The edit removed a fifth to a third of `difference`, where the base removes most of it. Spill stayed near zero, and the model learned about as well as with the base focus. With two runs we can't tell whether the position, the slice, or masking only one state per context accounts for the low removal.

Under the share focus, the edit removed 0.69 and 0.81 of `difference`, against 0.82 and 0.88 for its base at the same seeds. One of the two runs spilled past the D2.2 criterion.

We also tried the same mask with no focus, at two fixed strengths: full strength, and 0.3, which is about the mean strength the share focus gives a state. At full strength the model learned slowly, and an edit along any axis removed most of `difference`. At 0.3 it learned as fast as the focused runs. But one run spilled 0.24, and the other kept little removal once we subtracted what edits along other axes also removed. So compared with a flat mask held at one strength, the focus seems to matter most for how selective the edit is.

A flat mask can also change strength over training, though. One that was strong early and eased to 0.05 by epoch 128 removed 0.89 and 0.84 with no spill (E3), about as well as any focus here. So the schedule of mask strength may matter as much as where the mask acts, and in these two runs that schedule needed no focus.

The strong early mask had a cost: the other ops dipped while it was strong. Lowering the peak to 0.3 removed the dip for the flat mask, and sped up learning under the share focus (E4). But each of those conditions had one run that fell short. With the flat mask from 0.3, edits along many other axes removed `difference` about as well as the edit along $e_1$, so net removal was only 0.30. With the share focus at 0.3, one run spilled 0.08.
"""

# %%

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import experiment as ex
from mini.lit import memo, stop
from mini.store import project_store
from mini.vis import figure_html, light_dark, smooth_step, spread, themed

um, ms = ex.um, ex.ms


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
GRAD, SHARE, FLAT, FLAT03 = "grad-mute-r2", "share-each-mute-r2", "flat-mute-r2", "flat-mute-03-r2"
DECAY03, DECAY005 = "flat-decay-03-r2", "flat-decay-005-r2"
LOW005, SHARE03 = "flat-low-005-r2", "share-each-03-r2"
SHOWN = {
    ex.BASE: "focus on |α| (base)",
    GRAD: "focus on the gradient size",
    ex.SHARE_BASE: "focus on |α|, slice by slice (base)",
    SHARE: "focus on the gradient share along e₁",
    FLAT: "no focus (flat mask)",
    FLAT03: "flat mask at 0.3",
    DECAY03: "flat mask, 0.75 easing to 0.3",
    DECAY005: "flat mask, 0.75 easing to 0.05",
    LOW005: "flat mask, 0.3 easing to 0.05",
    SHARE03: "share focus at 0.3",
}

_BASE = {
    lab: r
    for lab, r in (fetch_optional(um.RESULTS_REF) or {"runs": {}})["runs"].items()
    if r["kind"] in (ex.BASE, ex.SHARE_BASE)
}
_OURS = (fetch_optional(ex.RESULTS_REF) or {"runs": {}})["runs"]
RUNS: dict[str, dict] = _BASE | _OURS
SELECTION: dict[str, dict] = (fetch_optional(ex.SELECTION_REF) or {"runs": {}})["runs"]
_WOULD: dict[str, dict] = (fetch_optional(ex.SELECTION_BASE_REF) or {"runs": {}})["runs"]


def would(kind: str) -> dict[str, dict]:
    """The focus of condition *kind* measured on its base runs, by base label."""
    return {k.split(":", 1)[1]: v for k, v in _WOULD.items() if k.split(":", 1)[0] == kind}


WOULD = would(GRAD)


def of_condition(kind: str) -> list[str]:
    return sorted((lab for lab, r in RUNS.items() if r["kind"] == kind), key=lambda lab: RUNS[lab]["model_seed"])


BASE_RUNS, GRAD_RUNS = of_condition(ex.BASE), of_condition(GRAD)
SHARE_BASE_RUNS, SHARE_RUNS, FLAT_RUNS = of_condition(ex.SHARE_BASE), of_condition(SHARE), of_condition(FLAT)
FLAT03_RUNS = of_condition(FLAT03)
DECAY_RUNS = of_condition(DECAY03) + of_condition(DECAY005)
LOW005_RUNS, SHARE03_RUNS = of_condition(LOW005), of_condition(SHARE03)
SEEDS = sorted({RUNS[lab]["model_seed"] for lab in GRAD_RUNS})


def edit_measures(axes: dict) -> dict[str, float]:
    """The D2.2 measurements of the e₁ edit from the axis scoring of one run, as the masking scout takes them."""
    drop, clean, null = np.array(axes["drop"]), np.array(axes["clean"]), np.array(axes["null"])
    net = drop[0] - np.median(drop[1:], axis=0)  # (doses, ops)
    way = clean[D] - null[D]
    return {
        "difference": float(clean[D]),
        "removal": float(net[-1, D] / way),
        "task": float(clean[OTHER].mean()),
        "spill": float(net[:, OTHER].max()),
    }


G = {lab: edit_measures(r["axes"]) for lab, r in RUNS.items() if r.get("axes")}

# The controls of the anneal confirmation (no anchor, no mask, seeds 712 to 719): the edit on plain training.
_AXES = fetch_optional(ms.fc.ac.AXES_REF) or {"runs": []}
CONTROL = [edit_measures(r) for r in _AXES["runs"] if r["kind"] == "control"]

ROLES = ("first operand", "`?`", "second operand", "`=`", "answer", "separator")


def role_share(sel: dict) -> tuple[np.ndarray, np.ndarray]:
    """From one selection measurement: the share of contexts in which the whole mask is at each role (summed over
    slices and the four equations), and at each slice (summed over positions).
    """
    top = np.array(sel["top"])  # (slices, positions)
    return top.reshape(3, 4, 6).sum(axis=(0, 1)), top.sum(axis=1)


def along(sel: dict) -> tuple[list[int], np.ndarray, np.ndarray]:
    """`role_share` at each kept epoch and at the end (epoch 400)."""
    epochs = sorted(int(e) for e in sel.get("along", {}))
    shares = [role_share(sel["along"][str(e)]) for e in epochs] + [role_share(sel)]
    return [*epochs, ex.EPOCHS], np.array([s[0] for s in shares]), np.array([s[1] for s in shares])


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


def end_table(caption: str, pairs: tuple[tuple[str, list[str]], ...]) -> str:
    """One row per condition at the seeds of the gradient runs: median with the range."""
    head = ["focus", "`difference`", "removal ↑", "other ops", "spill ↓"]
    keys = ("difference", "removal", "task", "spill")
    rows = [[f"control, no mask ({len(CONTROL)} runs)", *(spread([c[k] for c in CONTROL]) for k in keys)]]
    for kind, labels in pairs:
        labs = [lab for lab in labels if RUNS[lab]["model_seed"] in SEEDS and lab in G]
        rows.append([
            f"{SHOWN[kind]} ({len(labs)} runs)",
            *(spread([G[lab][k] for lab in labs]) for k in keys),
        ])  # fmt: skip
    return table_html(head, rows, caption)


# %%

if not (GRAD_RUNS and all(lab in G and lab in SELECTION for lab in GRAD_RUNS) and WOULD):
    stop("Results to come.")


def placement_data(kind: str = GRAD) -> dict:
    """The role and slice of the whole mask over training, for the runs of condition *kind* and for its focus
    measured on its base runs.
    """

    def runs_of(sels: dict[str, dict], labels: list[str]) -> list[dict]:
        out = []
        for lab in labels:
            epochs, roles, slices = along(sels[lab])
            out.append({"epochs": epochs, "roles": roles.tolist(), "slices": slices.tolist()})
        return out

    return {
        "columns": [
            {"name": "focus measured on the base runs", "runs": runs_of(would(kind), sorted(would(kind)))},
            {"name": "focus in training", "runs": runs_of(SELECTION, of_condition(kind))},
        ]
    }


def share_placement_data() -> dict:
    """As `placement_data` for the share focus, which has a leader at each slice: the share of (context, slice)
    pairs whose leader is at each role, and at each slice the share of contexts whose leader is at an answer.
    """

    def one(sel: dict) -> tuple[np.ndarray, np.ndarray]:
        top = np.array(sel["top"]).reshape(3, 4, 6)
        return top.sum(axis=(0, 1)) / 3, top[:, :, 4].sum(axis=1)

    def runs_of(sels: dict[str, dict], labels: list[str]) -> list[dict]:
        out = []
        for lab in labels:
            sel = sels[lab]
            epochs = sorted(int(e) for e in sel.get("along", {}))
            parts = [one(sel["along"][str(e)]) for e in epochs] + [one(sel)]
            out.append({
                "epochs": [*epochs, ex.EPOCHS],
                "roles": [p[0].tolist() for p in parts],
                "slices": [p[1].tolist() for p in parts],
            })  # fmt: skip
        return out

    return {
        "columns": [
            {"name": "focus measured on the base runs", "runs": runs_of(would(SHARE), sorted(would(SHARE)))},
            {"name": "focus in training", "runs": runs_of(SELECTION, SHARE_RUNS)},
        ],
        "slice_label": "share at the answers",
    }


def at_seeds(labels: list[str]) -> list[str]:
    return [lab for lab in labels if RUNS[lab]["model_seed"] in SEEDS]


def sites_data(labels: list[str]) -> dict:
    """The size of the alignment with e₁ at every position of a held-out context at the end of training, by slice,
    as in the update-mask report.
    """

    def last(lab: str, series: str) -> dict:
        a = np.abs(np.asarray(RUNS[lab]["traj"][series], float))[-1]  # (slices, positions)
        return {s: a[s].tolist() for s in (1, 2, 3, 4)}

    return {
        "slices": [1, 2, 3, 4],
        "roles": ["x", "?", "y", "=", "ans", "⏎"],
        "runs": [
            {"name": SHOWN[RUNS[lab]["kind"]], "diff": last(lab, "alpha_anchored"), "other": last(lab, "alpha_other")}
            for lab in labels
        ],
    }


@memo
def sites_draw(data: dict, alt_text: str, name: str) -> str:
    """The alignment by position at the end of training: one row per slice, one column per condition."""

    @themed(
        name=f"grad-focus-{name}-sites",
        alt_text=alt_text,
        caption="""
            **Where along a context the states lie along $e_1$, at the end of training.** One column per condition
            and one row per slice, the last slice at the top. Along each panel, the 24 positions of a held-out
            context: four equations of first operand, `?`, second operand, `=`, answer and separator, with the
            answers marked. The height is the size of the alignment with $e_1$, $|\\alpha|$, averaged over held-out
            `difference` contexts (red circles) or over contexts of the six other ops (blue squares): the thick line
            is the median over runs, the hairlines are the runs.
        """,
    )
    def _plot() -> plt.Figure:
        ink_diff, ink_other = light_dark("#b2182b", "#ff8f8f"), light_dark("#2166ac", "#7fb2f0")
        slices = data["slices"][::-1]  # deepest at the top, as in earlier reports
        names = list(dict.fromkeys(r["name"] for r in data["runs"]))
        n_pos = len(data["runs"][0]["diff"][slices[0]])
        x = np.arange(n_pos)
        answers = [k for k in x if data["roles"][k % len(data["roles"])] == "ans"]
        top = 1.05 * max(max(max(r[key][s]) for s in slices) for r in data["runs"] for key in ("diff", "other"))
        fig, axes = plt.subplots(
            len(slices), len(names), figsize=(max(2.6 * len(names), 5.2), 0.85 * len(slices) + 0.6),
            layout="constrained", sharex=True, sharey=True, squeeze=False,
        )  # fmt: skip
        for j, cname in enumerate(names):
            runs = [r for r in data["runs"] if r["name"] == cname]
            for i, s in enumerate(slices):
                ax = axes[i, j]
                for key, ink, mark, z in (("other", ink_other, "s", 2), ("diff", ink_diff, "o", 3)):
                    for run in runs:
                        smooth_step(ax, x, run[key][s], ramp=0.6, color=ink, lw=0.35, alpha=0.6, zorder=z)
                    median = np.median([run[key][s] for run in runs], axis=0)
                    smooth_step(ax, x, median, ramp=0.6, color=ink, lw=1.4, zorder=z + 2)
                    ax.plot(x, median, mark, ms=2.2, color=ink, zorder=z + 2)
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


_CONTROL_TRAJ: dict[str, dict] = {
    lab: r["traj"] for lab, r in (fetch_optional(ms.fc.ac.FINISHED_TRAJ_REF) or {}).items() if lab.startswith("control")
}
SEED_MARKS = {900: "o", 901: "s", 902: "D", 903: "^"}


def curves_data(labels: list[str]) -> dict:
    """Expected match along training on `difference` and on the other ops (mean), as trained and under the e₁ edit,
    one column per condition, with the schedules of the mask strength, the focusing temperature and the mute weights
    underneath, and the range of the controls behind.
    """

    def pair(e) -> dict:
        e = np.asarray(e)
        return {"difference": e[:, D].tolist(), "other": e[:, OTHER].mean(axis=1).tolist()}

    control = [pair(t["eem_per_op"]) for t in _CONTROL_TRAJ.values()]
    out = []
    for kind in dict.fromkeys(RUNS[lab]["kind"] for lab in labels):
        cond = RUNS[next(lab for lab in labels if RUNS[lab]["kind"] == kind)]["condition"]
        runs = []
        for lab in (lab for lab in labels if RUNS[lab]["kind"] == kind):
            t = RUNS[lab]["traj"]
            epoch = np.asarray(t["epoch"], float)
            mute = np.asarray(t["anti_weight"], float)
            sel = SELECTION.get(lab)
            mean_gate = None
            if sel:  # the mean mask strength over states, measured at each kept checkpoint and at the end
                at = sorted(int(e) for e in sel.get("along", {}))
                gates = [float(np.mean(np.array(sel["along"][str(e)]["gate"])[:, :-1])) for e in at]
                gates.append(float(np.mean(np.array(sel["gate"])[:, :-1])))
                at.append(ex.EPOCHS)
                # The recorded weight already has the route scale in it.
                strength = np.interp(at, epoch, np.asarray(t["weight"], float))
                mean_gate = {"epoch": at, "value": (np.array(gates) * strength).tolist()}
            runs.append({
                "seed": RUNS[lab]["model_seed"],
                "epoch": epoch.tolist(),
                "clean": pair(t["eem_per_op"]),
                "edited": pair(t["eem_per_op_edited"]),
                "mask": t["weight"],
                "mean_gate": mean_gate,
                "tau": None if cond["tau"] is None else [ms._focus_taus(cond, e)[0] for e in epoch],
                "mute_first": mute[:, 1].tolist(),
                "mute_last": mute[:, -1].tolist(),
            })  # fmt: skip
        out.append({"name": SHOWN[kind], "runs": runs})
    return {
        "control": {
            "epoch": next(iter(_CONTROL_TRAJ.values()))["epoch"],
            **{
                k: {"lo": np.min([c[k] for c in control], axis=0).tolist(), "hi": np.max([c[k] for c in control], axis=0).tolist()}
                for k in ("difference", "other")
            },
        },
        "conditions": out,
    }  # fmt: skip


@memo
def curves_draw(data: dict, name: str, alt_text: str) -> str:  # noqa: C901
    @themed(
        name=f"grad-focus-{name}-curves",
        alt_text=alt_text,
        caption="""
            **Learning and the edit along training, with the schedules underneath.** One column per condition, its
            runs drawn together, with a mark at the end of each line for the seed: circle 900, square 901. Top row:
            expected match on `difference`, as trained (solid) and with $e_1$ removed at every slice (dashed).
            Second row: the same for the mean over the other six ops. The grey band is the range over eight controls,
            trained with no mask. Third row: the mask strength at its peak state (solid), and where measured, the mean
            strength over all states of a labelled context (dots, at the kept checkpoints). Fourth row: the focusing
            temperature τ, on a log scale. Bottom row: the mute weight on the first and the last block, constant
            through training.
        """,
    )
    def _plot() -> plt.Figure:  # noqa: C901 — five rows of panels in one pass
        conds = data["conditions"]
        fig, axes = plt.subplots(
            5, len(conds), figsize=(max(2.3 * len(conds), 5.2), 6.2), layout="constrained", sharex=True,
            sharey="row", squeeze=False, height_ratios=(3, 3, 1.2, 1.2, 1.0),
        )  # fmt: skip
        c = data["control"]
        ink_diff, ink_other = light_dark("#b2182b", "#ff8f8f"), light_dark("#2166ac", "#7fb2f0")
        neutral, band = light_dark("#555", "#bbb"), light_dark("#ddd", "#444")
        for j, cond in enumerate(conds):
            for i, (key, ink) in enumerate((("difference", ink_diff), ("other", ink_other))):
                ax = axes[i, j]
                ax.fill_between(c["epoch"], c[key]["lo"], c[key]["hi"], color=band, lw=0, zorder=1)
                for run in cond["runs"]:
                    for series, style, label in (("clean", "-", "as trained"), ("edited", "--", "e₁ removed")):
                        y = run[series][key]
                        ax.plot(run["epoch"], y, style, lw=0.9, color=ink, zorder=3, label=label)
                        ax.plot(run["epoch"][-1], y[-1], SEED_MARKS[run["seed"]], ms=3.2, color=ink, zorder=4, clip_on=False)  # fmt: skip
                ax.set_ylim(0, 0.8)
                ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(cond["name"], fontsize=7)
                if j == 0:
                    ax.set_ylabel("difference" if key == "difference" else "other ops, mean", fontsize=7)
            run = cond["runs"][0]
            ax = axes[2, j]
            ax.plot(run["epoch"], run["mask"], "-", lw=1.0, color=neutral, label="mask strength, peak")
            for r in cond["runs"]:
                if r["mean_gate"]:
                    m = r["mean_gate"]
                    ax.plot(m["epoch"], m["value"], SEED_MARKS[r["seed"]], ms=2.6, color=neutral, mfc="none", label="mask strength, mean over states (by seed)")  # fmt: skip
            ax.set_ylim(-0.08, 1.08)
            ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("mask", fontsize=7)
            ax = axes[3, j]
            ax.set_yscale("log")
            ax.set_ylim(0.05, 20)
            if run["tau"]:
                ax.plot(run["epoch"], run["tau"], "-", lw=1.0, color=neutral, label="τ")
            else:
                ax.text(0.5, 0.5, "no focus", transform=ax.transAxes, ha="center", va="center", fontsize=6, color=neutral)  # fmt: skip
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("τ", fontsize=7)
            ax = axes[4, j]
            ax.plot(run["epoch"], run["mute_first"], "--", lw=0.9, color=neutral, label="mute, first block")
            ax.plot(run["epoch"], run["mute_last"], ":", lw=0.9, color=neutral, label="mute, last block")
            ax.set_ylim(0, 0.025)
            ax.set_yticks([0, 0.01, 0.02])
            ax.tick_params(labelsize=6)
            ax.set_xlabel("epoch", fontsize=7)
            if j == 0:
                ax.set_ylabel("mute", fontsize=7)
        seen: dict[str, Any] = {}
        for ax in axes.ravel():
            for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
                seen.setdefault(label, handle)
        fig.legend(list(seen.values()), list(seen), loc="outside upper center", ncols=4, frameon=False, fontsize=7)
        return fig

    return _plot()


ROLE_INKS = ("#8c6d31", "#7b4173", "#bd9e39", "#b2182b", "#2166ac", "#636363")
ROLE_MARKS = ("o", "v", "s", "D", "^", "P")
SLICE_MARKS = ("o", "s", "^")


_PLACEMENT_CAPTION = """
    **Where the size focus puts the whole mask, over training.** Left: the focus measured on the
    checkpoints of the four base runs, which trained with the |α| focus. Right: the runs trained with the size
    focus. Top row: the share of held-out `difference` contexts in which the state with the whole mask is at
    each role (any of the four equations). Bottom row: the same by slice. The thick line is the median over
    runs, the hairlines are the runs.
"""


@memo
def placement_draw(
    data: dict, alt_text: str, caption: str = _PLACEMENT_CAPTION, name: str = "grad-focus-placement"
) -> str:
    @themed(name=name, alt_text=alt_text, caption=caption)
    def _plot() -> plt.Figure:
        cols = data["columns"]
        fig, axes = plt.subplots(2, len(cols), figsize=(6.4, 3.8), layout="constrained", sharex=True, sharey=True)
        slice_inks = (light_dark("#bbb", "#666"), light_dark("#777", "#999"), light_dark("#222", "#eee"))
        for j, col in enumerate(cols):
            for row, key, names, inks, marks in (
                (0, "roles", [r.strip("`") for r in ROLES], [light_dark(c, c) for c in ROLE_INKS], ROLE_MARKS),
                (1, "slices", ["slice 1", "slice 2", "slice 3"], list(slice_inks), SLICE_MARKS),
            ):
                ax = axes[row, j]
                for k, (name, ink, mark) in enumerate(zip(names, inks, marks, strict=True)):
                    ys = np.array([r[key] for r in col["runs"]])[:, :, k]
                    x = col["runs"][0]["epochs"]
                    for y in ys:
                        ax.plot(x, y, "-", lw=0.5, color=ink, alpha=0.6)
                    ax.plot(x, np.median(ys, axis=0), "-", marker=mark, ms=3.5, lw=1.4, color=ink, label=name)
                ax.set_xscale("log", base=2)
                ax.set_xticks([4, 16, 64, 256], ["4", "16", "64", "256"])
                ax.xaxis.set_minor_locator(plt.NullLocator())
                ax.set_ylim(-0.02, 1.02)
                ax.tick_params(labelsize=6)
                if row == 0:
                    ax.set_title(col["name"], fontsize=7)
                if row == 1:
                    ax.set_xlabel("epoch", fontsize=7)
                if j == len(cols) - 1:
                    ax.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
            axes[0, 0].set_ylabel("share at role", fontsize=7)
            axes[1, 0].set_ylabel(data.get("slice_label", "share at slice"), fontsize=7)
        return fig

    return _plot()


_table_caption = """
    **End-of-training measurements.** Median over the runs, with the smallest and largest beneath. The masked runs share seeds 900 and 901; the controls are eight runs of plain training (seeds 712 to 719).
    `difference` and other ops: expected match as trained. Removal: the share of `difference` the $e_1$ edit takes
    away, net of the same edit along other axes. Spill: the largest net drop on another op; the D2.2 criterion is 0.02.
"""

_size_sites_alt = (
    "Line charts by position, one row per slice (4 at the top) and two columns: the |α| focus and the size focus."
    " With the |α| focus, difference peaks at every answer, highest at slice 2 (about 0.2) and lowest at slice 1"
    " (about 0.05), near zero between them; the other ops stay low. With the size focus every line stays below"
    " about 0.05 at every slice."
)
_size_curves_alt = (
    "A grid of line charts over 400 epochs, two columns: the |α| focus and the size focus. In both, difference"
    " is learned about as fast as the controls, reaching about 0.7, and the other ops reach about 0.55. With the"
    " |α| focus the edited difference curve stays near zero from epoch 20; with the size focus it is at about"
    " 0.3 to 0.45, below the trained curve. The mean mask strength over states under the size focus is about"
    " 0.1 at epoch 32 and 0.03 after. Underneath, identical schedules in both: mask strength ramping from 0 to 1 by"
    " epoch 40,"
    " τ easing from 1 to 0.1 by epoch 100, and constant mute weights of 0.02 on the first block and 0.005 on the last."
)

_placement_alt = (
    "Two columns of line charts over epochs 4 to 400 on a log axis. Top row, share of contexts with the whole mask"
    " at each role: in both columns the `=` line is at 1 throughout and every other role near 0. Bottom row, share"
    " by slice: measured on the base runs, the leader moves from slice 1 early to slices 2 and 3 by epoch 128; in the"
    " size-focus runs it stays mostly at slice 1 (two-thirds or more), with slice 2 taking up to a third at some epochs."
)

f"""
## The size of the gradient (E1)

{end_table(_table_caption, ((ex.BASE, BASE_RUNS), (GRAD, GRAD_RUNS)))}

<!-- No figure beside the table: three conditions and four measurements, with the removal column the only one that differs much. -->

In the table, the model learned every op about as well as with the base focus, and the edit took nothing from the other ops. From `difference` it took a fifth to a third net of the edit along other axes (under half before that): more than on plain training, far less than with the base focus.

At the end of training, the `difference` states lie less than a tenth of the way along $e_1$ at every slice, against about a quarter at slice 2 in the base runs. Two seeds are few, but both runs fall far from the base and agree, so we did not run the other two. In the figure, the `difference` peaks at the answers stay low at every slice under the size focus.

{sites_draw(sites_data(at_seeds(BASE_RUNS) + GRAD_RUNS), _size_sites_alt, "size")}

The next figure follows the same runs through training, with the schedules underneath. Both conditions share every schedule. Under the size focus the edit took a third to a half of `difference` from about epoch 20 on, and no more by the end. The dots show how little mask the focus gave. Averaged over the states of a labelled context, it was about 0.1 at epoch 32 and about 0.03 from epoch 64. One state of the 69 leads, and the others get little.

{curves_draw(curves_data(at_seeds(BASE_RUNS) + GRAD_RUNS), "size", _size_curves_alt)}

The next figure shows where the focus put the whole mask: by role in the top row, where the `=` line is at the top, and by slice in the bottom row, where the two columns part.

{placement_draw(placement_data(), _placement_alt)}

From epoch 4 on, the largest gradient in nearly every context is at an `=` state, both in training and when the same focus is measured on the base checkpoints. The state at `=` predicts the answer, presumably the most uncertain prediction in the context.

The gradient at `=` falls from the first example to the query. The `=` of the first example, where the op is hardest to infer, leads in over two in five contexts.

Over slices the two columns differ: on the base checkpoints the leader moves from slice 1 to slices 2 and 3 as training goes on, while under the size focus it stays mostly at slice 1. Under the update mask, a mask at slice 1 holds back only the first block, so the later blocks were free to write the op off the axis. That fits the low removal, though these runs do not test it.

In the [masking scout](/docs/m2/masking-scout/report.py), a mask placed by an oracle at every `=` state removed about two-thirds of `difference`, so `=` alone does not explain how little was removed here.

That oracle differed in other ways, though. It masked every `=` state at slices 1 to 3 at full strength, where the size focus at its sharpest masks one state per context. It also acted on the backprop, with no mute and no clean embedding table.

In this task, the size of the plain task gradient seems to follow how hard each prediction is. It was a poor guide to where the mask should act.
"""

_share_sites_alt = (
    "Line charts by position, one row per slice (4 at the top) and four columns: the slice-by-slice |α| focus, the"
    " share focus, and the flat mask at full strength and at 0.3. In the two focused columns, difference peaks at every answer at about 0.12 to 0.26 and is near zero between them;"
    " the other ops sit lower, at about 0.03 to 0.11 at the answers. Under the share focus the difference peaks are"
    " a little higher at slices 3 and 4, and at slice 1 the other ops peak as high as difference, about 0.11. With no"
    " focus, difference peaks higher (up to about 0.5 at the query answer at slice 2) and also rises between the"
    " answers, up to about 0.25; at slice 2 the other ops peak at about 0.25 at the answers. The flat mask at 0.3 is"
    " similar, with difference peaks of 0.2 to 0.55 at slices 2 to 4, a shoulder before each answer at slices 2 and 3,"
    " and the other ops up to about 0.2 at slice 2."
)

_share_curves_alt = (
    "A grid of line charts over 400 epochs, four columns: the slice-by-slice |α| focus, the share focus, the flat"
    " mask at full strength and the flat mask at 0.3. Difference is learned about as fast as the controls in all but"
    " the full-strength flat mask, which ends near 0.6; under the edit it falls to near zero in every column. The"
    " other ops reach about 0.53 except under the full-strength flat mask (0.41 to 0.47); under the edit they stay"
    " close to the trained curve with the two focuses, and drop away after epoch 200 with both flat masks, to about"
    " 0.3 in one run of each. Underneath: the peak mask strength ramps to 1 by epoch 40 (to 0.3 for the weaker flat"
    " mask); under the share focus the mean strength over states peaks near 0.75 at epoch 32 and settles at about"
    " 0.3. τ eases from 1 to 0.1 for the |α| focus and from 10 to 1 for the share focus; the flat masks have no τ."
    " The mute weights are constant, 0.02 on the first block and 0.005 on the last, in every column."
)

_share_alt = (
    "Two columns of line charts over epochs 4 to 400 on a log axis, for the share focus. Top row, share of (context,"
    " slice) pairs whose leader is at each role: at epoch 4 the leaders are spread over `=`, the operands and the"
    " separator. On the base checkpoints the answer line rises to about 0.9 by epoch 256; in training it peaks near"
    " 0.8 at epoch 64 and falls back to about 0.6, with the operands and `=` taking the rest. Bottom row, the share of"
    " contexts whose leader is at an answer, by slice: on the base checkpoints slices 1 and 2 reach nearly all by epoch"
    " 64 and slice 3 follows later; in training all three peak near 0.75 to 0.85 at epoch 64, and slice 3 falls to"
    " about 0.45 by the end."
)

_share_caption = """
    **Where the share focus puts the whole mask, over training.** Left: the focus measured on the checkpoints of the
    four base runs (seeds 900 to 903), which trained with the slice-by-slice |α| focus. Right: the runs trained with the share focus.
    This focus has a leader at each slice. Top row: the share of (context, slice) pairs whose leader is at each role.
    Bottom row: at each slice, the share of contexts whose leader is at an answer. The thick line is the median over
    runs, the hairlines are the runs.
"""

f"""
## The share along $e_1$ (E2)

This focus scores a state by the direction of its gradient: the size of the component along $e_1$, divided by the size of the rest. A state scores high where the task would push it along $e_1$ more than off it, however hard it is to predict.

It runs in the cheap form, which picks a leader (the state that gets the whole mask) at each slice, inside the one backward pass the update mask already makes. Its base is the update-mask condition with the same slice-by-slice focus on $|\\alpha|$. The runs trained on batches split by label.

{end_table(_table_caption, ((ex.SHARE_BASE, SHARE_BASE_RUNS), (SHARE, SHARE_RUNS), (FLAT, FLAT_RUNS), (FLAT03, FLAT03_RUNS)))}

The edit removed most of `difference`, a little less than with the base focus at the same seeds. In the run with seed 900 it also took 0.03 from another op, past the criterion; the other run took nothing. Both runs learned `difference` and the other ops about as well as the base.

To see how much the focus does, we also trained the base with no focus at all. The mask acted at full strength on every position of a labelled context, at slices 1 to 3. The update mask, mute, clean table and split batches stayed the same. By the end of training the share focus gives each state about 0.3 of the mask on average, so the flat mask acts about three times as strongly in total. We therefore also ran the flat mask at 0.3 of full strength. It matches the share focus in total but spreads the mask evenly.

Both unfocused runs learned every op more slowly and ended lower: `difference` near 0.6, where the focused runs reach about 0.7. The $e_1$ edit took nearly all of `difference`. But an edit along any other axis took two-thirds or more of it too, along with much of the other ops. So once the edits along other axes are netted out, little removal is left (third row of the table). The spill came out negative, which means the $e_1$ edit cost the other ops less than a typical axis did. The masking scout found the same fragility with its fixed masks over whole contexts (E2 of the masking scout). So at full strength the flat mask costs learning and leaves the model fragile.

At 0.3, both flat runs learned every op as fast as the controls, and the $e_1$ edit took all of `difference`. But the edit along other axes took a third of it in one run and over two-thirds in the other, so net removal was 0.68 and 0.29. The run with seed 900 spilled 0.24. In the next figure, the edited curve for the other ops parts from the trained one after epoch 200 in both runs, and falls furthest at seed 900. With the share focus, the edited curve stays close to the trained one throughout. So with the amount of mask matched and held, the focus still seems to make the edit more selective, though two runs per condition are few. E3 matches the schedule as well.

{curves_draw(curves_data(at_seeds(SHARE_BASE_RUNS) + SHARE_RUNS + FLAT_RUNS + FLAT03_RUNS), "share", _share_curves_alt)}

The next figure shows the states by position; its two right columns have no focus. The two focuses leave the states in much the same shape: `difference` lies along $e_1$ at the answers and hardly anywhere else. Without a focus, at either strength, `difference` also lies along $e_1$ at other positions, up to about 0.2 at slices 2 and 3. And at slice 2 the other ops lie along $e_1$ at the answers too: under the full-strength mask about as far as `difference` does with a focus, and at 0.3 a little less.

The share focus differs from the base focus in two smaller ways. The answers lie a little further along $e_1$ at slices 3 and 4. And at slice 1 the other ops lie as far along $e_1$ as `difference` does, at about a tenth; with the base focus they lie about half as far.

{sites_draw(sites_data(at_seeds(SHARE_BASE_RUNS) + SHARE_RUNS + FLAT_RUNS + FLAT03_RUNS), _share_sites_alt, "share")}

The next figure shows which role the leader is at, over training. Early on, the leaders are spread over every role. From epoch 16 or 32 they gather at the answers, both in training and when the focus is measured on the base checkpoints. On the base checkpoints they stay there (slice 3 arrives last); in training they drift partly off the answers after epoch 64, toward the operands and `=`, most at slice 3.

{placement_draw(share_placement_data(), _share_alt, _share_caption, "grad-focus-share-placement")}

So by direction, the gradient points to roughly the states the $|\\alpha|$ focus picks, without first needing a lean along $e_1$. But by epoch 32 the base runs already had a lean, so the measurement on their checkpoints may partly follow it. Two runs are few, and the difference in removal is small beside the spread between seeds.
"""

# %%

_LOW = of_condition(DECAY005) + LOW005_RUNS + SHARE_RUNS + SHARE03_RUNS
_low_curves_alt = (
    "A grid of line charts over 400 epochs, four columns: the flat masks easing to 0.05 from a peak of 0.75 and of 0.3,"
    " the share focus, and the share focus held at 0.3. Difference is learned about as fast as the controls in every"
    " column except the share focus at full strength, which is slower; under the edit it falls to near zero, with a"
    " brief rise to about 0.2 near epoch 130 in one run of the flat mask from 0.3. The other ops dip under the edit"
    " between epochs 40 and 90 only with the 0.75 peak. Under the share focus at 0.3, one run learns the other ops"
    " slowly between epochs 50 and 150 and, under the edit, ends at about 0.49 against 0.54. Underneath, the mask"
    " strength: easing curves peaking at 0.75 and 0.3 and falling to 0.05 by epoch 128; the share focus peaks at 1"
    " and at 0.3, with mean over states near 0.3 and near 0.1 late. τ falls from 10 to 1 by epoch 100 for the share"
    " focus; the mute weights are constant."
)
_low_sites_alt = (
    "Line charts by position, one row per slice (4 at the top), four columns: the flat masks easing to 0.05 from"
    " 0.75 and from 0.3, the share focus, and the share focus at 0.3. In every column difference peaks at the answers."
    " At slice 2 it reaches about 0.3 (0.42 at the query) from 0.75 and about 0.33 (0.5 at the query) from 0.3; under"
    " the share focus about 0.2, and at 0.3 about 0.35 (0.5 at the query). The other ops stay near zero under both flat"
    " masks; under the share focus at 0.3 they reach about 0.15 at the answers at slices 1 to 3."
)

_decay_curves_alt = (
    "A grid of line charts over 400 epochs, four columns: the share focus, the flat mask at 0.3, and the flat masks"
    " easing from 0.75 to 0.3 and to 0.05. Difference is learned about as fast as the controls in every column and"
    " falls to near zero under the edit. The other ops reach about 0.53 everywhere. Under the edit they drop away after"
    " epoch 200 with the flat mask at 0.3, to about 0.3 in one run; they end 0.05 to 0.1 below the trained curve when"
    " easing to 0.3; and when easing to 0.05 they follow the trained curve from epoch 100 to the end, after a dip"
    " between epochs 40 and 90 that both easing masks share. Underneath, the mask strength: the share focus ramps to 1"
    " with its mean over states near 0.75 at epoch 32 and 0.3 later; the flat mask at 0.3 is constant after its ramp;"
    " the easing masks rise to 0.75 by epoch 40 and fall to 0.3 or 0.05 by epoch 128. Only the share focus has a τ."
    " The mute weights are constant in every column."
)
_decay_sites_alt = (
    "Line charts by position, one row per slice (4 at the top), four columns: the share focus, the flat mask at 0.3,"
    " and the flat masks easing to 0.3 and to 0.05. With the mask easing to 0.05, difference peaks only at the answers,"
    " at about 0.3 (0.42 at the query) at slice 2 and about 0.15 to 0.2 at slice 3, with little at slices 1 and 4,"
    " and the other ops stay near zero at every position. With the mask easing to 0.3, both difference and the other"
    " ops also peak at the second operand of each equation, at about 0.2 at slices 2 to 4; the flat mask at 0.3 has a"
    " smaller shoulder of the same kind."
)

f"""
## A flat mask that eases off (E3)

Under the share focus, the mean mask strength over the states of a labelled context rises to about 0.75 by epoch 32, while the focus is still broad. It then falls to about 0.3 as the focus narrows (the dots in the E2 figure of training). So we gave the flat mask that curve: it ramps to 0.75 by epoch 40 and eases to 0.3 by epoch 128. A second condition eases further, to 0.05. Everything else is as in the flat masks of E2.

{end_table(_table_caption, ((SHARE, SHARE_RUNS), (FLAT03, FLAT03_RUNS), (DECAY03, of_condition(DECAY03)), (DECAY005, of_condition(DECAY005))))}

Easing to 0.05 gave the best result of the report. Both runs learned every op as the controls do, the edit removed 0.89 and 0.84 of `difference`, and spill was below zero in both. That is about what the $|\\alpha|$ focus gives at these seeds, with no focus at all. Easing only to 0.3 removed 0.74 and 0.85, but both runs spilled past the criterion (0.05 and 0.08).

The figure of training shows the difference late in the run. With the mask easing to 0.05, the edited curve for the other ops follows the trained one from about epoch 100 to the end. With 0.3 held, it falls away, most of all when the mask never rose above 0.3. Both easing masks cost the other ops a little under the edit between epochs 40 and 90, while the mask was strong, and the low one recovered from it.

{curves_draw(curves_data(SHARE_RUNS + FLAT03_RUNS + DECAY_RUNS), "decay", _decay_curves_alt)}

By position, the low ending leaves the cleanest shape in the report: `difference` along $e_1$ at the answers at slices 2 and 3 and nowhere else, and the other ops near zero. Ending at 0.3, the second operand of each equation also lies along $e_1$, about 0.2 for `difference` and the other ops alike.

{sites_draw(sites_data(SHARE_RUNS + FLAT03_RUNS + DECAY_RUNS), _decay_sites_alt, "decay")}

So in these runs, a strong mask early and a very weak one late did as well as the focus. That fits the idea that the early mask places the op, while a strong mask later mostly draws other things onto $e_1$. Two runs per condition can't settle it, and we have not tried an ending below 0.05 or a different timing.
"""

# %%

f"""
## A lower peak (E4)

A strong mask seemed to slow learning while it was strong. In E3 the other ops dipped between epochs 40 and 90, and under the share focus and the flat mask at full strength, learning was slower. So we tried two masks that never go above 0.3:

1. The flat mask of E3 with a lower peak. It rises to 0.3 by epoch 40, then eases to 0.05 by epoch 128.
2. The share focus with its peak held at 0.3 for the whole run, in place of 1. The focus gives most states less than the peak, so its mean over states is lower still: about 0.1 late in training.

{end_table(_table_caption, ((DECAY005, of_condition(DECAY005)), (LOW005, LOW005_RUNS), (SHARE, SHARE_RUNS), (SHARE03, SHARE03_RUNS)))}

The lower peaks learned faster, but each had one run that did worse on the edit. The flat mask from 0.3 learned every op like the controls, with no dip. One run removed 0.88 of `difference` with no spill. In the other, the edit along $e_1$ still took nearly all of `difference` (0.95), but so did edits along many other axes. Half of them took more than 0.6, so the net removal was only 0.30. The flat mask at full strength in E2 had the same weakness; here it showed in one run of two. The same run is the one in the figure below whose edit lets some of `difference` back, up to 0.19, between epochs 100 and 180, while the mask falls below 0.1 to its floor.

The share focus at 0.3 learned `difference` as fast as the controls, faster than the share focus at full strength. Both runs removed 0.88. One run kept spill below zero. In the other, the edited model got worse at the other ops after about epoch 300, and spill reached 0.08. In that run the other ops also learned slowly between epochs 50 and 150, with or without the edit.

{curves_draw(curves_data(_LOW), "low", _low_curves_alt)}

By position, both lower peaks put more of `difference` onto $e_1$ than their stronger counterparts, about 0.3 to 0.5 at the answers at slice 2. Under the share focus at 0.3, the other ops also lean along $e_1$ at the answers, about 0.15 at slices 1 to 3; the flat mask from 0.3 keeps them near zero.

{sites_draw(sites_data(_LOW), _low_sites_alt, "low")}

So a lower peak removed the dip for the flat mask and sped up learning under the share focus, but in these four runs the edit was less reliable: each condition had one run that fell short, in different ways. The flat mask from 0.75 to 0.05 remains the only condition here with both runs within criterion and above 0.8 removal. A flat mask may work with careful tuning of its schedule, but it seems less forgiving than the share focus: three of its five schedules left a run whose edit many other axes could match, and no share-focus run did. With two runs each, the difference between these conditions may be chance.
"""

# %%

r"""
## Method

The base is the `upd-mute-r2` condition. Half of the `difference` contexts have a label. On those, the mask covers slices 1 to 3 and acts on the update of the block that writes each slice. Unlabelled contexts get a faint directional mute, and the embedding table is held off $e_1$.

Within a context, the base focus gives the whole mask to the state that leans most along $\pm e_1$ (over all positions and slices), and a share of it to the others. Here the focus instead scores each state by the size $s$ of the task-loss gradient arriving at it, every component counted, including the one along $e_1$.

Each step first runs a plain backward pass to get these gradients. It then gives each state the mask strength $(s / s_{\mathrm{lead}})^{1/\tau}$, where $s_{\mathrm{lead}}$ is the largest size over the positions and slices of its context. A lower temperature $\tau$ concentrates the mask on the leader. As in the base, $\tau$ eases from 1 to 0.1 by epoch 100.

Only the gradient off $e_1$ is masked, and no gradient is scaled up. The extra pass costs about 40% more per step. A cheaper form normalizes each slice on its own, which fits inside the one backward pass the update mask already makes; the share focus below uses it.

The share focus scores each state by $|g_1| / \lVert g_{\perp} \rVert$, the size of the gradient along $e_1$ over the size of the rest, in the cheaper form. The log of this score spreads about ten times wider than that of $|\alpha|$, so $\tau$ eases from 10 to 1 by epoch 100. On the base checkpoints, $\tau = 1$ gives each slice about the share of mask that the $|\alpha|$ focus gives at 0.1. The mask and mute weights are those of the base, `upd-each-mute-r2`.

We also measured a focus on $|g_1|$ alone on the base checkpoints. Like the size, it led at the `=` states, so we did not train it.

The weights are the same in every condition unless stated. The mask strength at the leading state ramps from near zero to 1 over the first 40 epochs, then stays at 1 to the end. The focus gives the other states less. The weaker flat mask ramps to 0.3 instead. The easing flat masks of E3 ramp to 0.75 by epoch 40, then ease to 0.3 or 0.05 by epoch 128 and hold there. In E4 one flat mask ramps to 0.3 and eases to 0.05 on the same timing, and the share focus has its peak held at 0.3 in place of 1. The mute weights hold for the whole run: 0.02, 0.015, 0.01 and 0.005 on blocks 1 to 4. The figures of training show these schedules under the curves.

Everything else, seeds included, is the base condition of each focus. The base runs kept checkpoints along training, so each gradient focus could also be measured on the base runs without training.

## References

[update-mask](/docs/m2/update-mask/report.py)
:   The focused mask on each block's own update, with a directional mute matched to the flat faint mute on the backprop, kept spill within the D2.2 criterion in four runs of four, with removal about as on the backprop.

[masking-scout](/docs/m2/masking-scout/report.py)
:   Among other forms, a backprop mask given by an oracle at every `=` state removed about two-thirds of `difference` and slowed its learning, where a mask at the answers removed nearly all of it.
"""
