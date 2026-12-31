---
status: open
tags: [reports, D2.3]
opened: 2026-12-30
---
# Make the method names agree across the D2.3 reports, and refresh the index and plan

The D2.3 reports grew their names one experiment at a time: the block-local mask of the update-mask experiment was first called an update mask, and is now a backprop mask (it acts on the gradient at the block outputs), with "update mask" kept for masks on weight gradients (SGTM, the reader mask, the writer mask, the update mute). The method-cost and update-mask reports use the newer names; others may not.

Read the D2.3 reports (masking-scout, mask-push, update-mask, grad-focus, method-cost, the writer-mask report, and any newer ones) for the names of the methods and their parts: stream-wide and block-local backprop masks, update masks, focus, directional mute, update mute, split batches and microbatches. Make each report use one name for each thing, with glossary entries that agree. Then bring the D2.3 entries of `docs/index.md` and the GR comparison plan (`docs/m2/d2.3/gr-comparison.md`) up to date with what the reports found.
