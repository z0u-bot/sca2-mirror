---
status: open
tags: [D2.3, routing, optimizer]
opened: 2026-12-29
---
# Masks and mutes under an optimizer that rescales

Every routing run so far trains with AdamW, which divides each weight's update by a running estimate of the size of its own gradient. A mask or mute that scales the gradient of a weight by the same factor on every step mostly cancels there: what is left is how much one context counts against another within the same weight. So the faint directional mute of the [mask-push experiment](/docs/m2/mask-push/report.py) may work by reweighting the unlabelled contexts against the labelled ones for the weights that write $e_1$, and the size of its weight may not mean what it would under plain SGD. The [update-mask experiment](/docs/m2/update-mask/report.py) lists this under what was left out.

Plain SGD keeps a mask as it is, but no lab would adopt it for a large model. Open-weight labs mostly pretrain with AdamW, and several have moved to Muon (Moonshot for Kimi K2, as MuonClip; Zhipu for GLM-4.5 and GLM-5, and reportedly DeepSeek for V4, from secondary sources checked 2026-12-29). Muon orthogonalizes the update of each weight matrix as a whole, so a mask that scales some rows of the gradient does not come through as the same scaling of those rows of the update, and may keep less of it than Adam does.

A form that any of these optimizers would keep is to mask the update after the optimizer step, in place of (or beside) the gradient going in. Questions: does the update mask of the update-mask experiment, with its focus and mute, do the same when applied to the optimizer output under Adam; does the mute weight then behave more like its face value; and does either form survive Muon. A small first step would be the best update-mask condition with the mask moved after the optimizer, at four seeds, beside the stored runs. Related: [an anchored arm under Muon](anchored-arm-under-muon.md).
