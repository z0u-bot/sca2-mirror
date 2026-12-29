---
status: open
tags: [D2.2, anchoring, optimizer]
opened: 2026-10-24
---
# An anchored arm under Muon

The [optimizer scout](/docs/m2/optimizer-scout/report.py) found that Muon learns the task as well as Adam at three times the rate its finder suggests, with no privileged basis. Two things would come first: a finer rate ladder (say 1.5×, 2× and 5× the finder rate), since the top rung did best at both seeds but the finder rate led for most of training; and term weights of its own, since under Muon a typical direction costs two to three times what a quiet Adam axis costs, so the anchor would have no quiet axis to take.

Questions it would answer: whether the anchor holds and removes as cleanly without a privileged basis, and whether an anchored color such as *red* grades differently (the scout found the color embeddings laid out much as under Adam, E4). Low priority while the project trains with Adam; worth it if later models are trained without Adam.

## Notes

**2026-12-29, update-mask thread**: several open-weight labs now pretrain with Muon (Kimi K2, GLM-4.5 and GLM-5, reportedly DeepSeek V4), which makes this a little more relevant than "low priority" suggested. The routing side of the same question is in [masks and mutes under an optimizer that rescales](masks-and-mutes-under-an-optimizer-that-rescales.md).
