---
status: open
tags: [D2.3, anchoring, intervention]
opened: 2026-12-04
---
# An entanglement trap to resist relearning after an edit

Robust unlearning, where an edited model can't relearn the removed concept from a little fine-tuning, may be close to impossible in general. It asks a generalist to be bad at learning one subfield, and the SGTM and gradient routing papers both show relearning that is slowed rather than prevented. One way around that would be to design the model so that relearning is expensive: an engineered circuit that "traps" a fine-tune. For example, the concept could be entangled after the edit with something the model needs, so that bringing the concept back would mean rearranging latent space rather than refilling one direction.

A related picture comes from the geometry. With SCA, removing a concept leaves a hole in latent space: a reserved direction with nothing on it. That may make the edit conspicuous, since someone inspecting the model with interpretability tools could notice an empty direction. Relearning wouldn't necessarily use the same direction, though: the hole that a fine-tune fills is in what the model can do, not a particular place in the stream. The empty direction and the weights that used to write to it are spare capacity, so a fine-tune might still reuse them. Distillation (Lee et al., 2025, "Distillation robustifies unlearning") may close the geometric hole, since the student never learns to use the direction. So the questions are: how visible is the empty direction, does relearning reuse it or put the concept somewhere new, and can a trap be designed that makes either route costly?

This bears on D2.3 because the asymmetrical edit also designs circuits around the anchored concept. A relearning test for an edit to the states (as opposed to deleted weights) is still open in the GR comparison plan, and would be needed here too.
