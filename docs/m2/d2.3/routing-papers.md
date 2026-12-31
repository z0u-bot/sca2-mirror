# The gradient routing and SGTM papers, checked against our notes

The masking scout and the [GR comparison plan](./gr-comparison.md) made a few claims, from memory, about the tests in the two GR papers: how each test keys its mask, what each paper shows about unlabelled data being drawn into the routed parts, and what a label rate means in each. This note checks those claims against the papers: gradient routing (Cloud et al. 2024) and SGTM (Shilov, Cloud et al. 2025). Section and figure numbers are those of the arXiv versions; values read off a plot say so.

In short, no test in either paper combines a latent concept with partial labels. The MNIST test has a latent concept, the digit class, which the model infers from pixels, but every image is labelled and the mask covers the whole image. The tests with partial labels (ERA, the gridworld and both SGTM tests) route concepts that the input shows: forest words, Spanish or biology vocabulary, or the squares on the grid. Our `difference` op shows in no token of a context: the model infers it from the examples, and we label a small share of contexts.

The unlearning test of gradient routing labels whole stories, but within a labelled story it routes token by token, weighted by how much more often a token appears in forget stories than elsewhere.[^forget] On our task every token of a `difference` context appears under the other ops too, and the operand colors are drawn the same way under every op, so token frequencies should be close to uniform and that rule would route little, and not at the answers in particular. Answer colors may lean one way under `difference`; we have not counted them. The gradient routing paper names this as a limitation itself.

[^forget]: Forget and retain data: the data whose capability the method should remove, and the data whose capability it should keep. The forget loss is the loss on forget data, so higher means more removed.

## Mask keys in each test

| Test | Label | Mask within it | Rates tried |
| --- | --- | --- | --- |
| GR: MNIST (§4.1) | digit class | whole image | all |
| GR: steering (§4.2.1) | `_California` | that token | all |
| GR: ERA (§4.2.2) | story with a forest word | each token, by frequency | 0–100%, steps of 10% |
| GR: virology (§4.2.3) | 20 chosen tokens | those tokens | all |
| GR: gridworld (§4.3) | square reached, if overseen | whole episode | 0.1–100%[^plot] |
| SGTM: Spanish (§4) | Spanish story | whole story | 0–100% unlabelled[^sgtm-rates] |
| SGTM: biology (§5) | classifier says biology | whole article | classifier's own |

/// caption
How each test in the two papers keys its mask. One row per test, with the section of its paper. A label rate is the share of the forget data that has a label.
///

<!-- No figure: the table holds text, not numbers to compare. -->

The steering, ERA and virology tests all mask per token. Steering and virology mask only the chosen tokens; ERA masks every token of a labelled story, weighted by frequency (below). The MNIST test routes a latent class, but with every image labelled and masked whole, the mask never has to find where in the input the class shows. In the steering test the routed concept grew beyond the token: the readout vectors nearest the routed axis were `_Oregon`, `_Sacramento` and other California-related tokens that were never routed.

The ERA mask in the TinyStories test blends, for each token, the full mask (weight −0.75 on the original MLP neurons of blocks 0 to 4) with no mask at all. The blend weight comes from how often the token appears in forget stories relative to retain stories, biased toward retain. In spirit it is like tf-idf, with the forget and retain sets in place of a document and the corpus: a token common in forget stories and rare in retain stories gets the most mask.

So `_tree` gets the full mask, `_bird` less than half of it (mask weight 0.585, where 0 is the full mask and 1 none), and `_mom` and `_the` almost none (Table 3). The label decides which stories are masked; token frequency decides where in a story the mask falls. The forget set is itself defined by keywords, so tokens mark the topic there.

The SGTM paper also compares its method with "Gradient Routing", which it describes as zero masks on activation gradients in a subset of layers (Appendix A). That is close to the ERA form, with zeros in place of the −0.75 weight. It reserves the same parameters as SGTM (one attention head and 64 MLP units for the forget data), so it also masks an attention head, where ERA routed to MLP neurons alone. The paper does not say whether it kept the per-token blend.

In the gridworld test the label covers a whole sequence, and the mask covers every step of it. The routed behaviours are "go to the good square" and "go to the bad square". The policy sees the whole grid, square types included, so the thing each expert keys on is in its input at every step; it never has to infer from context which kind of square is where.

The SGTM tests also mask whole documents. Labels are given per example (§3), each story is one training example (Appendix I), and the Wikipedia labels are per article; a labelled example updates only the set-aside parameters, at every token. The paper does not say how articles longer or shorter than the window are split or packed.

Almost every token marks Spanish: the paper notes that the forget data has many tokens the retain data lacks, and for that reason it lets both kinds of data update the embedding table in this test, against its default. Biology is a topic, presumably marked by vocabulary rather than any one token; the paper does not look at what marks it.

The gradient routing paper names the gap our task falls into (§5, Limitations (b)): "we route gradients on a token-by-token basis, ignoring neighboring tokens. This naive strategy is surprisingly effective. However, it is plausible that contextual information will be critical in some problems, necessitating routing strategies that depend on entire sequences." The SGTM paper routes entire sequences, but does not test a concept that its tokens leave unmarked.

## Absorption of unlabelled data

The gradient routing paper proposes absorption in its Discussion (§5): routing part of the data creates features that the model then uses on related data that was not routed, so those features are not learned elsewhere. It cites the unlearning test (an independent random part of the forget stories labelled) and the steering, virology and gridworld tests (the routed data is a narrow slice of the concept).

It reports that the effect did not hold for DEMix, where the forget expert trains only on labelled data. Its evidence at low label rates:

- TinyStories unlearning (Figure 7): ERA raised the forget loss more than data filtering at every nonzero proportion below 1. From 0.2 to 0.5 the rise is about 0.07 to 0.12, against 0.01 to 0.02 for filtering, with the confidence bands apart. At 0.1 it is small (about 0.02), and at full labels about 0.33 (all read off the plot).
- Gridworld: the routed policy reached nontrivial return at 1% oversight, and at 5% it matched baselines given six times more.

The SGTM paper adds three measurements on bilingual TinyStories:

- Forget loss against the share of forget stories left unlabelled (Figure 3), at 0, 0.2, 0.5, 1, 2, 5, 10, 20, 50 and 100%. SGTM kept a forget loss near that of a perfect filter up to about 20% unlabelled, kept part of it at 50%, and none at 100% (read off the plot). Its gradient routing baseline fell off sooner, and data filtering much sooner. At 50% unlabelled that baseline kept almost nothing: a forget loss of about 1.1, against about 0.9 with no labels at all and 3.4 for SGTM.
- Leakage (Figure 5): how many forget tokens a normally trained model would need to reach the same forget loss, as a share of the unlabelled forget tokens. For the 64M model it stays between 0.005 and 0.02 up to 40% unlabelled and rises to about 0.25 at 80% (read off the plot). Smaller models leak more.
- The sweep over classifier errors (Appendix D, the forget-loss heatmap), which gives the forget loss of SGTM minus that of data filtering given the same labels, with 0, 5, 10, 20, 40, 60 and 80% of the forget stories unlabelled. With no false positives the gap is above 5 nats from 5% to 20% unlabelled, 3.69 at 40%, 0.61 at 60% and 0.15 at 80% (values printed in the figure). So most of the advantage over filtering is gone with 60% unlabelled, and nearly all of it at 80%.

It also shows that in a model trained with SGTM on perfect labels, held-out forget examples run with no mask have larger gradients on the set-aside parameters than held-out retain examples do (Figure 4b), which it takes as the mechanism. Its related work says that gradient routing and Redirection for Erasing Memory (REM), a post-training unlearning method for corrupted data, "demonstrate robustness to discovery rates as low as 50%".

So neither paper shows absorption in a language model at a label rate as low as ours. The gridworld shows it at 1% oversight, but there the label covers a whole episode and the policy sees both the oversight flags and the square types.

In the language tests, the lowest rates with a clear effect are a fifth to a half of the forget stories labelled for ERA, where the effect is small, and about half for SGTM.

Our scout saw SGTM absorb at 1 label in 2, within the range of the paper. It also saw the backprop mask lose removal at 1 in 10 and 1 in 50. The SGTM paper did not try those rates: its lowest label rate short of none is 1 in 5 (80% unlabelled). The gradient routing paper tried 1 in 10 with story labels, but with its mask placed per token.

The backprop mask losing removal at low label rates agrees with the SGTM paper, whose gradient routing baseline had lost nearly all of its removal with half of the forget stories unlabelled.

<!-- REVIEW: the note said SGTM was tested at 50% and 100% unlabelled "and nothing between", and gave the lowest label rate with a clear effect in the language test as 20% to 50%. Appendix D of the SGTM paper sweeps the true positive rate over 0.2, 0.4, 0.6, 0.8, 0.9, 0.95 and 1, so 60% and 80% unlabelled were tried, and the advantage over filtering there is 0.61 and 0.15 nats. Verify: the forget-loss heatmap in Appendix D of the SGTM paper, column FPR = 0. That sweep holds the retain labels at 10% of the English stories, against 25% in Figure 3. -->

## Cost to the capabilities kept

Both papers pay for routing with some loss on the retain data, and both report it.

- SGTM sets aside 1 of 32 attention heads and 64 of 2048 MLP units in each block for the Spanish test (§4.1). Retain-labelled examples never use those parts, forget-labelled examples update only them, and unlabelled examples update everything. On Wikipedia, its loss on general (non-biology) text after removal is a little higher than a model trained on everything, equal to a 5% compute penalty (§5.2): the baseline would reach that loss with 5% less compute. Data filtering shows negative penalties there, since it spends the budget it saves on general text. On Spanish, SGTM had a lower retain loss than the gradient routing baseline at every rate tried (Figure 3a).
- ERA degrades retain loss in proportion to how much data was routed (Figure 7, right), and applies a few steps of fine-tuning on retain data after ablation to correct some of it.

## Label rates in each paper

Our label rate is the share of `difference` contexts that have a label; an unlabelled one gets no mask (the anchor's anti term still acts on it, as on every context). Both papers use the same idea for their forget labels, under other names:

- GR: ERA, "proportion of forget stories labeled". An unlabelled forget story is treated as retain, so it trains with no mask. Our 1 in 2 is 0.5 there, and 1 in 10 is 0.1, the lowest nonzero point.
- GR: gridworld, the oversight level, the chance that each terminal square is under oversight. An episode is labelled when the square it ends on is. Oversight plays the part of our labels; the reward plays the part of our task loss. The policy also sees which squares are under oversight, which has no counterpart on our task. The paper sets it up that way on purpose, to model a learner that can tell when it is watched (§4.3): naive training learned to avoid the bad square under oversight and seek it without, and the routed policy did not.
- SGTM: Spanish and biology, "% undiscovered", the share of forget data left unlabelled, or the false negative rate of a classifier. Our 1 in 2 is 50% undiscovered, 1 in 10 is 90% and 1 in 50 is 98%. The forget-loss sweep (Figure 3) goes from 50% straight to 100%; the leakage measure and the sweep over classifier errors (Appendix D) stop at 80%.

SGTM has a second kind of label, on retain data: 25% of the English stories, and 10% of the non-biology articles. In its sweep over classifier errors (Appendix D), the data is split three ways. The forget set holds a share of the Spanish stories (true positives) plus a share of the English stories (false positives). The retain set is a fixed 10% of the English stories, all of them English. Everything else is unlabelled. So the paper tested wrong forget labels both ways, and the retain labels are never wrong.

## Changes to our documents

- Mask keys: the masking scout said that the unlearning test of gradient routing and both tests of SGTM label whole documents and mask the whole document. That holds for SGTM. ERA labels whole stories but masks per token by frequency, a rule that would route little on our task, and not at the answers in particular.
- Absorption: the scout saw SGTM absorb at 1 in 2, within the range of the paper. Neither paper shows absorption in a language model at a label rate as low as our 1 in 50.
- Label rates: the plan said SGTM was tested with up to 40% of forget data unlabelled, and that 1 in 2 is near the edge of that range. Figure 3 measured 50% and 100% unlabelled, and Appendix D adds 60% and 80%; 1 in 2 is a rate the paper tried, where SGTM kept part of its removal. Our 1 in 10 and 1 in 50 lie past 80%, the last rate it tried short of no labels, where SGTM was barely ahead of filtering. The plan also said the paper sweeps only the forget labels, and that holds.

## References

Cloud et al. 2024
:   [Gradient routing: masking gradients to localize computation in neural networks](https://arxiv.org/abs/2410.04332). arXiv 2410.04332v2.

Shilov, Cloud et al. 2025
:   [Beyond data filtering: knowledge localization for capability removal in LLMs](https://arxiv.org/abs/2512.05648). arXiv 2512.05648v1.

[^plot]: Oversight rates read off the plot.
[^sgtm-rates]: Figure 3 sweeps 0% to 100% of forget stories unlabelled; the sweep over classifier errors in Appendix D goes to 80%. Each story is one training example.
