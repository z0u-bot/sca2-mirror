---
status: finding
tags: [routing, D2.3, writing]
opened: 2026-12-18
---
# Check the gradient routing and SGTM papers against what the scout says of them

The Discussion of the masking scout, and the notes for the D2.3 write-up in `docs/m2/d2.3/gr-comparison.md`, say three things about the two papers from memory. Each needs checking against the paper before a post or a comparison cites it.

- How the mask is keyed in each test (a class, a set of tokens, a label on a document, an episode type), and whether any test has a concept that no token or position marks. A document label is closer to our latent op than a token set; say how the papers place the mask within such a document (the whole of it, or per token by frequency).
- What each paper claims about unlabelled data being drawn into the routed parts (absorption), and at which label rates it was shown. The scout saw it for SGTM at 1 label in 2, and saw the stream mask lose removal at 1 in 10 and 1 in 50.
- What "label rate" means in each paper, and whether it matches our 1 in N of the concept contexts. SGTM also reports on wrong labels.

Papers: Cloud et al. 2024 (arXiv 2410.04332) and Shilov, Cloud et al. 2025 (arXiv 2512.05648).

## Finding

Checked against the papers on 2026-12-30; the details, with section and figure numbers, are in [routing-papers](/docs/m2/d2.3/routing-papers.md).

- Keys. No test in either paper combines a latent concept with partial labels. The MNIST test routes a latent digit class, but labels every image and masks it whole; the tests with partial labels route concepts that their inputs show. Gradient routing keys its mask to a digit class, a chosen token, or the terminal square of an episode. Its unlearning test (ERA) labels whole stories, but within a labelled story it masks each token by how much more often it appears in forget stories, so on our task, where every token also appears under the other ops, it would mask little, and not at the answers in particular. SGTM labels whole documents and masks the whole of each. The gradient routing paper names routing by context as an open problem.
- Absorption. Gradient routing proposes it and shows it at 20% to 50% of forget stories labelled (small; smaller still at 10%) and at 1% oversight in a gridworld, where the policy sees the oversight flags. SGTM shows it on bilingual TinyStories, with removal near a perfect filter up to about 20% unlabelled, partial at 50%, and none at 100%; in its sweep over classifier errors it was a little ahead of filtering at 60% unlabelled and hardly at all at 80%. So neither paper shows it in a language model at a rate as low as ours. SGTM was not tried past 80% unlabelled short of no labels, and gradient routing tried 1 in 10 with story labels but a per-token mask.
- Label rates. Both use the share of forget data labelled, as we do; SGTM writes it as "% undiscovered" (our 1 in 2 is 50%). SGTM also uses retain labels (25% and 10%), and its error sweep varies only the forget labels.

The masking scout (E1 and the Discussion) and the GR comparison plan were corrected to match. The plan had said SGTM was tested with up to 40% of forget data unlabelled; it was tested up to 100%.
