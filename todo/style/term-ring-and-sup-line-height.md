---
status: open
tags: [reports, print]
opened: 2026-12-30
---
# Draw the glossary ring as a text glyph, and keep raised marks from widening lines

In our `lit` reports in Chrome on desktop, the margin note ring beside a glossary term is sometimes not round. It is a bordered box sized with `round(0.16em, 1px)` (`docs/report.css`, `.term-ring`), but the rounding doesn't seem to work as intended. Change it so it's always round, e.g. by using a text glyph instead, so the shape comes from the font and stays round at any size. I don't think we have a filled circle currently, but it would be good to have the option for that in future. Perhaps that means a degree symbol should not be used, but a circle (and bullet) could be.

Also, in print links usually have a faint underline. But when a link also has a margin note, the underline disappears. Surely it's possible to have both?

Also also, footnote markers (`<sup>`) push their line further from the one above, so a line with a footnote stands apart in the paragraph. A raised mark should leave the line height as it is.

Check both on screen and in a print with `./go render ... -o x.pdf`.
