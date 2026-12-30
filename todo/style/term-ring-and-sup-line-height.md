---
status: open
tags: [reports, print]
opened: 2026-12-30
---
# Draw the glossary ring as a text glyph, and keep raised marks from widening lines

In our `lit` reports in Chrome on desktop, the ring beside a glossary term is sometimes not round. It is a bordered box sized with `round(0.16em, 1px)` (`docs/report.css`, `.term-ring`), but the rounding doesn't seem to work as intended. Change it so it's always round, e.g. by using a text glyph instead, so the shape comes from the font and stays round at any size.

Also, footnote markers (`<sup>`) push their line further from the one above, so a line with a footnote stands apart in the paragraph. A raised mark should leave the line height as it is.

Check both on screen and in a print with `./go render ... -o x.pdf`.
