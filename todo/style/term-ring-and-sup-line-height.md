---
status: open
tags: [reports, print]
opened: 2026-12-30
---
# Draw the glossary ring as a text glyph, and keep raised marks from widening lines

On the print of the method-cost report, the ring beside a glossary term was sometimes not round: it is a bordered box sized with `round(0.16em, 1px)` (`docs/report.css`, `.term-ring`), and at print scale the box and its border can round to uneven pixels. The review asked to use a text glyph instead (a small ring character in the body font), so the shape comes from the font and stays round at any size.

The same review saw footnote markers (`<sup>`) push their line further from the one above, so a line with a footnote stands apart in the paragraph. A raised mark should leave the line height as it is, for example with `line-height: 0` on `sup` in report text, or `vertical-align` with a fixed `position: relative` offset in place of `<sup>` raising the line box. Check both on screen and in a print with `./go render ... -o x.pdf`.
