---
status: done
tags: [print, glossary]
opened: 2026-12-04
closed: 2026-12-08
---
# Print a page without the shared glossary

`./go render` applies the shared glossary (`docs/glossary.md`, through `mini.lit.notes`) to every page it weaves, including a Markdown page from outside `docs/`. That suits our own drafts, but a third-party paper printed this way picks up our definitions: in the print of the gradient routing paper, the paper's own use of "alignment" got our margin note "How far a state points along e₁…", and the SGTM print had the same note. A reader could take it for the authors' text.

A page could opt out, either with a front-matter key (`glossary: off`) or with a `./go render` flag, so that a paper converted from arXiv (`tools/arxiv-print/` in the project's shared folder) prints with its local terms only. Pages outside `docs/` could also default to no shared glossary, since they are not ours to annotate; that may be the simpler rule, as long as our own drafts in the shared folder can still turn it on.

Related: [break-long-sections-at-subsections](./break-long-sections-at-subsections.md), the other change that the paper prints asked for.

## Notes

**2026-12-08, tech debt** — Done as a front-matter key. A Markdown page may now open with a `---` block of `key: value` lines, which `mini.lit` takes as its metadata and leaves out of the prose, and `glossary: off` there drops the shared glossary (`Document.shared_glossary`). The page keeps the definitions it gives itself. A literate script opts out the same way, with a `# glossary: off` header. The key sits in the page rather than on the command line, so the review print, its `--since` baseline, the site build and `./go serve` all agree. Pages outside `docs/` still get the shared glossary by default, since our own drafts in the shared folder want it. `tools/arxiv-print/tex2md.py` in the shared folder doesn't write the key yet; adding `---\nglossary: off\n---\n` to the head it writes would cover the paper prints.

**2026-12-09, review** — The key is now `shared-glossary: on|off`, `./go render` and `./go serve` take `--[no-]shared-glossary` to override the page (the `--since` baseline gets the same setting), and the default follows the location: on under `docs/`, off elsewhere, so a converted paper needs no key. A report script's PDF takes no switch, since its baseline is exported by the older commit's code.
