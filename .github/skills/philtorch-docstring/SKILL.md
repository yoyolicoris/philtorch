---
name: philtorch-docstring
description: Workflow for writing, revising or trimming the docstring of a philtorch public function so that a first-time user can follow it. Use for every docstring edit under philtorch/, trims included.
---

# philtorch docstrings

The rules are in `CONTRIBUTING.md`, "Docstrings", with its "Content" and "Notation" subsections.
This skill is the order in which to apply them.

1. **Neighbours.** Read the docstrings of the related functions: those the target calls, shares arguments with, or sits beside on its `docs/api/*.rst` page.
   Match their notation, structure and level of detail, and tell the maintainer about any that break the symbol table.
2. **Reference.** Look filter equations up in Smith's book (https://ccrma.stanford.edu/~jos/filters/).
   For a function that shares its name with a SciPy one, read SciPy's docstring to find the differences worth stating.
   Cite each source as `CONTRIBUTING.md`'s "Citations" says, never as a plain-text reference.
3. **Write**, then check the result against every rule in "Docstrings", "Content" and "Notation".
4. **Render and run.** `pixi run docs` builds with no warnings, and `tests/test_docstrings.py` (`tests/test_docstrings_cuda.py` for Triton code) runs the examples.
5. **Fresh reader.** Give a subagent, or the maintainer if you can't spawn one, only the signature and the rendered docstring, with no code and no history.
   Ask which argument or returned value it can't work out, which sentence is a fragment or refers to something off the page, which symbol is undefined or used for two things, which information the docstring states twice, and which sentence says how the function computes rather than what, where a citation would do.
   Ask also for a verdict on every sentence, equation, Args entry and example comment: keep, shorten or cut, and for a cut, where else the reader gets it.
   A true sentence that nobody would miss is a cut too, unless `CONTRIBUTING.md` requires it.
   Fix what it finds by cutting or rewording before adding anything; a question about the theory behind a term is answered by a citation, not a paragraph.
   Repeat until it finds nothing.
6. **Diff** against `git show <base>:<path>`.
   Every argument is still explained, every citation keeps its target, and nothing that changes the output was cut, nor a definition of what is returned, such as an equation it solves, when only its computation changed.
