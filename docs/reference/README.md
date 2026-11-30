---
title: Module reference
description: How the generated module reference works, and the one rule for changing it.
tags:
  - reference
  - contributing
---

# Module reference

Every page under `docs/reference/polyx/` describes one module of the package:
its module docstring, then each public class, method, function and constant
with the signature and the docstring the code carries.

## The pages are generated

Each page is rendered from `src/polyx` by `tools/docs/cli.py`. Editing a page by
hand is a change that disappears the next time someone rebuilds the reference,
so do not do it. To change what a page says, change the docstring the page is
showing:

| You want to change | Edit |
|---|---|
| What a module does | the module docstring |
| What a function or method does | its docstring |
| A signature in the reference | the code — the page follows it |
| A name missing from the reference | nothing: private names (`_name`) are left out on purpose |

A symbol without a docstring appears as `No docstring.` and counts against its
module's coverage line. That line is the module's own statement of how much of
it is still undescribed.

## Commands

Rebuild every page and the landing page:

```bash
python tools/docs/cli.py build
```

Rebuild one area, which is what a documentation change touches:

```bash
python tools/docs/cli.py build --only polyx.core.measure
```

List every public symbol that carries no docstring:

```bash
python tools/docs/cli.py gaps
```

Verify that the committed pages match the source. This is what the gate runs:

```bash
python tools/docs/cli.py check
```

`check` exits 1 and names the stale pages when a docstring, signature or module
list changed without a rebuild, and exits 2 on bad usage.

## What the reference is not

The reference answers "what exists here and what does it say". It does not
explain a workflow, argue a decision, or hold a tutorial. Those live in
`docs/adr/` for decisions, `docs/specs/` for contracts, and the how-to pages
beside them. A docstring that needs a page of context belongs in a design note,
with the docstring pointing at it.
