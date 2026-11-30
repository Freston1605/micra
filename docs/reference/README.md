---
title: Module reference
description: How the generated module reference works, and the one rule for changing it.
tags:
  - reference
  - contributing
---

# Module reference

Every page under `docs/reference/` describes one module of the package — the
package root is `docs/reference/polyx.md`, a subpackage is
`docs/reference/polyx/core.md`, and a module is `docs/reference/polyx/core/labels.md`:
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

Rebuild one area, which is what a documentation change touches. `--only` takes a
module name and covers that module and its submodules, but not a sibling whose
name merely starts the same way:

```bash
python tools/docs/cli.py build --only polyx.core.measure
```

List every public symbol that carries no docstring:

```bash
python tools/docs/cli.py gaps
```

Verify that the committed pages match the source:

```bash
python tools/docs/cli.py check
```

`check` names what is wrong and exits 1 when a page is missing, a page no longer
matches its source, a page exists for a module that was renamed or deleted, or
the landing page `docs/reference/index.md` is out of date; it exits 2 on bad
usage. The gate runs it once every area has its pages — until then the same
command reports the areas that have not landed yet.

## What the reference is not

The reference answers "what exists here and what does it say". It does not
explain a workflow, argue a decision, or hold a tutorial. Those live in
`docs/adr/` for decisions, `docs/specs/` for contracts, and the how-to pages
beside them. A docstring that needs a page of context belongs in a design note,
with the docstring pointing at it.
