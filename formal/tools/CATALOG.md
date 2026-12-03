# Lean declaration catalog

Build the pinned formal package first. From `formal/`, export its elaborated
environment and derive a catalog with the project virtual environment:

```sh
lake env lean ExtractCatalog.lean
../.venv/Scripts/python.exe tools/catalog.py .lake/fractalsync-declarations.json .lake/fractalsync-catalog.json --inventory .lake/fractalsync-inventory.md
```

On non-Windows systems use `../.venv/bin/python`. The intermediate JSON
contains declarations in a `FractalSync` namespace or originating in a
`FractalSync` module. The latter rule includes project-provided declarations in
upstream namespaces. All declaration kinds, including generated details, are
included. `is_internal_detail` is Lean's name classification, not a complete
originality or generated-code assessment. A null module, line, or docstring
means Lean did not provide that information.

Direct references come from constants in a declaration's type and value; Lean's
constant traversal also accounts for its representation of inductive
declarations. Self references are omitted. These edges are syntactic kernel
references, not evidence of a conceptual or runtime dependency. Reverse links
cover only declarations included in this project catalog; references to upstream
constants remain in the direct list. The exporter records the checked kernel
edges used by Lean's `collectAxioms` traversal; the post-processor propagates
axioms through their reverse graph, including cycles. It checks selected
declarations and the full union against Lean's own collector. The existing
`Audit.lean` remains the independent allowlist enforcement gate.

The catalog also groups direct references by their declarations' project
modules, with reverse links. These module edges are derived from declaration
references; they are not a complete Lean import graph.

The JSON catalog and Markdown inventory contain deterministic name-sorted
declarations and counts by Lean declaration kind, including helpers and
backports. These counts are not a count
of independent discoveries. Extraction and graph processing can take time on a
large library. The Lean proof workflow regenerates both views and publishes them
as the `lean-declaration-catalog` CI artifact for formal-package changes. The
inventory's relative source links resolve from its generated location; put a
downloaded inventory back in `formal/.lake/` to use those links in a checkout.

Search names, rendered statements, and docstrings by case-insensitive substring,
or inspect one declaration's direct and reverse references:

```sh
../.venv/Scripts/python.exe tools/catalog_query.py .lake/fractalsync-catalog.json search ScaleMetric
../.venv/Scripts/python.exe tools/catalog_query.py .lake/fractalsync-catalog.json neighbors FractalSync.ScaleMetric.metric_self_pos
../.venv/Scripts/python.exe tools/catalog_query.py .lake/fractalsync-catalog.json module FractalSync.ScaleMetric
```

The query output is JSON. This search is textual; it does not perform Loogle's
expression-pattern or conclusion matching.

## Loogle evaluation

[Loogle's local setup](https://github.com/nomeata/loogle#running-locally) can
search a target Lake project's imported module without adding Loogle as a
dependency. Its instructions require building Loogle with the target project's
toolchain. Its toolchain history moves from
[4.23.0-rc2](https://github.com/nomeata/loogle/blob/cd77c33f7398cfe868e7eef5750c8a5396cce470/lean-toolchain)
to [4.25.0-rc1](https://github.com/nomeata/loogle/blob/ad0d2bbd507ac28ef353c4421533192eda3c5555/lean-toolchain);
this does not establish a tested 4.24.0-compatible revision. A local build and
expression-search integration remain to be evaluated. The substring command
above is available independently and does not substitute for that evaluation.

Run the catalog post-processor checks from the repository root with:

```sh
.venv/Scripts/python.exe -m unittest discover -s formal/tools -p test_catalog.py
```
