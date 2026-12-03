# Generated Lean documentation

This separate Lake workspace uses doc-gen4 to build a searchable reference for
the checked `FractalSync` library. It does not generate pages for imported
libraries or change the proof package's dependency manifest. A generated page describes a
Lean declaration; it does not by itself establish a runtime correspondence or
an originality claim. The formal package's axiom audit remains separate.

From `formal/`, ensure the pinned Mathlib artifacts are available, then build
and audit the proof package. Reuse an existing compatible cache when possible;
an unqualified `lake exe cache get` can retrieve much more than this project
uses. Mathlib's cache command also accepts a list of specific module names.

```sh
lake build --wfail
lake env lean Audit.lean
```

Generate the [Lean declaration catalog](../tools/CATALOG.md) first. On Windows,
from `formal/docbuild/`, generate the project-only reference with PowerShell:

```powershell
./build-windows.ps1
```

The helper checks that the proof package is already up to date; it never starts
a Mathlib build. The pinned `UnicodeBasic` dependency needs a Windows compiler
workaround, so the helper temporarily adjusts that dependency and restores its
configuration afterward. It requires committed Lean source changes so source
links point to the revision actually documented. `./build-windows.ps1 -Probe`
still generates only the `ScaleMetric` page and a small test index.

Each build prints a fresh output directory under `.lake/project-docs-*/doc/`.
From the repository root, serve it with the project virtual environment. On
Windows, substitute the printed directory into:

```powershell
.venv/Scripts/python.exe -m http.server --bind 127.0.0.1 --directory "<printed-doc-directory>"
```

Open `index.html` through the server. Direct file opening can break search and
navigation because of browser same-origin restrictions. Links to known imported libraries
go to the public Mathlib documentation; that site can use a newer version than
our Lean 4.24.0 pin. Other imported-library links may not resolve. Automatic
definition-equation expansion is disabled to reduce build cost; declaration
statements and docstrings remain available.

On Linux or macOS, after the proof package and catalog are ready and Lean source
changes are committed, use the following from `formal/docbuild/`. This path has
not yet been verified in this environment.

```sh
lake --no-build build FractalSync
lake build project-docs
DISABLE_EQUATIONS=1 lake env ../../.venv/bin/python project_docs.py \
  --catalog ../.lake/fractalsync-catalog.json \
  --generator .lake/build/bin/project-docs \
  --revision "$(git rev-parse HEAD)"
```

The standard `lake build FractalSync:docs` command is different: doc-gen4 follows
imports and generates the dependency documentation too.

The workspace pins doc-gen4 to the Lean 4.24.0 release and commits its Lake
manifest. When changing the parent Lean or Mathlib pin, update this workspace
and its manifest as well. From `formal/docbuild/`, follow doc-gen4's guidance:

```sh
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update doc-gen4
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update fractalsync_formal
```

Set `MATHLIB_NO_CACHE_ON_UPDATE` using the shell's environment-variable syntax
on Windows. Rebuild and audit the parent package and rebuild the documentation
after updating. See the upstream [doc-gen4 documentation](https://github.com/leanprover/doc-gen4/tree/v4.24.0)
for source-link configuration and publishing considerations.
