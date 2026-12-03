# Generated Lean documentation

This separate Lake workspace uses doc-gen4 to build a searchable reference for
the checked `FractalSync` library and its imported dependencies. It does not
change the proof package's dependency manifest. A generated page describes a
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

Then, from `formal/docbuild/`, generate the reference:

```sh
lake build FractalSync:docs
```

On Windows, the pinned `UnicodeBasic` dependency invokes `cc` and its generated
module DLL fails to link with the bundled Lean compiler. The
`build-windows.ps1` helper supplies the compiler and temporarily disables that
dependency's module precompilation, restoring its configuration afterward. This
workaround has generated a single project page and search index; a complete
site build has not yet been verified. A Linux build has not yet completed
verification in this environment either. Neither limitation affects the Lean
proof build or axiom audit. From `formal/docbuild/`, invoke the helper with
`./build-windows.ps1` in PowerShell. Use `./build-windows.ps1 -Probe` to build
only the `ScaleMetric` page and a small search index under `.lake/probe/doc/`;
the probe does not generate the linked dependency pages. Build the formal
package first, because the probe reads its compiled modules.

Serve `formal/docbuild/.lake/build/doc/` over HTTP, for example with
`python -m http.server` run in that directory, and open `index.html`. Opening
the file directly can break search and navigation because of browser same-origin
restrictions. The generated site contains imported Lean and Mathlib material as
well as project declarations; it is not a project-only theorem count.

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
