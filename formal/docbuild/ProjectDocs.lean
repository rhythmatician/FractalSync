import DocGen4

/-
Portions copyright © 2021 Henrik Böving.
Released under the Apache 2.0 license:
https://github.com/leanprover/doc-gen4/blob/v4.24.0/LICENSE
Source: https://github.com/leanprover/doc-gen4/blob/v4.24.0/DocGen4/Output.lean
-/

/-!
Render only modules below a project prefix, using one elaborated environment.
The output loop follows doc-gen4's `htmlOutputResults` (Apache-2.0); unlike its
core-library command, this supplies a distinct source URL for each module.
-/

open Lean IO System DocGen4 DocGen4.Output DocGen4.Process

def projectSource (revision : String) (module : Name) : String :=
  let path := "/".intercalate (module.components.map (Name.toString (escape := false)))
  s!"https://github.com/rhythmatician/FractalSync/blob/{revision}/formal/{path}.lean"

def main (args : List String) : IO UInt32 := do
  let [modulePrefix, build, revision] := args
    | throw <| IO.userError "usage: ProjectDocs <module-prefix> <build-directory> <git-revision>"
  let buildDir : FilePath := build
  let (result, hierarchy) ← DocGen4.load (.analyzePrefixModules modulePrefix.toName)
  let baseConfig ← getSimpleBaseContext buildDir hierarchy
  let config : SiteContext := {
    result := result
    sourceLinker := fun module => SourceLinker.sourceLinker (some (projectSource revision module)) module
    refsMap := .ofList (baseConfig.refs.map fun x => (x.citekey, x)).toList
  }
  FS.createDirAll (basePath buildDir)
  FS.createDirAll (declarationsBasePath buildDir)
  discard <| htmlOutputDeclarationDatas buildDir result |>.run {} config baseConfig
  for (modName, module) in result.moduleInfo.toArray do
    let filePath := buildDir / basePathComponent / moduleNameToFile modName
    let moduleConfig := { baseConfig with
      depthToRoot := modName.components.dropLast.length
      currentName := some modName }
    let (moduleHtml, state) := moduleToHtml module |>.run {} config moduleConfig
    unless state.errors.isEmpty do
      throw <| IO.userError s!"Errors generating '{filePath}': {state.errors}"
    if let some parent := filePath.parent then
      FS.createDirAll parent
    FS.writeFile filePath moduleHtml.toString
    FS.writeFile (declarationsBasePath buildDir / s!"backrefs-{module.name}.json")
      (toString (toJson state.backrefs))
  let generatedHierarchy ← Hierarchy.fromDirectory (basePath buildDir)
  let indexConfig ← getSimpleBaseContext buildDir generatedHierarchy
  htmlOutputIndex indexConfig
  IO.println s!"Generated {result.moduleInfo.size} project module pages"
  return 0
