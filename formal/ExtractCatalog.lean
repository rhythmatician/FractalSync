import FractalSync
import Lean.Util.CollectAxioms

/-!
Export facts from the elaborated environment. The Python catalog command adds
reverse references and counts; it does not infer mathematical relationships.
Type and value references both contribute to the direct dependency set.
Generated declarations and project declarations in upstream namespaces are
retained when Lean records their project module of origin.
-/

open Lean Elab Command

private def declarationKind : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "definition"
  | .thmInfo _ => "theorem"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quotient"
  | .inductInfo _ => "inductive"
  | .ctorInfo _ => "constructor"
  | .recInfo _ => "recursor"

/-- The same kernel edges used by `Lean.CollectAxioms.collect`. -/
private def axiomDependencies : ConstantInfo → Array Name
  | .axiomInfo v => v.type.getUsedConstants
  | .defnInfo v => v.type.getUsedConstants ++ v.value.getUsedConstants
  | .thmInfo v => v.type.getUsedConstants ++ v.value.getUsedConstants
  | .opaqueInfo v => v.type.getUsedConstants ++ v.value.getUsedConstants
  | .quotInfo _ => #[]
  | .ctorInfo v => v.type.getUsedConstants
  | .recInfo v => v.type.getUsedConstants
  | .inductInfo v => v.type.getUsedConstants ++ v.ctors.toArray

set_option maxHeartbeats 0 in
run_cmd do
  let env ← getEnv
  let mut entries : Array Json := #[]
  let mut roots : Array Name := #[]
  for (name, info) in env.constants.toList do
    let moduleName := (env.getModuleIdxFor? name).map (fun idx => env.header.moduleNames[idx]!)
    let fromProject := moduleName.any (fun n => (`FractalSync).isPrefixOf n)
    if (`FractalSync).isPrefixOf name || fromProject then
      let statement ← liftTermElabM do return (← Meta.ppExpr info.type).pretty
      let doc ← findDocString? env name
      let ranges ← findDeclarationRanges? name
      let line := ranges.map (fun r => r.range.pos.line)
      let dependencies := (info.getUsedConstantsAsSet.toList.filter (· != name)).map Name.toString
      roots := roots.push name
      entries := entries.push <| Json.mkObj [
        ("name", toJson name.toString),
        ("module", toJson (moduleName.map Name.toString)),
        ("source", toJson (moduleName.map (fun n => n.toString.replace "." "/" ++ ".lean"))),
        ("line", toJson line),
        ("kind", toJson (declarationKind info)),
        ("is_internal_detail", toJson name.isInternalDetail),
        ("statement", toJson statement),
        ("docstring", toJson doc),
        ("dependencies", toJson dependencies)]
      if entries.size % 100 == 0 then
        liftIO <| IO.eprintln s!"Cataloged {entries.size} declarations"
  if entries.isEmpty then
    throwError "Catalog contains no project declarations"
  let mut seen : NameHashSet := {}
  let mut pending : Array Name := #[]
  for root in roots do
    unless seen.contains root do
      seen := seen.insert root
      pending := pending.push root
  let mut graph : Array Json := #[]
  while !pending.isEmpty do
    let name := pending.back!
    pending := pending.pop
    let some info := env.checked.get.find? name | continue
    let deps := axiomDependencies info
    for dep in deps do
      unless seen.contains dep do
        seen := seen.insert dep
        pending := pending.push dep
    let isAxiom := match info with
      | .axiomInfo _ => true
      | _ => false
    graph := graph.push <| Json.mkObj [
      ("name", toJson name.toString),
      ("dependencies", toJson (deps.map Name.toString)),
      ("axiom", toJson isAxiom)]
    if graph.size % 10000 == 0 then
      liftIO <| IO.eprintln s!"Cataloged {graph.size} kernel dependencies"
  let mut checks : Array Json := #[]
  for name in #[`FractalSync.ScaleMetric.metric_self_pos,
      `FractalSync.JuliaBranchMonodromy.no_continuous_global_fixedPoint] do
    let axioms ← Lean.collectAxioms name
    checks := checks.push <| Json.mkObj [
      ("name", toJson name.toString), ("axioms", toJson (axioms.map Name.toString))]
  let (_, audit) := ((roots.forM Lean.CollectAxioms.collect).run env).run {}
  let output := Json.mkObj [
    ("declarations", toJson entries), ("axiom_graph", toJson graph), ("axiom_checks", toJson checks),
    ("axiom_union", toJson (audit.axioms.map Name.toString))]
  liftIO <| IO.FS.writeFile ".lake/fractalsync-declarations.json" output.compress
  logInfo m!"Exported {entries.size} project declarations"
