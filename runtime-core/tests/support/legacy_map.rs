use runtime_core::project::Project;
use runtime_core::project_map_path::MapPath;

/// Explicit historical c-coordinate fixture. These tests exercise the retained
/// Map/Scale-Turn contract, independently of the current New-project defaults.
pub fn legacy_map_project(
    id: impl Into<String>,
    title: impl Into<String>,
    duration_seconds: f64,
) -> Result<Project, String> {
    let mut project = Project::new(id, title, duration_seconds)?;
    project.routing.parameters.retain(|parameter|
        parameter.id != runtime_core::project_registry::SHORE_PERMEABILITY);
    project.instrument.scale_twist_path = None;
    project.instrument.c_path = Some(MapPath::constant_bezier([-0.745, 0.186]));
    project.validate()?;
    Ok(project)
}
