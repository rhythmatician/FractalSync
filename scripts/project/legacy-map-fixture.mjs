// Explicit historical fixture for compatibility checks. Read the existing v4
// provider/geometry contract rather than reconstructing domain metadata in JS.
import { readFileSync } from 'node:fs';

const reference = JSON.parse(readFileSync(new URL('../../examples/native-map-handles-project.fractalsync', import.meta.url), 'utf8'));

export function legacyMapFixture(project) {
  const fixture = structuredClone(project);
  fixture.version = 4;
  fixture.engine_version = 'fractalsync-project/4';
  // The fixture exercises the historical Shore planner. A new project's
  // sensitivity control belongs to its new geometry and is not part of v4.
  fixture.routing.parameters = fixture.routing.parameters.filter(parameter => parameter.id !== 'map.shore_permeability');
  fixture.routing.routes = fixture.routing.routes.filter(route => route.parameter_id !== 'map.shore_permeability');
  delete fixture.instrument.scale_twist_path;
  fixture.instrument.c_path = structuredClone(reference.instrument.c_path);
  const { id, time, c } = fixture.instrument.c_path.nodes[0];
  fixture.instrument.c_path.nodes = [{ id, time, c }];
  return fixture;
}
