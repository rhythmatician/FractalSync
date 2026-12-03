// SPDX-License-Identifier: GPL-3.0-only
uniform float Scale, MinRad2;
uniform int Iterations;
// Mandelbox DE from Buddhi / Rrrola (Jan Kadlec), as published in
// Syntopia/Fragmentarium Historical 3D Fractals/Mandelbox.frag.
// Fragmentarium project license: GPL-3.0. See source provenance notes.
// Does not claim an exact signed distance or certified clearance.
// rotation acts before the box fold. Identity for the supplied source presets.
float mandelboxDE(vec3 position, float scale, float minRadiusSquared,
                  int iterations, mat3 rotation, out vec4 trap) {
    vec3 z = position;
    float derivative = 1.0;
    trap = vec4(1e20);
    for (int i = 0; i < 96; ++i) {
        if (i >= iterations) break;
        z = rotation * z;
        z = 2.0 * clamp(z, vec3(-1.0), vec3(1.0)) - z;
        float r2 = dot(z,z);
        if (i < 4) trap = min(trap, vec4(abs(z),r2));
        float multiplier = scale / clamp(r2, minRadiusSquared, 1.0);
        z = z * multiplier + position;
        derivative = derivative * abs(multiplier) + 1.0;
        if (r2 > 1000.0) break;
    }
    return (length(z) - abs(scale - 1.0)) / derivative
           - pow(abs(scale), float(1-iterations));
}

float DE(vec3 p){return mandelboxDE(p,Scale,MinRad2,Iterations,mat3(1.),orbitTrap);}
