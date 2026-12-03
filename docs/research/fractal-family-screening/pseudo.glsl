// SPDX-License-Identifier: GPL-3.0-only
// Adapted from knighty's PseudoKleinianMenger.frag in Syntopia/Fragmentarium.
// Theli-at's scale-1 JuliaBox + Menger construction.
// See SOURCE.md and upstream LICENSE.GPL3 supplied alongside this file.
// This is a heuristic distance estimator, not an exact signed distance field.

uniform int PK_MI;
uniform float PK_Size;
uniform vec3 PK_CSize;
uniform vec3 PK_C;
uniform float PK_DEoffset;
uniform vec3 PK_Offset;
uniform int PK_MnIterations;
uniform int PK_ColorIterations;
uniform float PK_MnScale;
uniform vec3 PK_MnOffset;

vec4 pkOrbitTrap;

vec3 pkSortAbs(vec3 z) {
    z = abs(z);
    if (z.x < z.y) z.xy = z.yx;
    if (z.x < z.z) z.xz = z.zx;
    if (z.y < z.z) z.yz = z.zy;
    return z;
}

float pkMenger(vec3 z) {
    z = pkSortAbs(z);
    if (z.z < 1.0 / 3.0) z.z = 2.0 / 3.0 - z.z;
    int n = 0;
    for (int i = 0; i < 32; ++i) {
        if (n >= PK_MnIterations || dot(z,z) >= 100.0) break;
        z = PK_MnScale * (z - PK_MnOffset) + PK_MnOffset;
        z = pkSortAbs(z);
        if (z.z < PK_MnOffset.z / 3.0) z.z = 2.0 * PK_MnOffset.z / 3.0 - z.z;
        ++n;
    }
    // Upstream's float(z.x - MnOffset) takes the first vector component.
    return (z.x - PK_MnOffset.x) * pow(PK_MnScale, -float(n));
}

float pseudoKleinianDE(vec3 p) {
    float derivative = 1.0;
    vec3 a = abs(p);
    float radius = max(a.x, max(a.y, a.z));
    pkOrbitTrap = vec4(1e20);
    for (int i = 0; i < 32; ++i) {
        if (i >= PK_MI || radius >= 60.0) break;
        p = 2.0 * clamp(p, -PK_CSize, PK_CSize) - p;
        float radiusSquared = max(dot(p,p), 1e-30);
        float k = max(PK_Size / radiusSquared, 1.0);
        p *= k;
        derivative *= k;
        p += PK_C;
        a = abs(p);
        radius = max(a.x, max(a.y, a.z));
        if (i < PK_ColorIterations) pkOrbitTrap = min(pkOrbitTrap, abs(vec4(p, radius)));
    }
    return abs(0.5 * pkMenger(p - PK_Offset) / derivative - PK_DEoffset);
}

float DE(vec3 p){float d=pseudoKleinianDE(p);orbitTrap=pkOrbitTrap;return d;}
