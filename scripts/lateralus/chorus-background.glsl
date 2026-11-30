uniform float u_rehearsalBackground;
uniform float u_rehearsalTime;

// The trap is pulled back by the same quadratic map as the foreground.
// These curves are its preimages, so they follow the live seed and camera.
vec3 rehearsalBackground(vec2 z, vec2 seed) {
    float trap = 0.0;
    for (int step = 0; step < 28; step++) {
        z = cMul(z, z) + seed;
        vec2 w = z - seed;
        float radius = length(w);
        float phase = 2.6 * log(max(radius, 0.0001));
        float spiral = abs(dot(w, vec2(cos(phase), sin(phase))));
        float envelope = smoothstep(0.035, 0.15, radius) * (1.0 - smoothstep(1.1, 1.8, radius));
        float filament = exp(-29.0 * spiral) * envelope;
        float core = exp(-46.0 * abs(radius - 0.47));
        float weight = exp(-0.085 * float(step));
        trap = max(trap, weight * (0.79 * filament + 0.21 * core));
        if (dot(z, z) > 256.0) break;
    }
    return mix(vec3(0.029, 0.061, 0.22), vec3(0.39, 0.71, 0.98), trap);
}
