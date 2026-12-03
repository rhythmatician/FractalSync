uniform int Family, Iterations;
uniform float BoxScale, OtherScale, MinRad2;
uniform vec3 CScale, Rotation;
// SPDX-License-Identifier: GPL-3.0-only
// Research adaptations of Mandelbulber (GPLv3) / MB3D formulas.
// Mandelbox: Tom Lowe. Amazing Surf: Kali and DarkBeam/Luca GN.
// Menger3: Knighty. Formula references and upstream versions: PROVENANCE.md.
// This implements stated formulas, not any Lars Rotgers artist preset.
// Scalar DEs below are rendering heuristics, not certified signed distances.

void amazingBoxStep(inout vec3 z, vec3 c, inout float derivative,
                    float scale, float minR2, float fold, mat3 rotation) {
    z = 2.0 * clamp(z, vec3(-fold), vec3(fold)) - z;
    float multiplier = scale / clamp(dot(z,z), minR2, 1.0);
    z = rotation * (multiplier * z) + c;
    derivative = abs(multiplier) * derivative + 1.0;
}

// MB3D Amazing Surf uses c.yxz. Cylinder variant intentionally omitted here:
// its scalar derivative recurrence is not a bound for cylindrical inversion.
void amazingSurfStep(inout vec3 z, vec3 c, inout float derivative,
                     float scale, float minR2, vec2 fold, mat3 rotation) {
    z.xy = 2.0 * clamp(z.xy, -fold, fold) - z.xy;
    float multiplier = scale / clamp(dot(z,z), minR2, 1.0);
    z = rotation * (multiplier * z + c.yxz);
    derivative = abs(multiplier) * derivative + 1.0;
}

// Menger3 M3D, zero pre-offset, independently adjustable CScale xyz and rotations.
// Sorting matches the three pairwise folds in Mandelbulber's menger3_m3d.cl.
void menger3Step(inout vec3 z, inout float derivative, float scale,
                 vec3 cscale, mat3 rotation1, mat3 rotation2) {
    z = rotation1 * abs(z);
    if (z.x < z.y) z.xy = z.yx;
    if (z.x < z.z) z.xz = z.zx;
    if (z.y < z.z) z.yz = z.zy;
    z = rotation2 * z;
    float h = 0.5 * (scale - 1.0) / scale * cscale.z;
    z.z = h - abs(z.z - h);
    z.xy = scale * z.xy - (scale - 1.0) * cscale.xy;
    z.z *= scale;
    derivative *= abs(scale);
}

mat3 turn(vec3 degrees) {
 vec3 a=radians(degrees),c=cos(a),s=sin(a);
 mat3 rx=mat3(1.,0.,0., 0.,c.x,s.x, 0.,-s.x,c.x);
 mat3 ry=mat3(c.y,0.,-s.y, 0.,1.,0., s.y,0.,c.y);
 mat3 rz=mat3(c.z,s.z,0., -s.z,c.z,0., 0.,0.,1.);
 return rz*ry*rx;
}

uniform int BoxRepeats;
float DE(vec3 point){
 vec3 z=point; float derivative=1.; orbitTrap=vec4(1e20); mat3 rotation=turn(Rotation);
 for(int i=0;i<96;i++) {
  if(i>=Iterations) break;
  bool otherStep=(i % (max(1,BoxRepeats)+1)==max(1,BoxRepeats));
  if(Family==3||(Family==1&&otherStep)) amazingSurfStep(z,point,derivative,OtherScale,MinRad2,vec2(1.),rotation);
  else if(Family==2&&otherStep) menger3Step(z,derivative,OtherScale,CScale,mat3(1.),rotation);
  else amazingBoxStep(z,point,derivative,BoxScale,MinRad2,1.,mat3(1.));
  if(i<6)orbitTrap=min(orbitTrap,vec4(abs(z),dot(z,z)));
  if(dot(z,z)>1e6)break;
 }
 return length(z)/max(derivative,1e-30);
}
