#version 330 core
// Offline research renderer; artist distance estimators are not certified SDFs.
out vec4 fragColor;
uniform vec2 uResolution;
uniform vec3 Eye, Target, Up;
uniform float FOV;
uniform float uMinEpsilon, uMaxDistance, uStepScale, uAOScale, uAOIntensity, uExposure;
uniform int uMaxSteps, uMode, uShadows, uMaterial;
uniform vec2 uJitter;
vec4 orbitTrap;
/* FORMULA */

vec3 normalAt(vec3 p, float e, vec3 fallback, out bool invalid) {
    vec2 k=vec2(1.,-1.);
    vec3 gradient=k.xyy*DE(p+k.xyy*e)+k.yyx*DE(p+k.yyx*e)
                 +k.yxy*DE(p+k.yxy*e)+k.xxx*DE(p+k.xxx*e);
    invalid=any(isnan(gradient))||any(isinf(gradient))||dot(gradient,gradient)<1e-30;
    return invalid ? fallback : normalize(gradient);
}
float ambientOcclusion(vec3 p, vec3 n, float e) {
    float result=0., weight=1., sum=0.;
    for(int i=0;i<6;i++) {
        float h=max(e*6.,uAOScale*.025)*pow(2.,float(i));
        result+=weight*clamp(1.-DE(p+n*h)/h,0.,1.);
        sum+=weight; weight*=.78;
    }
    return clamp(1.-uAOIntensity*result/sum,.08,1.);
}
float shadowAt(vec3 p, vec3 l, float e) {
    if(uShadows==0) return 1.;
    float t=max(e*8.,uAOScale*.001), visibility=1.;
    for(int j=0;j<32;j++) {
        float d=DE(p+l*t);
        if(d<e*.35) return .12;
        visibility=min(visibility,12.*d/t);
        t+=clamp(d*.7,e*2.,uAOScale*.3);
        if(t>uAOScale*8.) break;
    }
    return clamp(visibility,.12,1.);
}
vec3 tone(vec3 c) {
    c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);
    return pow(clamp(c,0.,1.),vec3(1./2.2));
}
void main() {
    if(uMode==3) {float value=DE(Eye);fragColor=vec4(value);return;}
    vec3 forward=normalize(Target-Eye);
    vec3 right=normalize(cross(forward,Up));
    vec3 up=normalize(cross(right,forward));
    vec2 uv=(2.*(gl_FragCoord.xy+uJitter)-uResolution)/uResolution.y;
    if(uMode==2) {float value=DE(Eye+vec3(uv,0.));fragColor=vec4(value);return;}
    vec3 rd=normalize(forward+FOV*(right*uv.x+up*uv.y));
    float t=0.,d=0.,e=uMinEpsilon;
    int count=0,status=0;
    for(int i=0;i<1024;i++) {
        if(i>=uMaxSteps) break;
        e=max(uMinEpsilon,t*FOV/uResolution.y*.5);
        d=DE(Eye+rd*t); count=i+1;
        if(isnan(d)||isinf(d)) {status=-2;break;}
        if(d<e) {status=1;break;}
        t+=max(d*uStepScale,e*.2);
        if(t>uMaxDistance) {status=2;break;}
    }
    if(uMode==1) {fragColor=vec4(t,float(count),float(status),d);return;}
    vec3 sky=mix(vec3(.025,.038,.055),vec3(.12,.20,.25),clamp(.5+.5*dot(rd,up),0.,1.));
    vec3 color=sky;
    bool invalidNormal=false;
    if(status==1) {
        vec3 p=Eye+rd*t;
        vec4 trap=orbitTrap;
        vec3 n=normalAt(p,max(e*.7,2e-7),-rd,invalidNormal);
        if(dot(n,rd)>0.) n=-n;
        float ao=ambientOcclusion(p,n,e);
        vec3 key=normalize(-forward*.65+up*.65-right*.7);
        vec3 fill=normalize(-forward*.4-up*.25+right*.8);
        float sh=shadowAt(p+n*e*3.,key,e);
        float diffuse=max(dot(n,key),0.)*sh;
        float fillLight=max(dot(n,fill),0.);
        float head=max(dot(n,-rd),0.);
        float metal=clamp(.5+.22*sin(2.7*log(1.+abs(trap.w)))+.22*sin(4.*trap.y),0.,1.);
        vec3 albedo=mix(vec3(.26,.39,.40),vec3(.67,.43,.20),metal);
        if(uMaterial==1) albedo=vec3(.48);
        if(uMaterial==2) albedo=mix(vec3(.14,.24,.29),vec3(.52,.59,.56),metal);
        vec3 h=normalize(key-rd);
        float spec=pow(max(dot(n,h),0.),36.)*sh;
        float fresnel=pow(1.-head,4.);
        color=albedo*(vec3(.07,.10,.14)*ao+vec3(1.45,1.20,.90)*diffuse
              +vec3(.25,.46,.60)*fillLight*ao+vec3(.10)*head*ao);
        color+=(vec3(.8,.72,.57)*spec*.55+vec3(.06,.11,.14)*fresnel)*ao;
        float fog=1.-exp(-t/(uMaxDistance*.75));
        color=mix(color,sky,fog*.65);
    } else if(status==0) {
        // Unresolved pixels remain identifiable in the separate diagnostic pass.
        color=sky*.22;
    } else if(status<0) color=vec3(1.,0.,1.);
    bool invalidShade=any(isnan(color))||any(isinf(color));
    if(uMode==4) {fragColor=vec4(float(invalidNormal),float(invalidShade),0.,1.);return;}
    fragColor=vec4(invalidShade?vec3(1.,0.,1.):tone(color*uExposure),1.);
}
