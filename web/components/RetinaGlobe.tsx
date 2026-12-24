"use client";
import { useEffect, useRef, useState } from "react";
import { useTheme } from "@/lib/useTheme";

const W = [0, 0.1, 0.2, 0, 0.08, 0.16, 0.55, 0.1, 0.1, 0.5, 0.2, 0.08, 0, 0.1, 0.08, 0];
const VS = "attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}";
const FS = `precision highp float;
uniform vec2 uRes; uniform float uT; uniform vec2 uM; uniform float uW[16]; uniform float uL;
float h21(vec2 p){p=fract(p*vec2(123.34,456.21));p+=dot(p,p+45.32);return fract(p.x*p.y);}
float vn(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y);}
float fbm(vec2 p){float s=0.,a=.5;for(int i=0;i<4;i++){s+=a*vn(p);p*=2.03;a*=.5;}return s;}
vec3 hot(float v){v=clamp(v,0.,1.);return vec3(clamp(3.*v,0.,1.),clamp(3.*v-1.,0.,1.),clamp(3.*v-2.,0.,1.));}
void main(){
 vec2 p=(gl_FragCoord.xy-.5*uRes)/(.5*min(uRes.x,uRes.y));
 float R=.76; float rr=length(p)/R;
 vec3 amber=vec3(.95,.69,.29);
 if(rr>1.){ float g=exp(-(rr-1.)*6.5)*.42*(1.-.5*uL)*(1.-smoothstep(1.0,1.2,rr)); gl_FragColor=vec4(amber*g*.8,g*.8); return; }
 vec3 n=vec3(p/R,sqrt(max(1.-rr*rr,0.)));
 float yaw=sin(uT*.45)*.62+uM.x*.5, pit=sin(uT*.31)*.18-uM.y*.35;
 float cy=cos(yaw),sy=sin(yaw),cp=cos(pit),sp=sin(pit);
 vec3 m=vec3(cy*n.x+sy*n.z,n.y,-sy*n.x+cy*n.z);
 m=vec3(m.x,cp*m.y-sp*m.z,sp*m.y+cp*m.z);
 vec2 q=m.xy; float vis=m.z;
 float rad=length(q);
 vec3 base=mix(vec3(.86,.40,.17),vec3(.36,.11,.05),pow(clamp(rad*1.05,0.,1.),1.7));
 base*=.86+.28*fbm(q*3.2+3.1);
 vec2 mq=q-vec2(-.18,-.04); base=mix(base,base*vec3(.62,.5,.5),exp(-dot(mq,mq)*38.)*.8);
 vec2 dc=vec2(.34,.10); vec2 d=q-dc; float dr=length(d);
 float disc=smoothstep(.115,.07,dr); base=mix(base,vec3(.97,.84,.58),disc);
 float a=atan(d.y,d.x); float bend=a+.9*sin(dr*5.+fbm(q*2.)*2.);
 float rd=1.-abs(2.*fbm(vec2(bend*3.4,dr*2.2))-1.);
 float ves=smoothstep(.86,.97,rd)*smoothstep(.06,.14,dr)*(1.-smoothstep(.55,1.15,dr));
 float rd2=1.-abs(2.*vn(vec2(bend*7.,dr*5.+1.7))-1.);
 ves=max(ves,smoothstep(.90,.985,rd2)*.7*smoothstep(.1,.3,dr)*(1.-smoothstep(.3,.95,dr)));
 base=mix(base,vec3(.30,.04,.03),ves*.88);
 vec2 gq=(q+vec2(.92))/1.84*4.; vec2 gf=fract(gq);
 float heat=0.;
 for(int j=0;j<4;j++)for(int i=0;i<4;i++){
  float w=uW[j*4+i]; if(w<=0.) continue;
  vec2 c=vec2(float(i)+.5,float(j)+.5); vec2 dd=(gq-c);
  float pl=.65+.35*sin(uT*1.7+float(i*3+j*5));
  heat+=w*pl*exp(-dot(dd,dd)*1.35);
 }
 heat=clamp(heat*1.5,0.,1.);
 base=mix(base,hot(.18+.42*heat),heat*.5*smoothstep(.0,.25,vis));
 vec2 ge=min(gf,1.-gf); float gline=1.-smoothstep(.0,.035,min(ge.x,ge.y));
 float inside=step(abs(q.x),.92)*step(abs(q.y),.92)*step(rad,.97);
 float scan=exp(-pow((fract(uT*.13)*2.4-1.2)-q.y,2.)*160.);
 base+=vec3(.95,.8,.55)*gline*inside*(.10+.45*scan);
 float limb=pow(max(vis,0.),.55); vec3 col=base*(.30+.85*limb);
 if(vis<=0.){ col=vec3(.30,.12,.07)*(.55+.45*(1.-rr)); }
 vec3 L=normalize(vec3(-.45,.55,.7)); float sp2=pow(max(dot(reflect(-L,n),vec3(0,0,1)),0.),48.);
 col+=vec3(1.,.9,.75)*sp2*.12;
 col+=amber*pow(1.-n.z,3.)*(.55-.33*uL);
 col*=1.-uL*.14*pow(1.-n.z,2.);
 float al=smoothstep(1.,.985,rr);
 gl_FragColor=vec4(col*al,al);
}`;

export default function RetinaGlobe() {
  const ref = useRef<HTMLCanvasElement>(null);
  const [ok, setOk] = useState(true);
  const theme = useTheme();
  const light = useRef(0);
  light.current = theme === "light" ? 1 : 0;
  useEffect(() => {
    const cv = ref.current!;
    const gl = cv.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: true });
    if (!gl) { setOk(false); return; }
    const sh = (t: number, s: string) => { const o = gl.createShader(t)!; gl.shaderSource(o, s); gl.compileShader(o); return o; };
    const pr = gl.createProgram()!;
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) { setOk(false); return; }
    gl.useProgram(pr);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(pr, "a"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const uL = gl.getUniformLocation(pr, "uL"), uRes = gl.getUniformLocation(pr, "uRes"), uT = gl.getUniformLocation(pr, "uT"), uM = gl.getUniformLocation(pr, "uM");
    gl.uniform1fv(gl.getUniformLocation(pr, "uW"), new Float32Array(W.map((x) => x * 2.0)));
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let mx = 0, my = 0, tx = 0, ty = 0, raf = 0;
    const onMove = (e: PointerEvent) => { const r = cv.getBoundingClientRect(); tx = ((e.clientX - r.left) / r.width - 0.5) * 2; ty = ((e.clientY - r.top) / r.height - 0.5) * 2; };
    addEventListener("pointermove", onMove);
    const t0 = performance.now();
    const frame = () => {
      const d = Math.min(devicePixelRatio || 1, 1.5), w = Math.round(cv.clientWidth * d), h = Math.round(cv.clientHeight * d);
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      gl.viewport(0, 0, cv.width, cv.height);
      mx += (tx - mx) * 0.05; my += (ty - my) * 0.05;
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(uRes, cv.width, cv.height); gl.uniform1f(uT, reduce ? 1.2 : (performance.now() - t0) / 1000); gl.uniform2f(uM, mx, my); gl.uniform1f(uL, light.current);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      if (!reduce) raf = requestAnimationFrame(frame);
    };
    frame();
    return () => { cancelAnimationFrame(raf); removeEventListener("pointermove", onMove); };
  }, []);
  return (
    <div className="globe" role="img" aria-label="Rotating 3D retina with a glowing attention heatmap">
      {ok ? <canvas ref={ref} /> : <div className="fallback" />}
    </div>
  );
}
