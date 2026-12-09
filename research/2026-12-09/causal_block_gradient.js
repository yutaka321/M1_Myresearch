// Node.js, no dependencies. Causal block gradient verification, 2026-12-09.
// Analytic fractional-delay two-tap free-field RIR, not pyroomacoustics.
const L=128,B=128,S=10,M=16,fs=4000,alpha=3;
let seed=20261209;
const rnd=()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296*2-1};
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const norm=a=>Math.sqrt(dot(a,a));
const speakers=Array.from({length:S},(_,j)=>[5+2*Math.cos(j*2*Math.PI/S),4+2*Math.sin(j*2*Math.PI/S)]);
const results=[];
for(const shift of [0,.28]){
 const microphones=Array.from({length:M},(_,m)=>[ (m<8?4.6:5.4)+.2*Math.cos(m%8*Math.PI/4),4.5+shift+.2*Math.sin(m%8*Math.PI/4)]);
 const paths=microphones.map(p=>speakers.map(q=>{const r=Math.hypot(p[0]-q[0],p[1]-q[1]),d=r*fs/343,k=Math.floor(d),a=1/(4*Math.PI*r);return [k,a*(1-d+k),a*(d-k)]}));
 const D=Math.max(...paths.flat().map(p=>p[0]+1));
 // current block starts at t=0; x contains history and present.
 const x=Array.from({length:L+D+B},rnd), X=t=>x[t+L+D-1]??0;
 const w=Array.from({length:S*L},()=>rnd()*.03);
 // frozen past loudspeaker output: deliberately different prior filter
 const old=Array.from({length:S*L},()=>rnd()*.03);
 const uPast=Array.from({length:S},(_,s)=>Array.from({length:D},(_,i)=>{let t=i-D,z=0;for(let l=0;l<L;l++)z+=old[s*L+l]*X(t-l);return z}));
 const rows=[],target=[],offset=[];
 for(let m=0;m<M;m++)for(let t=0;t<B;t++){
  const a=new Float64Array(S*L);let c=0;
  for(let s=0;s<S;s++){
   const [k,h0,h1]=paths[m][s];
   for(const [delay,h] of [[k,h0],[k+1,h1]]){
    const j=t-delay;
    if(j<0)c+=h*uPast[s][j+D];
    else for(let l=0;l<L;l++)a[s*L+l]+=h*X(j-l);
   }
  }
  const weight=m<8?1:Math.sqrt(alpha);
  const [k,h0,h1]=paths[m][5];
  rows.push(a.map(v=>v*weight));offset.push(c*weight);
  target.push(m<8?h0*X(t-k)+h1*X(t-k-1):0);
 }
 const apply=v=>rows.map(a=>dot(a,v));
 const residual=v=>apply(v).map((z,i)=>target[i]-offset[i]-z);
 const loss=v=>{const e=residual(v);return dot(e,e)};
 const e=residual(w),g=new Float64Array(S*L);
 for(let i=0;i<rows.length;i++)for(let j=0;j<g.length;j++)g[j]+=rows[i][j]*e[i];
 let maxRel=0;
 for(let k=0;k<8;k++){
  const v=Array.from({length:g.length},rnd),n=norm(v);for(let j=0;j<v.length;j++)v[j]/=n;
  const h=1e-5,fd=(loss(w.map((z,j)=>z+h*v[j]))-loss(w.map((z,j)=>z-h*v[j])))/(2*h),an=-2*dot(g,v);
  maxRel=Math.max(maxRel,Math.abs(fd-an)/Math.max(Math.abs(fd),Math.abs(an),1e-12));
 }
 const Ag=apply(g),mu=dot(g,g)/dot(Ag,Ag),before=loss(w),after=loss(w.map((z,j)=>z+mu*g[j]));
 results.push({shift,maxDelay:D,gradientDirectionalRelativeError:maxRel,mu,before,after,ratio:after/before});
}
console.log(JSON.stringify(results,null,2));
// Measured output:
/*
[
  {
    "shift": 0,
    "maxDelay": 33,
    "gradientDirectionalRelativeError": 4.33501421842099e-8,
    "mu": 0.09204191672134408,
    "before": 1.0505822219397492,
    "after": 0.6742871179796578,
    "ratio": 0.6418223189943987
  },
  {
    "shift": 0.28,
    "maxDelay": 36,
    "gradientDirectionalRelativeError": 5.041009323111602e-9,
    "mu": 0.061415500051457184,
    "before": 1.2869426768717511,
    "after": 0.8277078581829086,
    "ratio": 0.6431582952823258
  }
]
*/
