// Single-frequency gain-constrained oracle experiment; 2026-12-09.
// Node.js, no dependencies. Real representation of complex pressure matching.
function experiment(){
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), norm=a=>dot(a,a);
let seed=20261209;const rnd=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)*2-1;
const results=[];
for(const shift of [0,.28])for(const f of [125,250,500,750,1000]){
const H=Array.from({length:16},(_,m)=>Array.from({length:10},(_,s)=>{
const r=Math.hypot((m<8?4.6:5.4)+.2*Math.cos(m%8*Math.PI/4)-5-2*Math.cos(s*Math.PI/5),4.5+shift+.2*Math.sin(m%8*Math.PI/4)-4-2*Math.sin(s*Math.PI/5));
const p=-2*Math.PI*f*r/343;return [Math.cos(p)/(4*Math.PI*r),Math.sin(p)/(4*Math.PI*r)]}));
const A=[],d=[];for(let m=0;m<16;m++){const k=m<8?1:Math.sqrt(3);A.push(H[m].flatMap(([a,b])=>[k*a,-k*b]),H[m].flatMap(([a,b])=>[k*b,k*a]));d.push(...(m<8?H[m][5]:[0,0]));}
const apply=w=>A.map(a=>dot(a,w)), grad=w=>{const e=apply(w).map((v,i)=>d[i]-v);return Array.from({length:20},(_,j)=>A.reduce((s,a,i)=>s+a[j]*e[i],0))}, loss=w=>norm(apply(w).map((v,i)=>d[i]-v));
const project=w=>w.map((v,i)=>v/Math.max(1,Math.hypot(w[i-i%2],w[i-i%2+1])/2));
const L=A.reduce((s,a)=>s+norm(a),0);let w=project(Array.from({length:20},rnd).map(v=>2*v));const initial=loss(w);let rejects=0,violations=0,active=0;
for(let t=0;t<100;t++){const g=grad(w);let mu=norm(g)/norm(apply(g));if(!Number.isFinite(mu))break;let z;while(true){z=project(w.map((v,i)=>v+mu*g[i]));const p=z.map((v,i)=>v-w[i]);if(loss(z)<=loss(w)-norm(p)/mu+1e-14)break;mu/=2;rejects++;if(mu<1e-14)throw Error("line search");}if(loss(z)>loss(w)+1e-12)violations++;w=z;}
active=w.filter((v,i)=>i%2===0&&Math.hypot(v,w[i+1])>1.999999).length;
let v=project(Array.from({length:20},()=>0)); // same start comparison reconstructed below not needed
const pressure=apply(w);const pb=norm(pressure.slice(0,16))/8,pd=norm(pressure.slice(16))/24;
results.push({shift,f,initial,final:loss(w),rejects,violations,active,maxGain:Math.max(...w.filter((_,i)=>i%2===0).map((x,i)=>Math.hypot(x,w[2*i+1]))),AC:10*Math.log10(pb/pd),traceBound:L});
}
return results;
}
console.log(JSON.stringify(experiment(),null,2));
// Measured output (JS runtime):
/*
[
  {
    "shift": 0,
    "f": 125,
    "initial": 1.3610719646333946,
    "final": 0.002350293943634148,
    "rejects": 26,
    "violations": 0,
    "active": 1,
    "maxGain": 1.9999999999999998,
    "AC": 17.63420166918125,
    "traceBound": 1.1446041652967354
  },
  {
    "shift": 0,
    "f": 250,
    "initial": 1.8870129403734193,
    "final": 0.0020093803088190275,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 0.6710053711027831,
    "AC": 18.161223643964092,
    "traceBound": 1.1446041652967354
  },
  {
    "shift": 0,
    "f": 500,
    "initial": 1.153642752118319,
    "final": 0.001925020975067704,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 0.7197842533561456,
    "AC": 16.51094741131177,
    "traceBound": 1.1446041652967351
  },
  {
    "shift": 0,
    "f": 750,
    "initial": 1.3624924704632986,
    "final": 0.0051734060283093125,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 0.5506561708650823,
    "AC": 12.05958682197759,
    "traceBound": 1.1446041652967354
  },
  {
    "shift": 0,
    "f": 1000,
    "initial": 1.1121032905402854,
    "final": 0.002320902829062096,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 0.6570490088006358,
    "AC": 17.092984643970922,
    "traceBound": 1.1446041652967351
  },
  {
    "shift": 0.28,
    "f": 125,
    "initial": 0.5023032189186093,
    "final": 0.0015826908270243608,
    "rejects": 6,
    "violations": 0,
    "active": 1,
    "maxGain": 2,
    "AC": 19.018383759668538,
    "traceBound": 1.2775613490619944
  },
  {
    "shift": 0.28,
    "f": 250,
    "initial": 0.8296235178658493,
    "final": 0.0010576994974107077,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 1.8110184414023793,
    "AC": 18.421900750988225,
    "traceBound": 1.2775613490619944
  },
  {
    "shift": 0.28,
    "f": 500,
    "initial": 1.6721281261500387,
    "final": 0.001763270661080159,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 0.679813709882269,
    "AC": 16.436241569031132,
    "traceBound": 1.2775613490619944
  },
  {
    "shift": 0.28,
    "f": 750,
    "initial": 1.5155563202742994,
    "final": 0.0036166999107013352,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 0.5508456720728907,
    "AC": 14.100553790187647,
    "traceBound": 1.2775613490619944
  },
  {
    "shift": 0.28,
    "f": 1000,
    "initial": 1.3336618873652755,
    "final": 0.0014971512639801556,
    "rejects": 0,
    "violations": 0,
    "active": 0,
    "maxGain": 0.7052486704745203,
    "AC": 17.43613366065816,
    "traceBound": 1.2775613490619944
  }
]
*/
