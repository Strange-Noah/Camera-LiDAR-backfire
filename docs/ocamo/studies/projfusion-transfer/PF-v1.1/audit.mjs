// PF-v1.1 | Node.js 20+ | no packages, weights, sensor data or private metadata.
// Only public upstream source lists are needed. No project holdout identifiers.
export function auditLists(splits, trainText, valText) {
  const read = (name) => {
    const body = splits.split("\n" + name + " = ")[1].split("]")[0]
    return new Set(body.match(/scene-\d{4}/g))
  }
  const union = (a,b) => new Set([...a,...b])
  const tr = union(read("train_detect"),read("train_track"))
  const va = read("val"), te = read("test")
  const tv = union(tr,va), mini = union(read("mini_train"),read("mini_val"))
  const names = x => x.trim().split(/\s+/)
  const pfTr = new Set(names(trainText)), pfVa = new Set(names(valText))
  const pf = union(pfTr,pfVa)
  if (names(trainText).length !== 680 || names(valText).length !== 170 || pf.size !== 850) {
    throw Error("Unexpected PF split or duplicate names")
  }
  const count = (a,b) => [...a].filter(s => b.has(s)).length
  const row = a => [a.size,count(a,pfTr),count(a,pfVa),a.size-count(a,pf)]
  const actual = [tr,va,tv,mini,te].map(row)
  const expected = [[700,565,135,0],[150,115,35,0],[850,680,170,0],[10,9,1,0],[150,0,0,150]]
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw Error("Unexpected split matrix")
  const allocation = []
  for (let k = 0; k < 25; k++) {
    const n = Array(6).fill(0)
    for (let rank = 0; rank < 135; rank++) n[(rank+k)%6]++
    if (Math.min(...n) !== 22 || Math.max(...n) !== 23) throw Error("Unbalanced assignment")
    allocation.push(n)
  }
  return {columns:["n","pf_train","pf_val","outside"],rows:["train","val","trainval","mini","test"],
          counts:actual, candidate_union:union(va,pfVa).size, matched_per_donor_full_panel:[22,23]}
}

// Rigid transformations with column vectors. Coordinates below are synthetic.
export function checkRig() {
  const dot = (a,b) => a.reduce((s,r,i)=>s+r*b[i],0)
  const transpose = a => a[0].map((_,i)=>a.map(r=>r[i]))
  const mul = (...ms) => ms.reduce((a,b)=>a.map(r=>transpose(b).map(c=>dot(r,c))))
  const sub = (a,b) => a.map((r,i)=>r-b[i])
  const norm = a => Math.sqrt(dot(a,a))
  const error = (a,b) => Math.max(...sub(a.flat(),b.flat()).map(Math.abs))
  const I = [[1,0,0],[0,1,0],[0,0,1]]
  const R = m => m.slice(0,3).map(x=>x.slice(0,3))
  const t = m => m.slice(0,3).map(x=>x[3])
  const pose = (r,v=[0,0,0]) => r.map((row,i)=>[...row,v[i]]).concat([[0,0,0,1]])
  const inv = m => pose(transpose(R(m)),transpose(R(m)).map(row=>-dot(row,t(m))))
  function rot(axis,deg) {
    const o=I.map(z=>z.slice()), c=Math.cos(deg*Math.PI/180), s=Math.sin(deg*Math.PI/180)
    const x=(axis+1)%3, y=(axis+2)%3
    o[x][x]=o[y][y]=c
    o[x][y]=-s
    o[y][x]=s
    return o
  }
  const max = {composition:0,original_Q:0,injection_roundtrip:0,center_3D:0,
               displacement_6D:0,time_zero:0}
  let doubleDetected=0, wrongFixed=0, n=0
  const rec=(k,v)=>{max[k]=Math.max(max[k],v)}
  for (const yaw of [0,55,-55,180,110,-110])
    for (const i of [0,1,2])
      for (const j of [-9,0,9])
        for (const dt of [-.035,0,.035]) {
          const A=pose(rot(0,2),[1.1,.06,1.82])
          const B=pose(mul(rot(2,yaw),rot(0,-90)),[1.3,.4,1.55])
          const gL=pose(rot(2,18),[730,1200,0])
          const gC=mul(gL,pose(rot(2,13*dt),[12*dt,.2*dt,0]))
          const M=mul(inv(A),inv(gC),gL,A)
          const X=mul(inv(B),A), H=mul(inv(A),inv(gL),gC,B)
          const D=pose(rot(i,j)), X0=mul(inv(D),X)
          const U=rot(i,-3.3), v=[.01,-.02,.03]
          const pure=mul(pose(U),X0), x6=mul(pose(U,v),X0)
          rec("composition",error(mul(X,M),inv(H)))
          rec("original_Q",error(mul(inv(M),inv(X0)),mul(H,D)))
          rec("injection_roundtrip",error(mul(D,X0),X))
          rec("center_3D",error(t(inv(pure)),t(inv(X0))))
          rec("displacement_6D",Math.abs(norm(sub(t(inv(x6)),t(inv(X0))))-norm(v)))
          if (dt===0) rec("time_zero",error(M,pose(I)))
          else if (error(mul(X,M,M),inv(H))>1e-3) doubleDetected++
          if (norm(sub(t(inv(pose(R(pure),t(X0)))),t(inv(X0))))>1e-3) wrongFixed++
          n++
        }
  if (!Object.values(max).every(v=>v<1e-9) || doubleDetected!==108 || wrongFixed!==162 || n!==162) {
    throw Error("Synthetic check failed")
  }
  return {n,max,double_compensation_detectable:doubleDetected,wrong_translation_lock_detectable:wrongFixed}
}

const pf = "https://raw.githubusercontent.com/gitouni/ProjFusion/30236d6b3cc339d2515a04357555633a231ae650/cache/nuscenes_split/"
const dev = "https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/b40adc467b919192899405d9b77871afee8efa07/python-sdk/nuscenes/utils/splits.py"
async function download(url) {
  const response = await fetch(url)
  if (!response.ok) throw Error("Cannot read public source: " + response.status)
  return response.text()
}
const lists = await Promise.all([dev,pf+"train.txt",pf+"val.txt"].map(download))
console.log(JSON.stringify({splits:auditLists(...lists),synthetic:checkRig()},null,2))
