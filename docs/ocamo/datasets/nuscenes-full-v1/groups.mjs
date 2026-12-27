// Public nuScenes-devkit splits.py, ProjFusion train.txt, ProjFusion val.txt
import {readFileSync} from 'node:fs'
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
const [splits, train, val] = process.argv.slice(2).map(p=>readFileSync(p,'utf8'))
auditLists(splits, train, val)
const get=name=>splits.split('\n'+name+' = ')[1].split("]")[0].match(/scene-\d{4}/g)
const group={}, va=new Set(val.trim().split(/\s+/))
for(const s of get('val'))group[s]=va.has(s)?'V35':'T115'
for(const s of va)group[s]=group[s]||'M135'
for(const s of get('test'))group[s]='TEST150'
console.log(JSON.stringify(group))
