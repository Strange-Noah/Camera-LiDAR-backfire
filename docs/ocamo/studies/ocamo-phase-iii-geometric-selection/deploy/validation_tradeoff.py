"""Validate the frozen beta=0.5 observable domain and conditional C+ on existing Validation."""
import json
from pathlib import Path
import sys
from time import monotonic, time

import numpy as np

from phase_iii.execution import RealTrack, array_save, atomic_json, digest
from phase_iii.geometry import Bank
from phase_iii.pilot import FRAMES, frame_identity
from phase_iii.teacher import Domain, max_margin, response_teacher


root, base, original = map(Path, sys.argv[1:4])
deadline = int(sys.argv[4])


def leased():
    if time()+65 >= deadline or (root/"BUDGET_STOP").exists():
        raise SystemExit("controlled Validation tradeoff lease")


for index in range(24):
    folder = root/"validation-tradeoff"/f"{index:02}"
    if (folder/"TRACK_DONE.json").exists():
        continue
    leased()
    track = RealTrack("validation", index, base)
    for i in range(40):
        leased()
        row = folder/f"{i:02}"
        if (row/"result.json").exists():
            continue
        source = original/"queues"/"validation"/f"{index:02}"/f"{i:02}"
        source_path = source/"weights.npz"
        source_receipt = source/"checkpoint.json"
        previous = json.loads(source_receipt.read_bytes())["state"]
        assert previous["status"]=="accepted" and previous["output"]["weight_sha256"]==digest(source_path)
        f = track.frame(i)
        b,p = f["b"],f["p"]
        with np.load(source_path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["feature_ids"],f["id"])
            assert str(data["matrix_id"])==frame_identity(f["id"],p,b)
            np.testing.assert_array_equal(data["Oracle"],f["teacher"])
            w_m,w_o = data["M"],data["Oracle"]
        w0 = Domain(f["v"])
        wv = Domain.effective(f["v"],.5)
        min_o = float((b@w_o).min())
        min_m = float((b@w_m).min())
        assert abs(min_m-previous["output"]["lp"]["lower"]) < 1e-7
        gamma = min_o+.5*(min_m-min_o)
        t0 = monotonic()
        cplus,cp = response_teacher(p,b,p@w_o,w0,w_m,gamma=gamma,cap=25)
        t1 = monotonic()
        wm,lp = max_margin(b,wv,seconds=40)
        t2 = monotonic()
        wr,rp = response_teacher(p,b,p@w_o,wv,wm,cap=25)
        t3 = monotonic()
        weights = {"Cplus":cplus,"Wv-M":wm,"Wv-R":wr}
        asset = row/"weights.npz"
        array_save(asset,feature_ids=f["id"],**weights)
        landscape = None
        if i in FRAMES:
            old=previous["output"]["landscape"]
            original_scores=np.asarray(old["losses"])
            W=np.column_stack(list(weights.values()))
            def evaluate(theta):
                leased()
                return f["evaluator"].terms(f["camera"],theta)[1]
            candidates=np.asarray(old["candidates"])
            scores=np.vstack([np.stack([evaluate(y) for y in candidates[start:start+32]])@W
                              for start in range(0,len(candidates),32)])
            joined=np.column_stack((original_scores[:,old["methods"].index("Uniform")],scores))
            bank=Bank(W,evaluate)
            bank.candidates=candidates.tolist()
            bank.losses=joined.tolist()
            metrics=bank.metrics(f["gt"],track.tolerance["absolute"]*len(f["id"]),track.tolerance["relative"],0)[1:]
            landscape={"metrics":dict(zip(weights,metrics,strict=True)),
                       "losses":dict(zip(weights,scores.T.tolist(),strict=True)),"candidates":len(candidates)}
        atomic_json(row/"result.json",{"source_checkpoint_sha256":digest(source_receipt),
                                      "weights_sha256":digest(asset),"gamma":gamma,"certificates":{"Cplus":cp,"Wv-M":lp,"Wv-R":rp},
                                      "probes":{k:track.probes(f,w) for k,w in weights.items()},"landscape":landscape,
                                      "cost_s":{"Cplus":t1-t0,"Wv-M":t2-t1,"Wv-R":t3-t2},
                                      "feasibility":{"Cplus":w0.residual(cplus),"margin_slack":float((b@cplus).min()-gamma),
                                                     "Wv-M":wv.residual(wm),"Wv-R":wv.residual(wr)}})
        atomic_json(root/"LIVE_AI_TRADEOFF.json",{"tracks_complete":index,"frames_in_track":i+1,
                                                 "last_frame_solver_s":t3-t0,"population":960})
    atomic_json(folder/"TRACK_DONE.json",{"frames":40})
atomic_json(root/"AI_TRADEOFF_DONE.json",{"tracks":24,"frames":960,"landscapes":120})
