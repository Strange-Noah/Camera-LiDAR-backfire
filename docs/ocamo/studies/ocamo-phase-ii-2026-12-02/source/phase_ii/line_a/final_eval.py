"""Run held-out response and fixed-vs-dynamic causal evaluation after model freeze."""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from ..archive import Archive, BASE
from ..common import Job, PROTOCOL, atomic_json, file_digest, population
from .cloud import require_checkout, BASE_COMMIT, X0_FIELDS, frozen_module, load_track, read_protocol
from .evaluation import evaluate, paired_scenes
from .bank import bank_metrics
from .online import ObservedFrame, descriptor_predictor, online_trace, measured_so3
from .training import features


def run_track(archive, specification, metadata, core, frozen_data, model,
              scales, descriptor, tolerance, edge_support_px, original_model=None, history_mode=None):
    geometry, truth = archive.geometry(specification,metadata)
    track = load_track(archive,specification,metadata,frozen_data,
                       descriptor,history_mode,held_out=True)
    with torch.no_grad():
        predicted = model(features(track,descriptor,scales),torch.as_tensor(track.response.counts)).numpy()
        weights = {"model":predicted,"original":np.ones_like(track.teacher),"oracle":track.teacher}
        if original_model is not None:
            weights["v1"] = original_model(features(track,"X0",scales),torch.as_tensor(track.response.counts)).numpy()
    directions=read_protocol("directions.json")
    held_directions=np.tile(np.asarray(directions["B"])[::2],(len(track.held_out.radii)//(len(directions["B"])//2),1))
    result = {}
    edges=np.r_[0,np.cumsum(track.response.counts)]
    banks = bank_metrics(archive, specification, metadata, core, track.response.counts, weights)
    for name, values in weights.items():
        result[name]=evaluate(track.held_out,track.teacher,values,tolerance,directions=held_directions)
        result[name]["bank_best"]=banks[name]
    def produce():
        for i,(pose,k,size,_) in enumerate(geometry):
            packet=archive.packet(specification,i,keys=(*X0_FIELDS,"image_edge_xy"))
            static={name:packet[name] for name in X0_FIELDS}
            yield ObservedFrame(specification.tokens[i],static,dict(intrinsics=k,image_size=size,
                                image_edges=packet["image_edge_xy"]),pose,packet["xyz"],cKDTree(packet["image_edge_xy"]))
    prediction=descriptor_predictor(model,frozen_data,scales,descriptor,core,edge_support_px)
    baseline=(lambda frame,theta,prior:(np.ones(len(frame.point_xyz)),None,{}))
    def oracle():
        index = 0
        def next_weights(frame,theta,prior):
            nonlocal index
            values = track.teacher[edges[index]:edges[index+1]]
            index += 1
            return values,None,{}
        return next_weights
    result["online_fixed"]=measured_so3(online_trace(produce(),track.scene,core,prediction,True,history_mode),truth)
    result["online_dynamic"]=measured_so3(online_trace(produce(),track.scene,core,prediction,False,history_mode),truth)
    result["online_original"]=measured_so3(online_trace(produce(),track.scene,core,baseline),truth)
    result["online_oracle"]=measured_so3(online_trace(produce(),track.scene,core,oracle()),truth)
    if original_model is not None:
        baseline=descriptor_predictor(original_model,frozen_data,scales,"X0",core,edge_support_px)
        result["online_v1"]=measured_so3(online_trace(produce(),track.scene,core,baseline),truth)
    return dict(scene=track.scene,camera=track.camera,condition=track.condition,results=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",type=Path,required=True)
    parser.add_argument("--archive",type=Path,default=BASE)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--v1-checkpoint-member")
    parser.add_argument("--edge-support-px",type=float,required=True)
    parser.add_argument("--partition",choices=("validation","test"),required=True)
    parser.add_argument("--validation-selection-receipt",type=Path)
    parser.add_argument("--history",choices=("H5","H10","Hexp"))
    parser.add_argument("--max-tracks",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    if not args.execute or args.max_tracks < 1:
        parser.error("evaluation requires --execute and an explicit positive --max-tracks")
    receipt_digest = None
    if args.partition == "test":
        if args.validation_selection_receipt is None:
            parser.error("Test evaluation requires a frozen Validation selection receipt")
        receipt = json.loads(args.validation_selection_receipt.read_bytes())
        expected = dict(stage="A3-A5-LOCK",partition="validation",status="ACCEPTED",
                        base_commit=BASE_COMMIT,checkpoint_sha256=file_digest(args.checkpoint),
                        population_sha256=file_digest(PROTOCOL/"population.json"),
                        history=args.history,edge_support_px=args.edge_support_px,
                        v1_checkpoint_member=args.v1_checkpoint_member)
        if any(receipt.get(k) != v for k,v in expected.items()):
            parser.error("Validation selection receipt does not bind this frozen evaluation")
        receipt_digest = file_digest(args.validation_selection_receipt)
    require_checkout(args.checkout)
    frozen,data=(frozen_module(args.checkout,n) for n in ("model","data"))
    sys.path.insert(0,str(args.checkout));core=importlib.import_module("ocamo.full_method.core")
    archive=Archive(args.archive)
    checkpoint=torch.load(args.checkpoint,weights_only=True)
    descriptor=checkpoint["descriptor"]
    scales=checkpoint["input_scales"]
    dim=sum(2*len(v[0]) for k,v in scales.items() if k=="X0" or descriptor!="X0")
    model=frozen.Predictor("M2",dim)
    model.load_state_dict(checkpoint["best_state"]);model.eval()
    v1=None
    if args.v1_checkpoint_member:
        v1=frozen.Predictor("M2",len(scales["X0"][0])*2)
        v1.load_state_dict(torch.load(archive.checked(args.v1_checkpoint_member),weights_only=True)["model"])
        v1.eval()
    tracks=population(args.partition)[:args.max_tracks]
    metadata=archive.camera_metadata(tracks)
    outcomes=[]
    for t in tracks:
        ident=dict(base=BASE_COMMIT,archive=archive.files["ceiling/recovered-calibration-and-geometry.tar"]["sha256"],
                   checkpoint=file_digest(args.checkpoint),population=file_digest(PROTOCOL/"population.json"),
                   scene=t.scene,camera=t.camera,condition=t.condition)
        cfg=dict(history=args.history,edge_support_px=args.edge_support_px,
                 original_checkpoint=args.v1_checkpoint_member,selection_sha256=receipt_digest)
        job=Job(args.output.parent/f"{args.output.stem}-tracks"/f"{t.scene}-{t.camera}",ident,cfg)
        outcomes.append(job.execute(lambda previous:run_track(archive,t,metadata,core,data,model,scales,
                         descriptor,checkpoint["signed_tolerance"],args.edge_support_px,v1,args.history)))
    complete=[o["output"] for o in outcomes if o["status"]=="accepted"]
    grouped={}
    measures=["online_original","online_oracle"]+(["online_v1"] if v1 is not None else [])
    for method in ["online_dynamic",*measures]:
        grouped[method]={}
        for row in complete:
            grouped[method].setdefault(row["scene"],[]).append(row["results"][method][-1]["so3_degrees"])
    paired = {method:paired_scenes(grouped["online_dynamic"],grouped[method],float) for method in measures} if complete else {}
    atomic_json(args.output,dict(status="ACCEPTED" if len(complete)==len(tracks) else "FAILED",tracks=outcomes,
                                 paired_final_so3_degrees=paired, partition=args.partition,
                                 selection_receipt_sha256=receipt_digest,
                                 includes_full_frozen_partition=len(tracks)==len(population(args.partition))))


if __name__=="__main__":
    main()
