"""Stable experiment IDs. Candidate choices are explicit development inputs."""
from .training import SEEDS

A3 = {(loss,desc):f"A-{loss}-{desc}" for loss in ("G0","R","M","C") for desc in ("X0","Xnew")}
TEMPORAL = ("T1","T5","T10","T20","T40","Tmulti","Tmix")
MODULE = ("X0","X0-matched","Xnew","Xnew-XS","Xnew-XJ","Xnew-XV")
HISTORY = ("H5","H10","Hexp")


def jobs(stage, selected=None, approved_a4=False):
    if stage == "A3":
        return [{"id":name,"loss":loss,"descriptor":desc,"schedule":"Tmix","seed":SEEDS[0]}
                for (loss,desc),name in A3.items()]
    if selected not in A3 or selected[0]=="G0":
        raise ValueError("select one Validation-supported non-G0 factorial cell")
    loss, desc = selected
    if stage == "A3-module":
        return [dict(id=f"A3-module-{loss}-{d}",loss=loss,descriptor=d,schedule="Tmix",seed=SEEDS[0]) for d in MODULE]
    if stage == "A3-repeat":
        return [dict(id=f"{A3[l,d]}-{seed}",loss=l,descriptor=d,schedule="Tmix",seed=seed)
                for l,d in (selected,("G0",desc)) for seed in SEEDS[1:]]
    if stage == "A4":
        return [dict(id=f"A4-{l}-{desc}-{schedule}",loss=l,descriptor=desc,schedule=schedule,seed=SEEDS[0])
                for l in (loss,"G0") for schedule in TEMPORAL]
    if stage == "A5":
        if not approved_a4:
            raise ValueError("A5 requires an accepted Validation-only A4 gate")
        return [dict(id=f"A5-{loss}-{mode}",loss=loss,descriptor=desc,schedule="Tmix",history=mode,seed=SEEDS[0])
                for mode in HISTORY]
    raise ValueError(stage)
