"""Project process work and Pod-hours from accepted measurements, separately from the hard lease."""
import argparse
import json
from math import ceil
from pathlib import Path


def report(measured, bank_seconds, remaining_lease_hours, price, b_seconds):
    timings=measured["forecast"]
    if len(timings)!=3:
        raise ValueError("all three new Stage V conditions require warm measurements")
    out={"quote_usd_h":price,"scope":"frozen A V/X/seed/final and B residual; timings conditional on independent two-worker A training",
         "forecast_status":"train-derived and separate provisional evaluation allowances"}
    for percentile,field in (("baseline","baseline_epoch_s"),("conservative","conservative_epoch_s")):
        planned=1.0 if percentile=="baseline" else 1.35
        costs=[v[field] for v in timings.values()]
        selected=sorted(costs)[1] if percentile=="baseline" else max(costs)
        v=measured[percentile+"_pod_hours"]
        x=selected*30/3600
        seeds=selected*30*ceil(4/2)/3600
        a_targets=3*120*bank_seconds*planned/3600
        final_bank=540*bank_seconds*planned/3600
        # Explicit unmeasured input/descriptor/online allowance, replaced by actual
        # end-to-end track wall after the Historical Test freeze is verified.
        online=(18 if percentile=="baseline" else 48)*108/3600
        blocks={"V_training":v,"V_X_R_shared_Validation":a_targets,"X_training":x,"R_four_seed_jobs":seeds,
                "final_540_banks":final_bank,"final_108_track_online_and_io_allowance":online}
        b_hours=(b_seconds if percentile=="baseline" else 1.20*b_seconds+1050)/3600
        out[percentile]={"a_pod_hours":blocks,"a_total_pod_hours":sum(blocks.values()),
             "a_total_usd":sum(blocks.values())*price,"b_remaining_usd":b_hours*price}
    out["actual_current_a_lease_upper_usd"]=remaining_lease_hours*price
    out["actual_current_a_lease_remaining_hours"]=remaining_lease_hours
    out["future_a_lease_upper_usd"]=None
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements",type=Path)
    parser.add_argument("--bank-seconds",type=float,required=True)
    parser.add_argument("--lease-left-hours",type=float,required=True)
    parser.add_argument("--price",type=float,required=True)
    parser.add_argument("--b-remaining-seconds",type=float,required=True)
    p=parser.parse_args()
    print(json.dumps(report(json.loads(p.measurements.read_bytes()),p.bank_seconds,p.lease_left_hours,p.price,p.b_remaining_seconds),
                     indent=2))
