"""Post-hoc bounds from the published, unsigned basis31a errors. Units are degrees."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import sys
import json
import numpy as np

PUBLIC_SHA = "a75903ed674a341e73f10ed6568eed7a2d3fd29ff97d0f1065e41c12fede72ce"
VIEWS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
         "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
CONFIGS = tuple(product(("3D", "6D"), ("initial", "current")))


def require(value, why):
    if not value:
        raise ValueError(why)


def parse(data):
    require(sha256(data).hexdigest() == PUBLIC_SHA, "unexpected paired.json")
    rows = json.loads(data)
    expected = set(product((1, 2), VIEWS, ("3D", "6D"), ("initial", "current")))
    require({(r["scene"], r["view"], r["arm"], r["crop"]) for r in rows} == expected,
            "incomplete design")
    require([r["index"] for r in rows] == list(range(48)), "order/multiplicity")
    for row in rows:
        for mode in ("original", "virtual"):
            x = row[mode]
            require(len(x["frame_deg"]) == 40 and len(x["step_deg"]) == 3 and
                    x["no_points"] == 0 and x["stable"] == (max(x["frame_deg"][-5:]) <= 1),
                    "invalid trace")
    return rows


def bounds(x):
    # Any successful compensation has a magnitude in [e-1,e+1] for each frame.
    tail = x[:, -5:]
    lo, hi = np.maximum(0, tail.max(axis=1)-1), tail.min(axis=1)+1
    possible = lo <= hi
    best = max(int(np.sum((lo <= v) & (v <= hi))) for v in hi)
    e = np.sort(x.ravel())
    frame_cap = int(max(np.searchsorted(e, e+2, side="right") - np.arange(len(e))))
    window = np.lib.stride_tricks.sliding_window_view(x, 5, axis=1)
    now = x[:, :-1] <= 1
    later = x[:, 1:]
    return dict(tracks=len(x), frames=x.size, hits=int((x <= 1).sum()),
                stable=int((tail.max(axis=1) <= 1).sum()),
                hits_with_next=int(now.sum()), retained=int((now & (later <= 1)).sum()),
                next_above_2=int((now & (later > 2)).sum()),
                tail_span_gt2=int(sum(~possible)), stable_cap=best, hits_cap=frame_cap,
                jumps_gt2=int((abs(np.diff(x, axis=1)) > 2).sum()), pairs=len(x)*39,
                windows_span_gt2=int((np.ptp(window, axis=-1) > 2).sum()), windows=len(x)*36)


def add(parts):
    return {k: sum(m[k] for m in parts) for k in parts[0]}


def summarize(rows):
    data = {}
    for view in VIEWS:
        sub = [r for r in rows if r["view"] == view]
        x = np.array([r["virtual"]["frame_deg"] for r in sub])
        scenes = np.array([r["scene"] for r in sub])
        configs = {a + "_" + c: bounds(x[[r["arm"] == a and r["crop"] == c for r in sub]])
                   for a, c in CONFIGS}
        data[view] = dict(shared=bounds(x), by_config=configs,
                          late_medians_deg=[float(np.median(x[scenes == s, 20:])) for s in (1, 2)],
                          tail_spans_deg=np.ptp(x[:, -5:], axis=1).tolist())
    nonfront = [data[v] for v in VIEWS[1:]]
    return dict(source_sha256=PUBLIC_SHA, mode="virtual", per_view=data,
                nonfront_per_view=add([d["shared"] for d in nonfront]),
                nonfront_per_view_config=add([x for d in nonfront for x in d["by_config"].values()]),
                nonfront_by_config={f: add([d["by_config"][f] for d in nonfront])
                                    for f in nonfront[0]["by_config"]})


if __name__ == "__main__":
    raw = Path(sys.argv[1]).read_bytes()
    print(json.dumps(summarize(parse(raw)), indent=2, sort_keys=True, allow_nan=False))
