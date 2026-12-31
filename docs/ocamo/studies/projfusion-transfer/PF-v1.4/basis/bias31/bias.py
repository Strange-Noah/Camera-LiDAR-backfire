"""Read-only controller audit. Stdout is a private diagnostic JSON, not a Git payload."""
import argparse
import gzip
import io
import json
import os
from hashlib import sha256
from contextlib import closing
from urllib.parse import urlparse
import numpy as np
from scipy.spatial.transform import Rotation as R
from angles import VIEWS, CONFIGS, require, parse, summarize

ROOT = "projects/ocamo/projfusion/PF-v1.4/"
# From basis31a/delivery.json and PF-v1.4/inventory.json at f9a631bd8cb499c35c84bd953d09c5c3532d3712.
OBJECTS = {
    "basis31a/paired.json": (143691, "a75903ed674a341e73f10ed6568eed7a2d3fd29ff97d0f1065e41c12fede72ce"),
    "basis31a/virtual.gz": (2995205, "43c4dae8d466d43f955068cd7789fe88bb4d25cc0715e28b9db12450fe3ec8b7"),
    "basis31a/original.gz": (2983114, "4b7be722217d3f85180ae2a3540b61da0f282188bec93647514bf67a4ede3e95"),
    "pack-27a/score0": (149457, "8e23b6bd2e67293a3bff951bb228595253c91a2ef585a91fe4523d19cf170496"),
    "dev27a/rows0.gz": (16536136, "0c7d11f2b13f7b4c1d6dbce0784d2fc0eadb7983d0ec9a51bdecd932f6aeed7b"),
    "dev27a/receipt0": (35680, "79fb6c4326d0dc0d6d4546e7002a79d312464eeb38205467d895d2166e348ae0"),
    "pack-27a/score1": (149457, "6c31ea7c4fec03f38269b44e28e60d976f09d6ecab69ce17549167b4713b3b21"),
    "dev27a/rows1.gz": (16535217, "961689e3306e0d9dc1c6da802d6b3335c40e49e969159e09d83e66d0c21d94dd"),
    "dev27a/receipt1": (35680, "5dbb5da5e94a9cf87e3cfd999c3db7752cc4b095c03b87c01334aacaaae26a4b"),
}


def getter():
    import boto3
    from botocore.config import Config
    endpoint = os.environ["AWS_ENDPOINT_URL_S3"]
    url = urlparse(endpoint)
    require(url.scheme == "https" and url.hostname and
            url.hostname.endswith(".r2.cloudflarestorage.com"), "check trusted R2 endpoint")
    client = boto3.Session(profile_name="r2-ocamo").client(
        "s3", endpoint_url=endpoint, region_name="auto",
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                      retries={"max_attempts": 3}))

    def get(name):
        size, digest = OBJECTS[name]
        item = client.get_object(Bucket="ocamo-research", Key=ROOT+name)
        with closing(item["Body"]) as stream:
            require(item["ContentLength"] == size, "object length " + name)
            data = stream.read()
        require(len(data) == size and sha256(data).hexdigest() == digest, "object hash " + name)
        return data
    return get


def close(a, b, tol=1e-7):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0, atol=tol), "replay mismatch")


def se3(x):
    x = np.asarray(x, dtype=float)
    require(x.shape[-2:] == (4, 4) and np.isfinite(x).all(), "bad transform")
    a = x[..., :3, :3]
    require(np.max(abs(x[..., 3, :]-[0, 0, 0, 1])) <= 1e-6 and
            np.max(abs(a.swapaxes(-1, -2) @ a-np.eye(3))) <= 1e-6 and
            np.max(abs(np.linalg.det(a)-1)) <= 1e-6, "bad SE(3)")
    return x


def log(a):
    return R.from_matrix(a.reshape(-1, 3, 3)).as_rotvec(degrees=True).reshape(a.shape[:-2]+(3,))


def norm(a):
    return np.linalg.norm(a, axis=-1)


def decode(xs, g, row, mode):
    require(len(xs) == len({x["token"] for x in xs}) == 40, "frame count")
    require(all(x["status"] == "OK" and len(x["steps"]) == 3 and
                (x["camera"], x["arm"], x["crop"]) == (row["view"], row["arm"], row["crop"])
                for x in xs), "frame configuration")
    before = se3([x["before"] for x in xs])
    after = se3([x["after"] for x in xs])
    steps = se3([[t[2] for t in x["steps"]] for x in xs])
    delta = se3([[t[1] for t in x["steps"]] for x in xs])
    path = np.concatenate((before[:, None], steps), axis=1)
    close(before[1:], after[:-1])
    close(steps[:, -1], after)
    close(delta @ path[:, :-1], steps)
    # Both streams already contain physical poses. Camera-local left updates.
    g = se3(g)
    E = path[..., :3, :3] @ g[:3, :3].T
    camera = -(after[:, :3, :3].swapaxes(-1, -2) @ after[:, :3, 3:])[..., 0]
    drift = norm(camera + g[:3, :3].T @ g[:3, 3])
    if row["arm"] == "3D":
        require(drift.max() <= 2e-6, "locked optical center")
    err = norm(log(E))
    close(err[0, 0], row["initial"], 1e-5)
    close(err[:, -1], row[mode]["frame_deg"], 1e-5)
    close(err[0, 1:], row[mode]["step_deg"], 1e-5)
    return E, log(delta[..., :3, :3]), drift


def read_panel(get, scores):
    rows = parse(get("basis31a/paired.json"))
    traces, checks = {}, {}
    keys = None
    for mode in ("original", "virtual"):
        stream = gzip.GzipFile(fileobj=io.BytesIO(get("basis31a/"+mode+".gz")))
        groups = {}
        with stream:
            for line in stream:
                key, x = json.loads(line)
                groups.setdefault(key, []).append(x)
        if keys is None:
            keys = list(groups)
        require(list(groups) == keys and len(keys) == 48, "paired order")
        states, updates, drift = [], [], []
        for k, row in zip(keys, rows):
            truth = scores[row["scene"]-1][k]
            require(truth["cohort"] == "T565" and truth["camera"] == row["view"]
                    and all(row[t] == truth[t] for t in ("arm", "crop")), "score join")
            xs = groups[k]
            seq = [(x["token"], x["sample_hash"]) for x in xs]
            if mode == "original":
                checks[k] = seq
            else:
                require(all(u[0] == v[0] for u, v in zip(seq, checks[k])) and
                        seq[0] == checks[k][0] and
                        sum(u != v for u, v in zip(seq, checks[k])) == row["virtual_hash_changes"],
                        "paired samples")
            e, u, offset = decode(xs, truth["true"], row, mode)
            states.append(e)
            updates.append(u)
            drift.append(offset)
        traces[mode] = np.stack(states), np.stack(updates), np.stack(drift)
        del groups
    orig, virt = traces["original"][0], traces["virtual"][0]
    close(orig[:, 0, 0], virt[:, 0, 0])
    front = [r["view"] == VIEWS[0] for r in rows]
    close(orig[front], virt[front], 1e-6)
    return rows, traces


def cos(a, b):
    p = norm(a)*norm(b)
    return float(a @ b / p) if p > 1e-10 else None


def center(a):
    return R.from_matrix(a.reshape(-1, 3, 3)).mean().as_matrix()


def describe(a):
    e = log(a)
    m = e.reshape(-1, 3).mean(axis=0)
    scale = float(norm(e).mean())
    return dict(center_deg=log(center(a)).tolist(), mean_deg=scale,
                coherence=float(norm(m)/scale) if scale > 1e-8 else None,
                centered_mean_deg=float(norm(log(center(a).T @ a)).mean()))


def evaluate(a):
    angles = norm(log(a))
    return dict(mean_deg=float(angles.mean()), median_deg=float(np.median(angles)),
                hits=int((angles <= 1).sum()), frames=angles.size,
                stable=int((angles[:, -5:].max(axis=1) <= 1).sum()), tracks=len(a))


def transfer(train, held):
    # Exact constant LEFT compensation. The generated recurrent path stays frozen.
    corrected = center(train).T @ held
    result = dict(before=evaluate(held), after=evaluate(corrected))
    result["mean_gain_deg"] = result["before"]["mean_deg"]-result["after"]["mean_deg"]
    result["tracks_improved"] = int((norm(log(corrected)).mean(axis=1)
                                    < norm(log(held)).mean(axis=1)-1e-6).sum())
    return result


def step_stats(e, u):
    # e is pre/post residual vector, c=-e the correct left rotation.
    stats = []
    for j in range(3):
        c = -e[..., j, :].reshape(-1, 3)
        d = u[..., j, :].reshape(-1, 3)
        pre, post = norm(c), norm(e[..., j+1, :]).ravel()
        valid = pre >= .1
        hit = pre <= 1
        gain = (c[valid]*d[valid]).sum(axis=-1)/(pre[valid]**2)
        stats.append(dict(n=len(pre), pre_deg=float(pre.mean()), post_deg=float(post.mean()),
                          mean_step_deg=d.mean(axis=0).tolist(),
                          mean_step_inside_deg=d[hit].mean(axis=0).tolist() if hit.any() else None,
                          improved=int((post < pre-1e-6).sum()),
                          worsened=int((post > pre+1e-6).sum()),
                          entered=int((~hit & (post <= 1)).sum()),
                          lost=int((hit & (post > 1)).sum()), inside_before=int(hit.sum()),
                          gain_n=int(valid.sum()), opposed=int((gain < 0).sum()),
                          gain_median=float(np.median(gain)) if len(gain) else None,
                          beyond_target=int((gain > 1).sum()),
                          orthogonal_median_deg=float(np.median(norm(d[valid]-gain[:, None]*c[valid])))
                          if len(gain) else None))
    return stats


def analyze_panel(rows, E, U, drift):
    out = {}
    for view in VIEWS:
        result = {}
        for setting in (None, *CONFIGS):
            panels = []
            for s in (1, 2):
                ids = [r["index"] for r in rows if r["view"] == view and r["scene"] == s
                       and (setting is None or (r["arm"], r["crop"]) == setting)]
                require(len(ids) == (4 if setting is None else 1), "group size")
                panels.append((E[ids], U[ids], drift[ids]))
            late = [p[0][:, 20:, -1] for p in panels]
            b = [log(center(a)) for a in late]
            group = dict(late_center_cos=cos(*b), scenes=[])
            for i, (path, updates, offsets) in enumerate(panels):
                e = log(path)
                tail = path[:, -5:, -1]
                dist = norm(log(tail[:, :, None] @ tail[:, None].swapaxes(-1, -2)))
                full = path[:, :, -1]
                group["scenes"].append(dict(
                    scene=i+1, late=describe(late[i]),
                    center_error_median_m=float(np.median(offsets)),
                    center_error_max_m=float(offsets.max()),
                    initial_center_cos=cos(e[0, 0, 0], b[i]),
                    first_frame=step_stats(e[:, :1], updates[:, :1]),
                    all_steps=step_stats(e, updates),
                    late_steps=step_stats(e[:, 20:], updates[:, 20:]),
                    tail_diameter_gt2=int((dist.max(axis=(1, 2)) > 2+1e-8).sum()),
                    other_scene_on_all=transfer(late[1-i], full),
                    other_scene_on_late=transfer(late[1-i], late[i]),
                    own_first20_on_late=transfer(full[:, :20], late[i])))
            result["pooled" if setting is None else "_".join(setting)] = group
        out[view] = result
    return out


def response(c, u):
    """Descriptive affine fit, one prediction per condition, never pooled over arms."""
    c, u = np.asarray(c), np.asarray(u)
    A = np.column_stack([np.ones(len(c)), c])
    beta, _, rank, sv = np.linalg.lstsq(A, u, rcond=None)
    out = dict(n=len(c), rank=int(rank), singular_values=sv.tolist())
    if rank == 4:
        out.update(intercept_deg=beta[0].tolist(), gain=beta[1:].T.tolist(),
                   condition=float(sv[0]/sv[-1]),
                   rmse_deg=float(np.sqrt(np.mean(norm(A @ beta-u)**2))))
    return out


def pressure(get, score, j):
    # Original batch-96 pressure run. Never combine with virtual scalar results.
    rec = json.loads(get("dev27a/receipt%d" % j))
    name = "dev27a/rows%d.gz" % j
    require(rec["output_sha256"] == OBJECTS[name][1] and rec["reopened"]
            and set(rec["trajectories"]) == set(score) and rec["frames"] == 40, "receipt")
    hashes = {k: sha256() for k in score}
    first = {}
    n = 0
    seen = set()
    with gzip.GzipFile(fileobj=io.BytesIO(get(name))) as stream:
        for line in stream:
            if line.startswith(b"{"):
                require(json.loads(line)["i"] == n and (n == 0 or seen == set(score)), "frame")
                n += 1
                seen.clear()
                continue
            k, x = json.loads(line)
            require(n > 0 and k not in seen, "duplicate")
            seen.add(k)
            hashes[k].update(line)
            if n == 1:
                first[k] = x
    require(n == 40 and seen == set(score) and len(first) == 264 and
            {k: h.hexdigest() for k, h in hashes.items()} == rec["trajectories"], "line receipts")
    result = {}
    for v in VIEWS:
        cs, us, clean, skipped = [], [], None, 0
        subset = [k for k, t in score.items() if t["camera"] == v and
                  t["arm"] == "3D" and t["crop"] == "initial"]
        require(len({score[k]["condition"] for k in subset}) == len(subset) == 11, "conditions")
        for k in subset:
            y, x = score[k], first[k]
            require(y["cohort"] == "T565" and all(y[a] == x[a] for a in ("camera", "arm", "crop")),
                    "historical sample")
            if x["status"] != "OK":
                skipped += 1
                continue
            before, G = se3(x["before"]), se3(y["true"])
            D, Z = [se3(m) for m in x["steps"][0][1:]]
            close(D @ before, Z)
            c = -log(before[:3, :3] @ G[:3, :3].T)
            u = log(D[:3, :3])
            if y["condition"] == "clean":
                close(c, np.zeros(3), 1e-5)
                clean = u
            else:
                cs.append(c)
                us.append(u)
        result[v] = dict(skipped=skipped, clean_increment_deg=None if clean is None else clean.tolist(),
                         clean_norm_deg=None if clean is None else float(norm(clean)),
                         noisy_fit=response(cs, us) if cs else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--r2", action="store_true", help="paired scalar traces and their score files")
    task.add_argument("--legacy", action="store_true", help="separate historical batch diagnostic")
    args = parser.parse_args()
    get = getter()
    scores = [json.loads(get("pack-27a/score%d" % i)) for i in range(2)]
    require(all(len(s) == 264 and all(t["cohort"] == "T565" for t in s.values()) for s in scores)
            and not (set(scores[0]) & set(scores[1])), "development scope")
    if args.legacy:
        result = dict(mode="original_batch_pressure_only",
                      scenes=[pressure(get, s, i) for i, s in enumerate(scores)])
    else:
        rows, traces = read_panel(get, scores)
        result = dict(mode="basis31a", frame_ends=3840, step_outputs=11520,
                      angle_checks=summarize(rows), panels={})
        for mode, trace in traces.items():
            result["panels"][mode] = analyze_panel(rows, *trace)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
