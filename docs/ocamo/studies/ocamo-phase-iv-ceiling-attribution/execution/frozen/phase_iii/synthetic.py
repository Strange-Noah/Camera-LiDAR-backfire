"""Generate reproducible signed-response tasks with exact feasible truth."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .geometry import response_matrix
from .teacher import Domain, binary_truth, max_margin, mirror


def suite(seed=20261127):
    rng = np.random.default_rng(seed)
    splits = {"train": 256, "validation": 64, "unseen-combinations": 24}
    for split, count in splits.items():
        for index in range(count):
            n = 12 if index % 2 == 0 else 16
            j = (1, 3, 39)[index % 3]
            odd = rng.normal(0, 1, (n, j))
            even = rng.normal(.1, .8, (n, j))
            mechanism = (index // 3) % 6
            if mechanism == 0:
                odd[0], odd[1] = 10, -10
                even[:2] = 10
            elif mechanism == 1:
                even[:2] = -.7
                even[0, ::2] = 3
                even[1, 1::2] = 3
            elif mechanism == 2:
                odd[:, 1::2], even[:, 1::2] = odd[:, :1], even[:, :1]
            elif mechanism == 3:
                odd[0] = 4
                even[0] = 7
                odd[1:3] = (-1.5 if split != "unseen-combinations" else 3.)
            elif mechanism == 4:
                odd[n // 3:], even[n // 3:] = 0, 0
            else:
                odd[0], even[0] = 1, 2
                odd[1:] *= -1 if split == "unseen-combinations" else 1
            p, b = response_matrix(odd, even, np.ones(j), np.ones(j), np.ones(j))
            order = rng.permutation(n)
            yield split, index, mechanism, p[:, order], b[:, order], order


def benchmark(destination):
    summary = {}
    with destination.open("wb") as target, gzip.GzipFile(fileobj=target, mode="wb", mtime=0) as out:
        for split, index, mechanism, p, b, order in suite():
            domain = Domain(np.zeros(b.shape[1], dtype=bool))
            continuous, certificate = max_margin(b, domain)
            if certificate["status"] != "ACCEPTED":
                raise ArithmeticError(f"synthetic LP did not certify {split}/{index}")
            discrete, truth = binary_truth(b)
            _, permuted = binary_truth(b[:, ::-1])
            if not np.isclose(truth, permuted, rtol=0, atol=1e-12):
                raise ArithmeticError("synthetic permutation changed exact optimum")
            approximations = {str(steps): {str(eta): mirror(b, domain, steps, eta)[1]
                                           for eta in (.1, 1., 10.)} for steps in (16, 64)}
            row = dict(split=split, index=index, mechanism=mechanism, order=order.tolist(),
                       p=p.tolist(), b=b.tolist(), exact_discrete=truth, discrete_weight=discrete.tolist(),
                       continuous_weight=continuous.tolist(), exact_lp=certificate, approximations=approximations)
            out.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode())
            summary.setdefault(split, []).append(certificate["lower"] - truth)
    return {k: dict(cases=len(v), mean_relaxation_gap=float(np.mean(v)),
                    max_relaxation_gap=float(max(v))) for k, v in summary.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.destination), indent=2))
