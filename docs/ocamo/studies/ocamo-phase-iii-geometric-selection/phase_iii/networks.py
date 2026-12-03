"""Permutation-equivariant whole-frame models and constraint-preserving gradients."""
from math import ceil

import torch
from torch import nn


class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, score, valid, floor, temperature):
        score = score.double()
        if score.ndim != 1 or valid.shape != score.shape or len(score) == 0:
            raise ValueError("expected exactly one complete frame")
        if not 0 <= floor <= min(len(score), 4 * int(valid.sum())) or temperature < 0:
            raise ValueError("infeasible frame projection")

        def solve(values, mass):
            if mass == 0 or mass == 4 * len(values):
                constant = torch.full_like(values, 4. if mass else 0.)
                return constant, torch.zeros_like(values)
            # Subtract a mass-quantile score before solving. Threshold corrections near
            # zero stay representable even if the original scores have large offsets.
            pivot = values.kthvalue(len(values) - ceil(mass / 4) + 1).values
            values = values - pivot
            pad = 64 * temperature if temperature else 4.
            lo, hi = values.min() - pad, values.max() + pad
            threshold = (lo + hi) / 2
            for _ in range(100):
                adjusted = values - threshold
                out = 4 * torch.sigmoid(adjusted / temperature) if temperature else adjusted.clamp(0, 4)
                derivative = out * (1 - out / 4) / temperature if temperature else (
                    (out > 0) & (out < 4)).to(score.dtype)
                error = out.sum() - mass
                if abs(float(error)) <= 2e-13 * max(mass, 1):
                    return out, derivative
                if error > 0:
                    lo = threshold
                else:
                    hi = threshold
                slope = derivative.sum()
                proposal = threshold + error / slope if slope > 0 else hi
                threshold = proposal if lo < proposal < hi else (lo + hi) / 2
            # Newton can hug a bracket endpoint for a saturated sigmoid. Continue
            # on the same bracket by bisection, preserving the original mass and derivative.
            for _ in range(180):
                middle = lo + (hi - lo) / 2
                adjusted = values - middle
                out = 4 * torch.sigmoid(adjusted / temperature) if temperature else adjusted.clamp(0, 4)
                error = out.sum() - mass
                if abs(float(error)) <= 2e-13 * max(mass, 1):
                    derivative = (out * (1 - out / 4) / temperature if temperature else
                                  ((out > 0) & (out < 4)).to(score.dtype))
                    return out, derivative
                if middle == lo or middle == hi:
                    if abs(float(error)) <= 1e-8:
                        derivative = (out * (1 - out / 4) / temperature if temperature else
                                      ((out > 0) & (out < 4)).to(score.dtype))
                        return out, derivative
                    break
                if error > 0:
                    lo = middle
                else:
                    hi = middle
            raise ArithmeticError("frame projection did not converge")

        weights, derivative = solve(score, len(score))
        group_split = float(weights[valid].sum()) < floor - 1e-12
        if group_split:
            weights[valid], derivative[valid] = solve(score[valid], floor)
            weights[~valid], derivative[~valid] = solve(score[~valid], len(score) - floor)
        ctx.group_split = group_split
        ctx.save_for_backward(derivative, valid)
        return weights

    @staticmethod
    def backward(ctx, upstream):
        rate, valid = ctx.saved_tensors

        def projection(g, slope):
            return slope * (g - (g * slope).sum() / slope.sum().clamp_min(torch.finfo(slope.dtype).tiny))

        if not ctx.group_split:
            return projection(upstream, rate), None, None, None
        out = torch.empty_like(upstream)
        for mask in (valid, ~valid):
            out[mask] = projection(upstream[mask], rate[mask])
        return out, None, None, None


def weights(scores, valid=None, beta=0., temperature=0.):
    mask = torch.zeros_like(scores, dtype=torch.bool) if valid is None else valid
    if mask.dtype != torch.bool or not 0 <= beta <= 1:
        raise ValueError("invalid observable mass configuration")
    return Project.apply(scores, mask, beta * min(len(scores), 4 * int(mask.sum())), temperature)


def mlp(in_dim, widths):
    layers = []
    for i, width in enumerate(widths):
        layers.extend([nn.Linear(in_dim, width), *([nn.ReLU()] if i < len(widths) - 1 else [])])
        in_dim = width
    return nn.Sequential(*layers)


class DeepSets(nn.Module):
    def __init__(self, in_dim, architecture):
        super().__init__()
        sizes = {"N0": ((64, 32), (32,), 2), "N1-medium": ((128, 128, 64), (128, 64), 4),
                 "N1-large": ((256, 256, 128), (256, 128), 4)}
        encoding, decoding, parts = sizes[architecture]
        self.encoder = nn.Sequential(mlp(in_dim, encoding), nn.ReLU())
        self.decoder = mlp(parts * encoding[-1], (*decoding, 1))
        self.rich_context = parts == 4

    def forward(self, features):
        encoded = self.encoder(features)
        summary = [encoded.mean(0)]
        if self.rich_context:
            summary.extend((encoded.amax(0), torch.sqrt(encoded.var(0, unbiased=False) + 1e-12)))
        context = torch.cat(summary).expand(len(encoded), -1)
        return self.decoder(torch.cat((encoded, context), dim=1)).squeeze(-1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(128, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)
        self.ffn = mlp(128, (256, 128))

    def forward(self, query, source):
        result = self.attention(query[None], source[None], source[None], need_weights=False)[0][0]
        result = self.norm1(query + result)
        return self.norm2(result + self.ffn(result))


class InducedBlock(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(count, 128))
        nn.init.xavier_uniform_(self.inducing)
        self.induce = Attention()
        self.distribute = Attention()

    def forward(self, features):
        return self.distribute(features, self.induce(self.inducing, features))


class SetTransformer(nn.Module):
    def __init__(self, in_dim, tokens=32):
        super().__init__()
        self.encoder = nn.Linear(in_dim, 128)
        self.context = nn.Sequential(InducedBlock(tokens), InducedBlock(tokens))
        self.decoder = nn.Linear(128, 1)

    def forward(self, features):
        return self.decoder(self.context(self.encoder(features))).squeeze(-1)


class ResponsePredictor(nn.Module):
    def __init__(self, in_dim, responses=78):
        super().__init__()
        self.net = mlp(in_dim, (128, 128, responses))

    def forward(self, features):
        return self.net(features)


def response_loss(prediction, truth):
    error = (prediction - truth).square().mean(1)
    effective = truth.ne(0).any(1)
    return (error.mean() + error[effective].mean()) / 2 if effective.any() else error.mean()


def train_track(model, frames, optimizer, loss, projection_temperature=0., beta=0.):
    """One optimizer update after equal-weight gradients from independent T1 frames."""
    if len(frames) != 40:
        raise ValueError("formal update requires one complete frozen trajectory")
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for frame in frames:
        raw = model(frame["observed"])
        w = weights(raw, frame["observable_mask"], beta, projection_temperature)
        if loss == "R":
            value = (frame["p"] @ w - frame["teacher_q"]).square().mean()
        elif loss == "M":
            value = -(frame["b"] @ w).min()
        else:
            raise ValueError("direct objective is R or M")
        if not torch.isfinite(value):
            raise FloatingPointError("nonfinite training objective")
        (value / len(frames)).backward()
        losses.append(float(value.detach()))
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError("nonfinite full-track gradient")
    optimizer.step()
    return losses
