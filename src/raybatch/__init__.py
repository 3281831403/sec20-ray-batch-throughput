"""Ray batch size table.

A ray packet is described by a profile vector and answered with a batch-size
tier.  Calibration on the wider, five/six-coordinate profiles showed two
failure modes of the original one-row-per-sample nearest-neighbour table:

* most profile coordinates are noise.  A distance that averages every
  coordinate is led astray by that noise, and the table grows with both the
  sample count and the coordinate count;
* the tier surface itself is a smooth plane of the two informative
  coordinates (the most and second-most correlated with the tier).

The model therefore keeps the two most correlated coordinates, fits an
ordinary least-squares plane to the calibration tiers and ships only the
fixed-point plane coefficients.  Queries are scored by the plane and rounded
to the nearest tier, which matches the integer tier construction.  The blob
is a few dozen bytes regardless of how many samples or coordinates were used
to fit it, and fitting/serialisation are deterministic.
"""

import struct

_MAGIC = b"RY2"
_LEVELS = 5
_KEEP = 2      # number of informative coordinates retained
_SCALE = 1000  # fixed-point scale for the shipped coefficients


def _pearson(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = vx = vy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        cov += dx * dy
        vx += dx * dx
        vy += dy * dy
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    return cov / (vx * vy) ** 0.5


def _select(samples, dim):
    """Indices of the most tier-relevant coordinates, most relevant first."""
    ys = [float(item["y"]) for item in samples]
    ranked = sorted(
        range(dim),
        key=lambda j: (
            -abs(_pearson([item["x"][j] for item in samples], ys)),
            j,
        ),
    )
    return tuple(ranked[: min(_KEEP, dim)])


def _ols(columns, ys):
    """Least-squares coefficients for ``y = w . x + b`` (b returned last)."""
    p = len(columns) + 1
    matrix = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for row, y in zip(zip(*columns), ys):
        augmented = list(row) + [1.0]
        for i in range(p):
            rhs[i] += augmented[i] * y
            for j in range(p):
                matrix[i][j] += augmented[i] * augmented[j]
    # Gaussian elimination with partial pivoting; at most a 3x3 system here.
    for i in range(p):
        pivot = max(range(i, p), key=lambda r: abs(matrix[r][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        rhs[i], rhs[pivot] = rhs[pivot], rhs[i]
        denom = matrix[i][i]
        if abs(denom) < 1e-12:
            continue
        for r in range(p):
            if r == i:
                continue
            factor = matrix[r][i] / denom
            rhs[r] -= factor * rhs[i]
            for c in range(i, p):
                matrix[r][c] -= factor * matrix[i][c]
    return [
        rhs[i] / matrix[i][i] if abs(matrix[i][i]) > 1e-12 else 0.0
        for i in range(p)
    ]


def _clip(level):
    if level < 0:
        return 0
    if level > _LEVELS - 1:
        return _LEVELS - 1
    return level


def fit(samples):
    if not samples:
        return {"dim": 0, "keep": (), "weights": ()}
    dim = len(samples[0]["x"])
    keep = _select(samples, dim)
    columns = [[item["x"][j] for item in samples] for j in keep]
    ys = [float(item["y"]) for item in samples]
    weights = tuple(_ols(columns, ys))
    return {"dim": dim, "keep": keep, "weights": weights}


def score(model, queries):
    keep = model["keep"]
    weights = model["weights"]
    if not keep:
        return [0 for _ in queries]
    out = []
    for vector in queries:
        value = weights[-1]
        for i, j in enumerate(keep):
            value += weights[i] * vector[j]
        out.append(_clip(int(round(value))))
    return out


def serialize(model):
    keep = model["keep"]
    head = _MAGIC + struct.pack(">BB", model["dim"], len(keep))
    body = [bytes(keep)]
    for value in model["weights"]:
        body.append(struct.pack(">h", int(round(value * _SCALE))))
    return head + b"".join(body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported table format")
    dim, kept = struct.unpack(">BB", data[3:5])
    keep = tuple(data[5:5 + kept])
    if not keep:
        return {"dim": dim, "keep": (), "weights": ()}
    offset = 5 + kept
    raw = struct.unpack(">" + "h" * (kept + 1),
                       data[offset:offset + 2 * (kept + 1)])
    weights = tuple(value / _SCALE for value in raw)
    return {"dim": dim, "keep": keep, "weights": weights}
