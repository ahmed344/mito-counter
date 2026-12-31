"""Four-condition paired profile and field likelihoods. Numba analytic NUTS callback."""

import math

import numpy as np
from numba import carray, cfunc, njit, types

from dmd_1x.joint.density import digamma


# q[:24] rat-specific 4 latent locations. q24:28 log SDs. q28 log block sd, q29 log field sd if instance.
# header then per-coordinate normal prior rows, per-field rows, optional observations for mixtures.
@njit(cache=True, inline="always", error_model="numpy")
def intr(a, b):
    # probability and score numerators in a rounded bin
    u = math.exp(-0.5 * a * a) * 0.3989422804014327
    v = math.exp(-0.5 * b * b) * 0.3989422804014327
    if a > 0:
        p = 0.5 * (math.erfc(a * 0.7071067811865475) - math.erfc(b * 0.7071067811865475))
    else:
        p = 0.5 * (math.erfc(-b * 0.7071067811865475) - math.erfc(-a * 0.7071067811865475))
    return p, u - v, a * u - b * v


@njit(cache=True, error_model="numpy")
def score(q, d, g):
    g[:] = 0.0
    _n, kind, nf, pr, mu, scale, head, ng = d[0, :8]
    nf = int(nf)
    kind = int(kind)
    ip = int(pr)
    st = int(head)
    ng = int(ng)
    nh = 29 + ip
    ll = 0.0
    for i in range(len(q)):
        if abs(q[i]) > 50 or not math.isfinite(q[i]):
            return -math.inf
    # H transform, integrate the eight independent population means exactly
    for j in range(4):
        v = math.exp(2 * q[24 + j])
        l = 3 * (3 * scale) ** 2 + v
        gx = 0.0
        for h in range(2):
            mean = 0.0
            for r in range(3 * h, 3 * h + 3):
                for k in range(4):
                    mean += (q[4 * r + k] - mu) * d[1 + j, k] / 3.0
            ll -= 0.5 * (2 * math.log(v) + math.log(l) + 3 * mean**2 / l)
            gx += -2 - v / l + 3 * mean**2 * v / l**2
            for r in range(3 * h, 3 * h + 3):
                delta = -mean
                for k in range(4):
                    delta += (q[4 * r + k] - mu) * d[j + 1, k]
                ll -= 0.5 * delta * delta / v
                gx += delta * delta / v
                for k in range(4):
                    g[4 * r + k] -= d[j + 1, k] * (delta / v + mean / l)
        g[24 + j] = gx
    for i in range(24, st):
        diff = q[i] - d[5 + i, 0]
        prec = d[5 + i, 1]
        ll -= 0.5 * diff * diff * prec
        g[i] -= diff * prec
    for i in range(st, len(q)):
        ll -= 0.5 * q[i] ** 2
        g[i] = -q[i]
    bs = math.exp(q[28])
    fs = math.exp(q[29]) if ip else 0.0
    # 0 = logit mixture, 1 = rounded logit mixture, 2 = lognormal, 5 = NB2, 7 = gamma mixture
    for i in range(nf):
        t = 5 + st + i
        h = int(d[t, 0])
        c = int(d[t, 1])
        b = int(d[t, 2])
        nn = int(d[t, 3])
        eta = q[h] + bs * q[b]
        if ip:
            eta += fs * q[st + ng + i]
        if abs(eta) > 27.0:
            return -math.inf
        ia = nh + c
        sd = math.exp(q[ia])
        ge = 0.0
        if kind == 7:
            gap = math.exp(q[ia + 8])
            sd2 = sd + gap
            p = 1.0 / (1.0 + math.exp(-q[ia + 16]))
            dist = q[ia + 24]
            da = 0.0
            db = 0.0
            dp = 0.0
            dd = 0.0
            offset = int(d[t, 4])
            aa = 1.0 / (sd * sd)
            bb = 1.0 / (sd2 * sd2)
            if max(aa, bb) > 1e6 or abs(dist) > 20:
                return -math.inf
            ma = math.exp(-eta)
            mb = math.exp(-eta + dist)
            ca = aa * (math.log(aa) - eta) - math.lgamma(aa)
            cb = bb * (math.log(bb) - eta + dist) - math.lgamma(bb)
            ta = math.log(aa) + 1.0 - digamma(aa) - eta
            tb = math.log(bb) + 1.0 - digamma(bb) - eta + dist
            for o in range(offset, offset + nn):
                y = d[o, 0]
                ly = d[o, 1]
                ya = ma * y
                yb = mb * y
                pa = (1 - p) * math.exp(ca + aa * (ly - ya))
                pb = p * math.exp(cb + bb * (ly - yb))
                total = pa + pb
                if total < 1e-290:
                    return -math.inf
                ll += math.log(total)
                wa = pa / total
                wb = pb / total
                gt = wb * bb * (yb - 1)
                ge += wa * aa * (ya - 1) + gt
                dd -= gt
                da -= 2 * wa * aa * (ta + ly - ya)
                db -= 2 * wb * bb * (tb + ly - yb)
                dp += wb - p
            g[ia] += da + db * sd / sd2
            g[ia + 8] += db * gap / sd2
            g[ia + 16] += dp
            g[ia + 24] += dd
        elif kind <= 1:
            gap = math.exp(q[ia + 8])
            sd2 = sd + gap
            p = 1.0 / (1.0 + math.exp(-q[ia + 16]))
            dist = q[ia + 24]
            da = 0.0
            db = 0.0
            dp = 0.0
            dd = 0.0
            offset = int(d[t, 4])
            for o in range(offset, offset + nn):
                z = (d[o, 0] - eta) / sd
                zz = (d[o, 0] - eta + dist) / sd2
                if kind == 0:
                    pa = math.exp(-0.5 * z * z) / sd
                    pb = math.exp(-0.5 * zz * zz) / sd2
                    ga = pa * z
                    gb = pb * zz
                    ha = pa * (z * z - 1)
                    hb = pb * (zz * zz - 1)
                else:
                    pa, ga, ha = intr(z, (d[o, 1] - eta) / sd)
                    pb, gb, hb = intr(zz, (d[o, 1] - eta + dist) / sd2)
                total = (1 - p) * pa + p * pb
                if total < 1e-290:
                    return -math.inf
                ll += math.log(total)
                wa = (1 - p) / total
                wb = p / total
                gt = gb * wb / sd2
                ge += ga * wa / sd + gt
                dd -= gt
                da += wa * ha
                db += wb * hb
                dp += wb * pb - p
            g[ia] += da + db * sd / sd2
            g[ia + 8] += db * gap / sd2
            g[ia + 16] += dp
            g[ia + 24] += dd
        elif kind == 2:
            dif = d[t, 4] - eta
            quad = (d[t, 5] + nn * dif * dif) / sd**2
            ll -= nn * q[ia] + 0.5 * quad
            ge = nn * dif / sd**2
            g[ia] += quad - nn
        elif kind == 5:
            y = d[t, 4]
            m = math.exp(eta + d[t, 5])
            sm = sd + m
            ll += (
                math.lgamma(sd + y)
                - math.lgamma(sd)
                + sd * q[ia]
                + y * (eta + d[t, 5])
                - (y + sd) * math.log(sm)
            )
            ge = y - (y + sd) * m / sm
            g[ia] += sd * (digamma(sd + y) - digamma(sd) + q[ia] + 1 - math.log(sm) - (y + sd) / sm)
        g[h] += ge
        g[b] += ge * bs
        g[28] += ge * bs * q[b]
        if ip:
            ix = st + ng + i
            g[ix] += ge * fs
            g[29] += ge * fs * q[ix]
    return ll


ptr = types.CPointer(types.float64)


@cfunc(types.int64(types.uint64, ptr, ptr, ptr, types.voidptr), cache=True)
def logp_fn(dim, point, grad, val, raw):
    n = int(carray(raw, (1,), dtype=np.float64)[0])
    data = carray(raw, (n, 8), dtype=np.float64)
    g = carray(grad, (dim,))
    p = score(carray(point, (dim,)), data, g)
    val[0] = p
    if not math.isfinite(p):
        return 4
    for i in range(dim):
        if not math.isfinite(g[i]):
            return 3
    return 0
