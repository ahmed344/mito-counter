"""Joint log posterior and analytic score for the CPU NUTS sampler.

The four population effects have a normal prior on the link scale and are
integrated out exactly. The first 12 parameters are rat-by-muscle predictors
ordered WT1 EOM, WT1 TA, ..., DMD3 TA. We reconstruct the four effects from
their conditional Gaussian distribution for every retained draw.

The compact layout keeps the callback independent of external model state.
Header rows contain settings, per-cell log scale prior centres, and paired
rat centres. Each observation row holds sufficient statistics for a group of
profiles or fields. No observations are resampled or dropped here.
"""
import math
import numpy as np
from numba import carray, cfunc, njit, types

# All groups use the same ordering of cells and of random effects.
LOGNORMAL, BETA, SKEW = 0, 1, 2
START = 5


@njit(cache=True)
def digamma(x):
    """Positive arguments only. Recurrence, then the asymptotic expansion."""
    r = 0.
    while x < 10:
        r -= 1 / x
        x += 1.
    v = 1 / (x*x)
    return r + math.log(x) - 0.5/x - v*(1/12 - v*(1/120 - v*(1/252 - v*(1/240 - v/132))))


@njit(cache=True, error_model='numpy')
def paired_prior(q, grad, data):
    # For each of u=(EOM+TA)/2 and u=TA-EOM, the 6 observations split
    # orthogonally into 4 within-genotype residuals, a grand mean and a
    # DMD-WT difference. In particular a random slope is NOT a second rat.
    lp = 0.
    for k in range(2):
        mu, a_sd, d_sd, log_sd_centre = data[3+k, :4]
        log_sd = q[12+k]
        v = math.exp(2*log_sd)
        a = 0.
        d = 0.
        for r in range(6):
            e, t = q[2*r], q[2*r+1]
            u = (t+e)/2 if k == 0 else t-e
            a += u/6
            d += (1 if r >= 3 else -1)*u/3
        va, vd = a_sd*a_sd + v/6, d_sd*d_sd + 2*v/3
        za, zd = (a-mu)/va, d/vd
        z = (log_sd-log_sd_centre)/0.8
        lp -= 0.5*(math.log(va)+math.log(vd)+(a-mu)*za+d*zd+z*z) + 4*log_sd
        ss = 0.
        for r in range(6):
            e, t = q[2*r], q[2*r+1]
            u = (t+e)/2 if k == 0 else t-e
            sign = 1 if r >= 3 else -1
            residual = u-a-sign*d/2
            ss += residual*residual
            g = -residual/v - za/6 - sign*zd/3
            grad[2*r] += 0.5*g if k == 0 else -g
            grad[2*r+1] += 0.5*g if k == 0 else g
        lp -= 0.5*ss/v
        grad[12+k] = (ss/v - 4 - z/0.8 + (za*za-1/va)*v/6
                      + (zd*zd-1/vd)*2*v/3)
    return lp


@njit(cache=True, error_model='numpy')
def score(q, data, grad):
    """Compute logp up to constants, filling the exact gradient in-place."""
    for i in range(len(q)):
        grad[i] = 0.
        if not math.isfinite(q[i]) or abs(q[i]) > 1e5:
            return -math.inf
    family = int(data[0, 1])
    profile = data[0, 2] == 1
    for i in range(12, min(len(q), 26 if family == SKEW else 22 if profile else 18)):
        if abs(q[i]) > 100:
            return -math.inf
    lp = paired_prior(q, grad, data)
    for c in range(4):
        # q[14:18] are log residual SDs (log concentrations for beta).
        # q[18:22] are log field SDs for profiles, log(nu-2) for skew-t.
        width = 1.6 if family == BETA else 1.
        z = (q[14+c]-data[1,c])/width
        lp -= z*z/2
        grad[14+c] = -z/width
        if profile:
            z = (q[18+c]-data[2,c])/0.9
            lp -= z*z/2
            grad[18+c] = -z/0.9
    if family == LOGNORMAL:
        # Exact marginal over the image random effects on log y. Compress
        # images that have the same rat-muscle and number of observations.
        for i in range(START, len(data)):
            h, c = int(data[i,0]), int(data[i,1])
            n, m, ybar, between, within = data[i,2:7]
            v = math.exp(2*q[14+c])
            w = math.exp(2*q[18+c]) if profile else 0.
            f = v/n + w
            r = ybar - q[h] + (v+w)/2
            ss = between + m*r*r
            lp -= 0.5*(m*math.log(f) + ss/f + m*(n-1)*math.log(v) + within/v)
            g = m*r/f
            grad[h] += g
            dv = (ss/f - m)/f
            grad[14+c] += v*(dv/n-g) + within/v - m*(n-1)
            if profile:
                grad[18+c] += w*(dv-g)
    elif family == BETA:
        for i in range(START, len(data)):
            h, c = int(data[i,0]), int(data[i,1])
            n, logs, log1ms = data[i,2:5]
            j = 22+i-START if profile else h
            # Non-centred image effects avoid a funnel near zero field SD.
            shift = math.exp(q[18+c])*q[j] if profile else 0.
            eta = q[h]+shift
            if abs(eta) > 100:
                return -math.inf
            if profile:
                lp -= q[j]*q[j]/2
            kappa = math.exp(q[14+c])
            a = kappa/(1+math.exp(-eta))
            b = kappa/(1+math.exp(eta))
            lp += n*(math.lgamma(kappa)-math.lgamma(a)-math.lgamma(b)) + a*logs+b*log1ms
            ga = logs-n*digamma(a)
            gb = log1ms-n*digamma(b)
            deta = (ga-gb)*a*b/kappa
            grad[h] += deta
            if profile:
                grad[j] = deta*math.exp(q[18+c])-q[j]
                grad[18+c] += deta*shift
            grad[14+c] += n*kappa*digamma(kappa) + ga*a + gb*b
    else:
        # Jones-Faddy skew Student t, with the original shapes and priors.
        pos = START
        for c in range(4):
            extra = math.exp(q[18+c])
            alpha = q[22+c]
            nu = extra+2
            p = 1/(1+math.exp(-alpha))
            a, b = 1+nu*p, 1+nu*(1-p)
            n = nu+2
            scale = math.exp(q[14+c])
            lp += q[18+c]-extra/10-alpha*alpha/18
            norm = (math.lgamma(n)-math.lgamma(a)-math.lgamma(b)
                    -(n-1)*math.log(2.)-math.log(n)/2-q[14+c])
            common = digamma(n)-math.log(2.)-0.5/n
            da0, db0 = common-digamma(a), common-digamma(b)
            ga, gb = 0., 0.
            while pos < len(data) and int(data[pos,1]) == c:
                h = int(data[pos,0])
                z = (data[pos,2]-q[h])/scale
                den = math.sqrt(n+z*z)
                u = z/den
                if abs(u) >= 1:
                    return -math.inf
                l1, l2 = math.log1p(u), math.log1p(-u)
                lp += norm + (a+0.5)*l1 + (b+0.5)*l2
                dz = (a-b-(n+1)*u)/den
                grad[h] -= dz/scale
                grad[14+c] -= 1+z*dz
                gn = -dz*z/(2*n)
                ga += l1+da0+gn
                gb += l2+db0+gn
                pos += 1
            grad[18+c] = 1-extra/10+extra*(p*ga+(1-p)*gb)
            grad[22+c] = -alpha/9+nu*p*(1-p)*(ga-gb)
    return lp


# nutpie 0.16.8 compiled callback ABI. The immutable (rows,8) buffer belongs
# to the model throughout sampling. Only unconstrained coordinates are saved.
ptr = types.CPointer(types.float64)
@cfunc(types.int64(types.uint64, ptr, ptr, ptr, types.voidptr), cache=True)
def logp_fn(dim, point, g, val, raw):
    n = int(carray(raw, (1,), dtype=np.float64)[0])
    data = carray(raw, (n,8), dtype=np.float64)
    grad = carray(g, (dim,))
    p = score(carray(point, (dim,)), data, grad)
    val[0] = p
    if not math.isfinite(p):
        return 4
    for i in range(dim):
        if not math.isfinite(grad[i]):
            return 3
    return 0


@cfunc(types.int64(types.uint64, types.uint64, ptr, ptr, types.voidptr), cache=True)
def expand_fn(dim, size, point, out, raw):
    if dim != size:
        return -1
    for i in range(dim):
        out[i] = point[i]
    return 0
