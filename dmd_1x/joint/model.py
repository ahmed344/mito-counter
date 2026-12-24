"""Data calibration, sufficient statistics and NUTS for the paired models."""
import math
import numpy as np
from scipy.special import logit

from . import inputs
from .density import LOGNORMAL, BETA, SKEW, START, expand_fn, logp_fn

VARIANTS = ('M2', 'M3a', 'M3b')
GROUP = np.arange(12)//6*2 + np.arange(12)%2


def design(job, variant):
    """Build the numeric data buffer. The same observations inform every variant."""
    frame = inputs.prepare(job)
    prof = job['level'] == 'instance'
    family = {'lognormal': LOGNORMAL, 'beta': BETA, 'skew_student_t': SKEW}[job['likelihood']]
    frame['h'] = 2*frame.rat + frame.cell%2
    # Rat summaries use each rat once, even when eligible image counts differ.
    y = frame.y.values
    by_rat = frame.groupby('h').y
    means = by_rat.mean().to_numpy()
    transform = [np.log, logit, np.asarray][family]
    rat = transform(means).reshape(6,2)
    centres = rat.mean(axis=0)
    s = np.sqrt(((rat-centres)**2).sum()/10)
    if not np.isfinite(s) or s <= 0 or len(rat) != 6:
        raise ValueError(f"No valid paired calibration for {job['id']}")
    # M2 independent N(0,(2s)^2) slopes for EOM and TA. In the average
    # and difference basis only the latter SD changes for M3a and M3b.
    dsd = {'M2': math.sqrt(8), 'M3a': 1/1.959963984540054,
           'M3b': 2/1.959963984540054}[variant]*s
    header = np.zeros((START,8))
    header[0, 1:3] = [family, int(prof)]
    header[3,:4] = [centres.mean(), 3*s, math.sqrt(2)*s, np.log(0.65*s)]
    header[4,:4] = [centres[1]-centres[0], 4*s, dsd, np.log(s)]
    initial = np.zeros(26 if family == SKEW else 22 if prof else 18)
    initial[:12] = rat.ravel()
    initial[12:14] = header[3:5,3]
    # Weak log-scale priors centred on common (genotype-blind) residual
    # scales. The four cells can have different dispersion parameters.
    z = transform(y)
    h = frame.h.values
    image, unique = frame.image.factorize()
    n = np.bincount(image)
    frame['i'] = image
    img_h = frame.groupby('i').h.first().values
    if np.any(img_h[image]!=h) or (not prof and n.max()!=1):
        raise ValueError("Nonunique image hierarchy")
    z_image = np.bincount(image,weights=z)/n
    z_rat = np.bincount(h,weights=z)/np.bincount(h)
    total = np.std(z-z_rat[h])
    width = max(np.std(z-z_image[image]), total/8) if prof else total
    if family == BETA:
        residual = y - (np.bincount(image,weights=y)/n)[image] if prof else y-means[h]
        k0 = max(2., np.mean(means*(1-means))/np.var(residual) - 1)
        header[1,:4] = np.log(k0)
    else:
        header[1,:4] = np.log(width)
    initial[14:18] = header[1,:4]
    if prof:
        iw = np.std(z_image-z_rat[img_h])
        header[2,:4] = np.log(max(total/10, iw*0.75))
        initial[18:22] = header[2,:4]
    if family == LOGNORMAL:
        # m fields with the same number n of profiles and same rat-muscle.
        # Between-field SSE and within-field SSE are orthogonal.
        initial[:12] = z_rat+0.5*total**2
        within = np.bincount(image, weights=(z-z_image[image])**2)
        keys, group = np.unique(np.stack([img_h,n],axis=1),axis=0,return_inverse=True)
        m = np.bincount(group)
        avg = np.bincount(group, weights=z_image)/m
        obs = np.zeros((len(m),8))
        obs[:,0] = keys[:,0]
        obs[:,1] = GROUP[keys[:,0]]
        obs[:,2:7] = np.stack((keys[:,1], m, avg,
            np.bincount(group,weights=(z_image-avg[group])**2),
            np.bincount(group,weights=within)),axis=1)
    elif family == BETA:
        idx = image if prof else h
        units = img_h if prof else np.arange(12)
        obs = np.zeros((len(units),8))
        obs[:,0] = units
        obs[:,1] = GROUP[units]
        obs[:,2:5] = np.stack((np.bincount(idx),np.bincount(idx,weights=np.log(y)),
                               np.bincount(idx,weights=np.log1p(-y))),axis=1)
        if prof:
            start = logit((np.bincount(image,weights=y)+3*means[img_h])/(n+3))
            initial = np.r_[initial, (start-initial[img_h])/np.exp(initial[18+GROUP[img_h]])]
    else:
        assert not prof
        initial[18:22] = np.log(8.)
        obs = np.zeros((len(y),8))
        obs[:,:3] = np.stack((h, GROUP[h], y),axis=1)
        assert np.all(np.diff(obs[:,1])>=0)
    header[0,0] = len(obs)+START
    data = np.vstack([header,obs])
    if not np.isfinite(data).all() or not np.isfinite(initial).all():
        raise ValueError(job['id'])
    info = dict(reference_sd=float(s), prior_sd=float(dsd), header=header.tolist(),
                n_images=len(n), n_obs=len(y), offset=inputs.offset(job['metric']),
                rat_summaries_link=rat.tolist())
    return data, initial, info, frame


def sample(job, data, initial, cores=4):
    """Use the pinned nutpie CPU NUTS engine with an analytic score."""
    import nutpie
    from nutpie.compile_pymc import CompiledPyMCModel
    if nutpie.__version__ != '0.16.8':
        raise RuntimeError("The compiled logp ABI requires nutpie 0.16.8")
    n = len(initial)
    # Jitter on a local scale, including for very small physical quantities.
    def start_point(seed):
        width = np.full(n,0.12)
        width[:12] = 0.25*np.exp(data[4,3])
        return initial + width*np.random.default_rng(seed).standard_normal(n)
    model = CompiledPyMCModel(dims={}, _n_dim=n, _coords={}, _shapes={'theta':(n,)},
        compiled_logp_func=logp_fn,compiled_expand_func=expand_fn,
        initial_point_func=start_point,shared_data={},user_data=data,n_expanded=n,
        shape_info=(['theta'],[slice(0,n)],[(n,)]),logp_func=None,expand_func=None)
    fit = nutpie.sample(model,chains=job['chains'],cores=cores,tune=job['tune'],
                         draws=job['draws'],target_accept=job['target_accept'],
                         seed=int(job['seed']),progress_bar=False,save_warmup=False)
    return fit.posterior.theta.values, fit.sample_stats
