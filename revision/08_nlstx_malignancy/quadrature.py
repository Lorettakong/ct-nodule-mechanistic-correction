from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, ndtri, roots_hermitenorm
SIGMA=.2
PRIOR=.5
TARGETS=['log_mean','log_mean_volume','log_lower','log_upper']

@lru_cache(maxsize=None)
def grid(n):
    x, w=roots_hermitenorm(n)
    alpha=(.2*np.exp(PRIOR*x))[:,None]
    beta=(.05*np.exp(PRIOR*x))[None,:]
    e=np.exp(-beta)
    y0v1=1/(4+1/SIGMA**2)
    v1=SIGMA**2+e**2*y0v1
    y0v2=1/(1/y0v1+e**2/SIGMA**2)
    latent_var=e**4*y0v2
    with np.errstate(divide='ignore'):
        logw=np.log(w)
    return e, y0v1, v1, latent_var, -alpha*np.expm1(-beta)/beta, -alpha*np.expm1(-2*beta)/beta, logw[:,None]+logw[None,:]

def quadrature(obs, n):
    e, y0v1, v1, latent_var, increment1, increment2, logw=grid(n)
    innov=obs[1]-e*obs[0]-increment1
    logpost=logw-.5*(innov**2/v1+np.log(v1))
    logpost-=logsumexp(logpost)
    w=np.exp(logpost)
    mu=e**2*(obs[0]+y0v1*e/v1*innov)+increment2
    sd=np.sqrt(latent_var+SIGMA**2)
    endpoints=[]
    for p in [.025,.975]:
        q=mu+ndtri(p)*sd
        endpoints.append(brentq(lambda u:np.sum(w*ndtr((u-mu)/sd))-p,q.min(),q.max()))
    return np.array([np.sum(w*mu),logsumexp(logpost+mu+.5*latent_var),*endpoints])

def grid_checked(obs):
    for n1,n2 in [(90,150),(240,320),(400,480)]:
        a,b=quadrature(obs,n1),quadrature(obs,n2)
        err=np.abs(a-b)
        if np.max(err)<=1e-5:
            return b,err,n2
    raise RuntimeError('A trajectory did not pass the locked quadrature tolerance')

