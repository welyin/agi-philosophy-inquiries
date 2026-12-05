"""Analytically average the square of a finite-packet flip over the time window."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
P0=0.75
DELTA=1e-4
T0=math.pi/5
W=0.005


def distribution(order):
    x,w=np.polynomial.legendre.leggauss(order)
    r=(x+1)/2
    radial=(w/2)*r*r*(1-r*r)**16
    angular=w/2
    prob=(radial[:,None]*angular).ravel()
    prob/=prob.sum()
    squared=(P0**2+2*P0*DELTA*r[:,None]*x[None,:]+(DELTA*r[:,None])**2).ravel()
    return squared,prob


def spectral(mass,rule):
    squared,prob=rule
    if mass==0:return 0.
    e=np.sqrt(squared+mass*mass)
    a=prob*mass/e
    def mean_cos(freq):
        return np.cos(T0*freq)*np.sinc(W*freq/math.pi)
    pair_kernel=(mean_cos(e[:,None]-e[None,:])-mean_cos(e[:,None]+e[None,:]))/2
    return float(np.einsum("i,ij,j->",a,pair_kernel,a))


def fit(rule):
    target=spectral(1.,rule)
    lo,hi=1.,1.5
    assert 2*spectral(lo,rule)/3<target<2*spectral(hi,rule)/3
    for _ in range(44):
        mid=(lo+hi)/2
        if 2*spectral(mid,rule)/3<target:lo=mid
        else:hi=mid
    return (lo+hi)/2


def run():
    rule=distribution(13)
    fine=distribution(17)
    mu=fit(rule)
    p=json.loads((HERE/"../../archive_2787_2802/2795/results.json").read_text(encoding="utf-8"))["cases"][0]["flag"]
    z=1-2*p
    b=np.ones(3)/math.sqrt(3)
    Q=np.eye(3)-np.outer(b,b)
    errors=[]
    rows=[]
    for v in [1.,.5]:
        nu,lepton,bad=[spectral(x,fine) for x in [v,2*v,v*mu]]
        errors.extend(abs(spectral(x,rule)-spectral(x,fine)) for x in [v,2*v,v*mu])
        true=z*nu*np.eye(3)
        other=z*bad*Q
        same=np.max(abs(np.diag(true-other)))
        if v==1:assert same<1e-12
        assert abs(b@other@b)<3e-15
        assert b@true@b>.04
        rows.append(dict(v=v,K_nu=nu,K_e=lepton,material_weighted_min_eigen=z*nu,
                         impostor_single_flavour_difference=float(same),
                         dark_mode_contrast=float(b@(true-other)@b)))
    e=.003
    # g_jk reconstructed from the two coherent preparations, after subtracting
    # half each of the two diagonal receipts. Hermitian row-sum bound.
    bound=e*(1+4*math.sqrt(2))
    assert min(r["material_weighted_min_eigen"] for r in rows)>bound
    # Complex rather than purely real ledger checks the sign of the imaginary columns.
    trial=np.array([[.4,.1+.17j,-.08j],[.1-.17j,.5,.04+.03j],[.08j,.04-.03j,.45]])
    eye=np.eye(3,dtype=complex)
    diag=np.diag(trial).real
    recon=np.diag(diag).astype(complex)
    for j in range(3):
        for k in range(j+1,3):
            re=(eye[j]+eye[k])/math.sqrt(2)
            im=(eye[j]+1j*eye[k])/math.sqrt(2)
            half=(diag[j]+diag[k])/2
            recon[j,k]=(np.vdot(re,trial@re).real-half)-1j*(np.vdot(im,trial@im).real-half)
            recon[k,j]=recon[j,k].conj()
    assert np.max(abs(recon-trial))<2e-15 and max(errors)<2e-12
    return dict(fitted_mass=mu,finite_time_formula="analytic sinc-product time average",
                maximum_order_check_error=float(max(errors)),weighted_gram_error_bound=bound,
                bare_gram_error_bound=bound/z,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true");parser.add_argument("--check",action="store_true")
    flags=parser.parse_args();res=run(); path=HERE/"independent_results.json"
    if flags.write:path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    if flags.check:
        old=json.loads(path.read_text(encoding="utf-8"))
        for k in res.keys()-{"rows","finite_time_formula"}:np.testing.assert_allclose(res[k],old[k],atol=1e-13)
        for a,b in zip(res["rows"],old["rows"]):
            for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-13)
    print("2816 independent check",res["fitted_mass"],res["weighted_gram_error_bound"])
