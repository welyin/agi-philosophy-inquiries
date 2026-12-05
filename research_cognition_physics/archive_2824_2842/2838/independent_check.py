"""Independent active/spectator check using the first-order self-adjoint Nambu resolvent."""
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
def load(p):
    return json.loads((HERE/p).read_text(encoding="utf-8"))


def unitary(rng,n):
    q,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
    return q


def nambu(m,Q):
    n=len(m)
    zero=np.zeros_like(m)
    b=np.block([[zero,m.conj().T],[m,zero]])
    return np.linalg.inv(1j*Q*np.eye(2*n)-b)


def widened(masses,r,phase,hidden,Q,seed):
    rng=np.random.default_rng(seed)
    u=unitary(rng,3)
    v=unitary(rng,hidden)
    n=3+hidden
    m=np.diag(masses)
    mother=np.zeros((n,n),dtype=complex)
    mother[:3,:3]=np.exp(1j*phase)*r*m
    mother[3:6,3:6]=-np.exp(-1j*phase)*r*m
    mother[:3,3:6]=mother[3:6,:3]=np.sqrt(1-r*r)*m
    if hidden>3:
        mother[6:,6:]=np.diag(np.linspace(.081,.4,hidden-3))
    mix=np.zeros_like(mother)
    mix[:3,:3],mix[3:,3:]=u,v
    mother=mix.conj()@mother@mix.conj().T
    m0=u.conj()@m@u.conj().T
    g=nambu(mother,Q)
    old=nambu(m0,Q)
    active=np.r_[0:3,n:n+3]
    spec=np.setdiff1d(np.arange(2*n),active)
    aa=g[np.ix_(active,active)]
    sa=g[np.ix_(spec,active)]
    ab=g[np.ix_(active,spec)]
    minus_im=-(aa-aa.conj().T)/(2j)
    left=minus_im-Q*aa.conj().T@aa
    right=minus_im-Q*aa@aa.conj().T
    assert np.linalg.norm(left-Q*sa.conj().T@sa)<1e-10
    assert np.linalg.norm(right-Q*ab@ab.conj().T)<1e-10
    assert np.linalg.norm(aa[:3,:3]-old[:3,:3])<1e-10
    assert np.linalg.norm(aa[:3,3:]-r*np.exp(-1j*phase)*old[:3,3:])<1e-10
    dnorm=np.linalg.norm(mother[:3,3:],2)
    mmax=max(masses)
    lower=mmax-np.sqrt(max(0,mmax**2-dnorm**2))
    # All choices of common phase are bounded by the reverse triangle inequality.
    assert abs(lower-(1-r)*mmax)<1e-12
    assert abs(np.linalg.norm(mother[:3,:3]-np.exp(1j*phase)*m0,2)-lower)<1e-12
    assert np.linalg.eigvalsh(left)[0]>1e-5
    # Independent compression of a closed modulus with no transfer saturates the identity.
    assert np.linalg.norm(-(old-old.conj().T)/(2j)-Q*old.conj().T@old)<1e-10
    return {"hidden_complex_fields":hidden,"Q_eV":Q,"phase":phase,
            "direct_D_norm_eV":dnorm,"sharp_anomalous_moment_distance_eV":lower,
            "single_Q_observable_defect_eigenvalue_range":[np.linalg.eigvalsh(left)[0],np.linalg.eigvalsh(left)[-1]]}


def heavy_tail(s,m=.03,d=.04):
    lo,hi=.01,1.
    z=np.geomspace(lo,hi,51)
    den=(z+m*m)*(z*z+z*(m*m+2*d*d+s*s)+(m*s-d*d)**2)
    # Difference formulas keep their accuracy for arbitrarily large s.
    normal=d*d*(m*m+2*m*s-d*d-z)/den
    anomalous=d*d*((m*m-z)*s-m*(2*z+d*d))/den
    lower_den=lo*(lo+m*m)*s*s
    nbound=hi*d*d*(m*m+2*m*s+d*d+hi)/lower_den
    hbound=hi*d*d*((m*m+hi)*s+m*(2*hi+d*d))/lower_den
    assert max(abs(z*normal))<=nbound and max(abs(z*anomalous))<=hbound
    return {"hidden_mass_eV":s,"fixed_active_to_hidden_mass_eV":d,
            "normal_first_moment_excess_eV2":d*d,
            "uniform_z_times_normal_error_bound":nbound,
            "uniform_z_times_anomalous_error_bound_eV":hbound,
            "sampled_max_z_times_normal":max(abs(z*normal)),
            "sampled_max_z_times_anomalous_eV":max(abs(z*anomalous))}


if __name__=="__main__":
    prior=load("../2830/results.json")
    m=load("../../archive_1798_1815/1799/results.json")["same_two_tensor_mixed_type_I_and_II"]["delta_minus70"]["low"]["masses_eV"]
    r=prior["minimum_worst_majorana_fraction"]
    test=[widened(m,r,p,k,q,37+k) for k,p,q in ((3,.37,.007),(7,1.9,.033),(19,-2.35,.12))]
    tails=[heavy_tail(s) for s in (1e4,1e8,1e12)]
    assert tails[-1]["uniform_z_times_anomalous_error_bound_eV"]<2e-11
    out={"first_order_direct_resolvent_checks":test,"fixed_positive_z_interval_eV2":[.01,1.],
         "no_uniform_finite_precision_for_unbounded_hidden_spectrum":tails}
    (HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))
