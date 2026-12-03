"""Check a frame-independent partner witness using directions of two dipole photons."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import floor, log, pi, sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def angular_witness():
    cosines,wz=np.polynomial.legendre.leggauss(5)
    dirs=[]
    effects=[]
    for z,w in zip(cosines,wz):
        for phi in 2*pi*np.arange(12)/12:
            n=np.array([sqrt(1-z*z)*np.cos(phi),sqrt(1-z*z)*np.sin(phi),z])
            dirs.append(n)
            effects.append((1.5*w/24)*(np.eye(3)-np.outer(n,n)))
    n=np.array(dirs)
    measure=np.array(effects)
    assert np.allclose(measure.sum(axis=0),np.eye(3))
    kernel=(3*(n@n.T)**2-1)/2
    def operator(weights):
        return np.einsum("ab,aij,bkl->ikjl",weights,measure,measure,
                         optimize=True).reshape(9,9)
    return operator(kernel),operator(kernel**2)


def compute():
    w,w2=angular_witness()
    state=np.eye(3).ravel()/sqrt(3)
    vx=float(state@w@state)
    var=float(state@w2@state-vx**2)
    assert np.isclose(vx,1/10) and np.isclose(var,8/35-1/100)
    parallel=np.eye(9)[0]
    crossed=np.eye(9)[1]
    assert np.isclose(parallel@w@parallel,1/25) and np.isclose(crossed@w@crossed,-1/50)
    # Test the formula also on complex mixed *product* dipoles.
    rng=np.random.default_rng(2351)
    for _ in range(25):
        states=[]
        for _port in range(2):
            a=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
            rho=a@a.conj().T
            states.append(rho/rho.trace())
        rho,sigma=states
        expected=(3*np.trace(rho.real@sigma.real)-1)/50
        value=np.trace(np.kron(rho,sigma)@w).real
        assert np.isclose(value,expected) and -1/50-1e-12<=value<=1/25+1e-12
    cap_cos=F(1,2)
    aperture=(1-cap_cos)/2
    cap_p2=cap_cos*(1+cap_cos)/2
    same_cap=aperture**2*(1+cap_p2**2/2)
    raw_min=floor((1.5**2)*log(20)/(2*(0.1-0.04)**2))+1
    vertices=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/sqrt(3)
    cos30=sqrt(3)/2
    s=cos30*(1+cos30)/2
    cone=(1-cos30)/2
    effects=[(np.eye(3)-s*(3*np.outer(v,v)-np.eye(3))/2)/4 for v in vertices]
    assert np.allclose(sum(effects),np.eye(3))
    matching=sum(np.kron(a,a) for a in effects)
    best=np.kron(vertices[0],vertices[0])
    bound=1/4+s*s/12
    predicted=1/4+s*s/8
    assert np.isclose(best@matching@best,bound) and np.isclose(state@matching@state,predicted)
    assert np.isclose(np.linalg.eigvalsh(matching).max(),predicted)
    return {"round":2351,"single_M1_or_higher_multipole_terms_included":False,
            "separable_E1_dipoles_P2_range":["-1/50","1/25"],
            "scalar_pair_P2_mean":"1/10","scalar_pair_P2_variance":str(F(8,35)-F(1,100)),
            "cap_fraction":str(aperture),"same_cap_both_from_scalar_pair":str(same_cap),
            "independent_isotropic_pair_same_cap":str(aperture**2),
            "strict_pairing_fraction_above_which_ideal_witness_exceeds_bound":"2/5",
            "strict_min_pair_efficiency_for_accepted_ideal_center_with_arbitrary_losses":"9/10",
            "iid_complete_event_number_if_observed_center_is_0_1_one_sided_95_percent":raw_min,
            "opposite_tetrahedra_30_degree_half_caps":{
                "per_ready_pair_both_different_named_ports":round((4*cone)**2,12),
                "separable_conditional_match_max":round(bound,12),
                "scalar_conditional_match":round(predicted,12),
                "conditional_gap":round(predicted-bound,12),
                "scalar_fraction_must_exceed_for_uniform_accidentals":"2/3"},
            "replayed_observations":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    raw=(json.dumps(compute(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        assert path.read_bytes()==raw
    else:
        with path.open("xb") as fp:
            fp.write(raw)
    print("2351-independent",sha256(raw).hexdigest()[:12])
