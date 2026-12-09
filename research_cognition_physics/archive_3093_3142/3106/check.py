"""Four constituent gradients give the volume, two gradients give the light vertex."""
import argparse
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def parity(indices):
    return (-1)**sum(i>j for n,i in enumerate(indices) for j in indices[n+1:])


def check_exterior_rule():
    rng=np.random.default_rng(3106)
    eps=np.zeros((4,4,4,4))
    for perm in permutations(range(4)):
        eps[perm]=parity(perm)
    max_error=0.
    for _ in range(12):
        # One explicitly timelike and three spacelike directions, plus five small independent forms.
        frames=np.vstack([np.eye(4)+.1*rng.normal(size=(4,4)), .08*rng.normal(size=(5,4))])
        w=np.array([1,-1,-1,-1,1,1,1,1,1])
        B=frames.T @ np.diag(w) @ frames
        assert np.sum(np.linalg.eigvalsh(B)>0)==1
        quartets=sum(np.prod(w[list(g)])*np.linalg.det(frames[list(g)])**2
                     for g in combinations(range(len(w)),4))
        assert np.isclose(quartets,np.linalg.det(B))
        f=rng.normal(size=(4,4))
        f=f-f.T
        us=.5*np.einsum("mnrs,am,bn,rs->ab",eps,frames,frames,f)
        pair_sum=sum(w[a]*w[b]*us[a,b]**2 for a,b in combinations(range(len(w)),2))
        inv=np.linalg.inv(B)
        maxwell=-.25*np.sqrt(-quartets)*np.sum(f*(inv@f@inv))
        direct=pair_sum/(2*np.sqrt(-quartets))
        assert np.isclose(direct,maxwell,atol=1e-12)
        max_error=max(max_error,abs(maxwell-direct))
    return max_error


def regularization(n,m,M,k):
    m2=m*m
    log=np.log(M*M/m2)
    if k==3:
        critical=n*(M**4-4*M*M*m2+3*m**4+2*m**4*log)/(128*np.pi**2)
        planck2=n*M*M/(192*np.pi**2)
    else:
        critical=n*(M**4-6*M*M*m2+3*m**4+6*m**4*log+2*m**6/M**2)/(384*np.pi**2)
        planck2=n*M*M/(288*np.pi**2)
    return critical,planck2


def calculate():
    params=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))["inputs"]["examples"]
    error=check_exterior_rule()
    u=params["marked_block_log_shear"]
    def material(sign):
        return .5*np.diag([1., -np.exp(2*sign*u), -np.exp(-2*sign*u), -1.])
    first,second=material(1),material(-1)
    common=first+second
    def light_sq_ratio(g):
        return g[2,2]/g[1,1]
    inverse_inertia_ratio=light_sq_ratio(common)
    signed_examples=[light_sq_ratio(g)/inverse_inertia_ratio for g in [common, first, second]]
    assert np.isclose(signed_examples[1]*signed_examples[2],1)
    n,m=params["physical_species_N"],params["physical_mass_m"]
    M=params["regulator_M_over_m"]*m
    v3,mp3=regularization(n,m,M,3)
    v4,mp4=regularization(n,m,M,4)
    v4_matched,mp4_matched=regularization(n,m,np.sqrt(1.5)*M,4)
    assert np.isclose(mp4_matched,mp3)

    # Pair-creation matrix element of e_ij T^ij with e=(xx-yy)/sqrt(2).
    z,w=np.polynomial.legendre.leggauss(12)
    phi=np.arange(16)*2*np.pi/16
    profile=(1-z[:,None]**2)*np.cos(2*phi)[None,:]/np.sqrt(2)
    average=np.mean((w[:,None]/2*profile**2).sum(axis=0))
    assert np.isclose(average,2/15)
    spectral=[]
    for s in params["timelike_s_over_m_squared"]:
        beta=np.sqrt(1-4/s)
        p2=s/4-1
        spectral.append(beta*4*p2*p2*average)
    s1,s2=params["timelike_s_over_m_squared"]
    spectral_ratio=spectral[1]/spectral[0]
    expected=(s2/s1)**2*((1-4/s2)/(1-4/s1))**2.5
    assert np.isclose(spectral_ratio,expected)
    return {"round":3106,"exterior_identity_12_samples_pass_under_1e_minus_12":bool(error<1e-12),
            "light_speed_ratio_squared_over_scalar_inverse_inertia_ratio_common_marked1_marked2":signed_examples,
            "PV_critical_V3":v3,"PV_critical_V4":v4,"PV_approx_MP2_3":mp3,"PV_approx_MP2_4":mp4,
            "PV_leading_G4_over_G3_same_M":mp3/mp4,
            "PV_critical_V4_over_V3_when_matching_leading_MP":v4_matched/v3,
            "undressed_shear_spectral_ratio_s16_over_s9":spectral_ratio,
            "s_squared_normalized_absorption_ratio":spectral_ratio*(s1/s2)**2}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    target=ROOT/"results.json"
    def rounded(x):
        if isinstance(x,dict):
            return {k:rounded(v) for k,v in x.items()}
        if isinstance(x,list):
            return [rounded(v) for v in x]
        return float(format(x,".10g")) if isinstance(x,float) else x
    values=rounded(calculate())
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==values
        print("3106: constituent area/volume, pole strength and two-particle cut verified")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")

