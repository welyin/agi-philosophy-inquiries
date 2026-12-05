"""Explicit external Weyl spinors, pion recoil and all-start competing hazards."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MP, MN, MPI, ME = .93827208816, .9395654205, .1349768, .00051099895
HBAR = 6.582119569e-25
ID = np.eye(2, dtype=complex)
SIGMA = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])
UP = np.array([[1.,0.],[0.,0.]], dtype=complex)


def momentum(parent, lepton):
    if parent <= lepton+MPI:
        return 0.
    lo, hi = 0., parent
    for _ in range(62):
        p = (hi+lo)/2
        if math.hypot(lepton,p) + math.hypot(MPI,p) > parent:
            hi = p
        else:
            lo = p
    return (hi+lo)/2


def spin_weight(parent, lepton, direction, w0, w1, polarized, reverse_chiral=False):
    p = momentum(parent,lepton)
    e = math.hypot(lepton,p)
    signed = np.einsum("k,kij->ij",direction,SIGMA)
    plus, minus = (ID+signed)/2, (ID-signed)/2
    right = math.sqrt(e+p)*plus + lepton/math.sqrt(e+p)*minus
    left = lepton/math.sqrt(e+p)*plus + math.sqrt(e+p)*minus
    if reverse_chiral:
        right, left = left, right
    # sqrt(parent) from the initial rest spinor; 1/sqrt(2) for pi^0.
    amplitude = math.sqrt(parent/2)*(w0*right+(lepton/parent)*w1*left)
    density = UP if polarized else ID/2
    return float(np.trace(amplitude@density@amplitude.conj().T).real)


def width(parent,lepton,w0,w1=0.):
    p = momentum(parent,lepton)
    return p * spin_weight(parent,lepton,[0,0,1],w0,w1,False)/(8*math.pi*parent**2)


def caps(parent,lepton,w0,w1):
    # Integrate over polar cosines in both disjoint caps for a polarized rest parent.
    mu, weights = np.polynomial.legendre.leggauss(8)
    c = math.cos(math.radians(30))
    out = []
    for reverse in (False,True):
        halves = []
        for sign in (1,-1):
            total = 0.
            for point, wt in zip(mu,weights):
                z=sign*(1+c+(1-c)*point)/2
                n=[math.sqrt(1-z*z),0,z]
                total+=wt*(1-c)/4*spin_weight(parent,lepton,n,w0,w1,True,reverse)
            halves.append(total/spin_weight(parent,lepton,[0,0,1],w0,w1,False))
        assert abs(sum(halves)-(1-c)) < 1e-13
        out.append(halves)
    return out


def get_mass():
    # The very different r=5.5 point must not be substituted for this pole.
    old=json.loads((HERE.parent/'2843'/'independent_results.json').read_text(encoding='utf-8-sig'))
    def leaves(obj):
        if isinstance(obj,dict):
            for v in obj.values():
                yield from leaves(v)
        elif isinstance(obj,list):
            for v in obj: yield from leaves(v)
        elif isinstance(obj,(int,float)):
            yield obj
    matches=[x for x in leaves(old) if 1.096813e10<x<1.096815e10]
    if not matches:
        old=json.loads((HERE.parent/'../archive_2824_2842/2841'/'results.json').read_text(encoding='utf-8-sig'))
        matches=[x for x in leaves(old) if 1.096813e10<x<1.096815e10]
    assert matches, "missing registered r=6.5 scalar mass"
    return matches[0]


def compute():
    mc=get_mass()
    y=1e-20
    coeff=2*y*y/mc**2
    p_width=width(MP,ME,.151)*coeff**2
    n_width=width(MN,0.,.151)*coeff**2  # coefficient of |Vud|^2
    p, n = momentum(MP,ME), momentum(MN,0.)
    angle=1-math.cos(math.pi/6)
    window=100.
    t_eff=-880*math.expm1(-window/880)
    # Give Vud-independent quantities first. Any fully open unitary electron row sums to one.
    ratio=n_width/p_width
    assert 1.0 < ratio < 1.005
    p_accept=angle*.98*p_width/HBAR*window
    n_accept_per_v2=angle*.98*n_width/HBAR*t_eff
    paired=caps(MP,ME,.151,-.134)
    assert abs(paired[0][0]-paired[1][1]) < 1e-13
    assert abs(paired[0][0]-paired[0][1]) > .10
    cone_tiny=1-math.cos(math.radians(5))
    photon_min = math.cos(math.radians(25))
    beta=p/math.hypot(p,MPI)
    both_photons=(beta-photon_min)/(1-beta*photon_min)
    # A gauge-compatible flavor counterexample retaining a nonzero charged leg.
    c=.974
    v=np.array([c,-math.sqrt(1-c*c),0.])
    w=np.array([v[1],-v[0],0.])
    assert abs(w@v)<1e-15 and abs(w[0])>.2
    # Integrated shape bound; a complex relative phase is maximized at either real sign.
    # For positive w0>=.103, the two opposite-helicity contamination amplitudes are bounded.
    def shape_error(parent,mass,minw):
        r=mass*.156/(parent*minw)
        e=math.hypot(mass,momentum(parent,mass))
        return r*r+2*mass/e*r
    ep=shape_error(MP,ME,.103)
    en=shape_error(MN,1e-9,.98*.103)
    # For A=M^2-m_pi^2, k(m)/k(0)=(1+m^2/A)*sqrt((1+m^2/A)^2-4M^2m^2/A^2).
    # Its entire 0..1e-9 GeV range lies inside the following wider interval.
    ratio_bounds=[ratio*(1-1e-14)*(.98**2)*(1-en)/(1+ep),
                  ratio*(1+1e-14)*(1.02**2)*(1+en)/(1-ep)]
    assert 0.96 < ratio_bounds[0] < ratio < ratio_bounds[1] < 1.05
    return dict(pole_mass_GeV=mc, electron_Wilson_GeV_m2=coeff,
                outgoing_p_pion_GeV=p,outgoing_n_pion_massless_GeV=n,
                pion_beta_p=beta, two_body_four_energy_residual_GeV=
                max(abs(n+math.hypot(MPI,n)-MN),
                    abs(math.hypot(p,ME)+math.hypot(p,MPI)-MP)),
                proton_nominal_GeV=p_width, neutron_nominal_GeV_per_Vud_squared=n_width,
                width_ratio_per_Vud_squared=ratio, width_ratio_at_registered_Vud=ratio*.974**2,
                nominal_100s_neutron_at_registered_Vud=n_accept_per_v2*.974**2,
                gauge_relative_interference_upper_charged=(
                    2*math.sqrt(p_width/(.49*HBAR/(2.4e34*31557600)))+
                    p_width/(.49*HBAR/(2.4e34*31557600))),
                gauge_relative_interference_upper_neutral=(
                    2*math.sqrt(n_width*.974**2/(.0058*HBAR/(1.4e33*31557600)))+
                    n_width*.974**2/(.0058*HBAR/(1.4e33*31557600))),
                inclusive_shape_ratio_interval_per_Vud_squared=ratio_bounds,
                charged_W1_max_fractional_shape_correction=ep,
                s_hazard_neutron_effective_time=t_eff, proton_nominal_100s_pi98_cone=p_accept,
                neutron_nominal_100s_pi98_cone_per_Vud_squared=n_accept_per_v2,
                impulse_spin_and_conjugate_two_cap_fractions=paired,
                five_degree_parent_and_both_photons_in_one_30_degree_tile=cone_tiny*both_photons,
                light_d_projected_new_flavor=float(w@v), surviving_u_weight=float(w[0]**2),
                contact_external_scale_ratio_n_mass_sq=MN**2/mc**2)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return bool(np.allclose(a,b,atol=1e-160,rtol=3e-10))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    answer=compute()
    out=HERE/'independent_results.json'
    if args.write:
        out.write_text(json.dumps(answer,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if args.check or not args.write:
        assert close(answer,json.loads(out.read_text(encoding='utf-8-sig')))
    print("2849 spinor check: neutron/proton divided by |Vud|^2 =",answer['width_ratio_per_Vud_squared'])
