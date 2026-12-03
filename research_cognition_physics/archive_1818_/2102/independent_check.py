"""Uniform cap of the Xi amplitude or partial-swap spin instrument."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],dtype=complex)
I = np.eye(2)
BELL = np.array([1.,0.,0.,1.])/math.sqrt(2)


def quadrature(h, exact_four):
    if exact_four:
        yield (0.,0.,1.),.25
        levels = [((1+2*h)/3,.75)]
        az = 3
    else:
        zs,ws = np.polynomial.legendre.leggauss(5)
        levels = [((1+h+(1-h)*z)/2,w/2) for z,w in zip(zs,ws)]
        az = 12
    for z, w in levels:
        for j in range(az):
            angle = j*2*math.pi/az
            rad = math.sqrt(max(0.,1-z*z))
            yield (rad*math.cos(angle),rad*math.sin(angle),z),w/az


def apply_program(rule,S,P,psi,partner):
    out = np.zeros((psi.size,psi.size),dtype=complex)
    for n,w in rule:
        op = S*I+P*np.einsum("i,ijk->jk",n,SIGMA)
        v = np.kron(op,np.eye(partner))@psi
        out += w*np.outer(v,v.conj())
    return out


def trace_distance(x,y):
    return float(sum(abs(np.linalg.eigvalsh(x-y)))/2)


def octahedral_rule(m,z2):
    yield (0.,0.,1.), (z2+m)/2
    yield (0.,0.,-1.), (z2-m)/2
    for n in [(1.,0.,0.),(-1.,0.,0.),(0.,1.,0.),(0.,-1.,0.)]:
        yield n,(1-z2)/4


def compact(x):
    return round(float(x),11)+0.


def study(S,P,alpha,pol,analyzer,h):
    p = abs(P)**2
    mu,z2=(1+h)/2,(1+h+h*h)/3
    t=(1-z2)/2
    cap=(1-h)/2
    full=apply_program(quadrature(h,False),S,P,BELL,2)
    discrete=apply_program(quadrature(h,True),S,P,BELL,2)
    assert trace_distance(full,discrete)<2e-14
    psi = np.array([1,0.4j,0.1,-.2j,-.3,.7j])
    psi = psi/np.linalg.norm(psi)
    assert trace_distance(apply_program(quadrature(h,False),S,P,psi,3),
                          apply_program(quadrature(h,True),S,P,psi,3))<2e-14
    block=np.array([[1-p,S*P.conjugate()*mu],[S.conjugate()*P*mu,p*z2]])
    eigen=sorted([*np.linalg.eigvalsh(block),p*t,p*t],reverse=True)
    assert min(eigen)>0 and np.allclose(eigen,np.linalg.eigvalsh(full)[::-1],atol=2e-14)
    T=4*p*(1-p)
    z_opt=z2+(mu-z2)*max(0.,(T-p*p)/(T+p*p))
    dist=(mu-z2)*(p*T/(T+p*p) if T>=p*p else math.sqrt(p*(1-p)))
    test=apply_program(octahedral_rule(z_opt,z_opt),S,P,BELL,2)
    assert abs(trace_distance(full,test)-dist)<2e-14
    for z in np.linspace(0.,1.,301):
        m=min(mu,z)
        assert (math.hypot(p*(z2-z),2*abs(S*P)*(mu-m))+p*abs(z2-z))/2>=dist-1e-14
    rho = (1+pol)/2*apply_program(quadrature(h,True),S,P,np.array([1,0]),1)
    rho += (1-pol)/2*apply_program(quadrature(h,True),S,P,np.array([0,1]),1)
    rel_accept=1+alpha*mu*pol
    sz=(alpha*mu+pol*(1-2*p*(1-z2)))/rel_accept
    assert abs(np.trace(rho)-rel_accept)<2e-14
    assert abs(np.trace(SIGMA[2]@rho)/np.trace(rho)-sz)<2e-14
    return dict(p_wave_probability=compact(p),cap_bell_spectrum=list(map(compact,eigen)),
                nearest_pure_conditional_trace_distance=compact(1-eigen[0]),
                exact_nearest_cartesian_conditional_trace_distance=compact(dist),
                attaining_cartesian_north_weight=compact(z_opt),
                up_input_conditional_down=compact(p*(1-z2)/(1+alpha*mu)),
                cap_fraction_normalized_angular_law=compact(cap*rel_accept),
                daughter_polarization=compact(sz),analyzer_positive_hemisphere=compact(.5+analyzer*sz/4))


def run():
    cfg=json.loads((HERE.parent/"2101"/"inputs.json").read_bytes())["besiii"]
    a=cfg["particle"]["xi"][0]
    phi=cfg["particle"]["phi_rad"][0]
    gamma=math.sqrt(1-a*a)*math.cos(phi)
    beta=math.sqrt(1-a*a)*math.sin(phi)
    S=math.sqrt((1+gamma)/2)
    ap=cfg["production_alpha"]
    pol=math.sqrt(1-ap*ap)*math.sin(cfg["production_phase_rad"])*.75**1.5/(3*(.5+ap*.875/3))
    h=.5
    analyzer=cfg["particle"]["lambda"][0]
    real=study(S,(a+1j*beta)/(2*S),a,pol,analyzer,h)
    ss=math.sqrt(2*abs(a)/(1+abs(a)))
    cc=math.sqrt(1-ss*ss)
    norm=math.sqrt(1-ss*ss/2)
    tree=study((cc-.5j*ss)/norm,.5j*ss/norm,a,pol,analyzer,h)
    balanced_S=math.sqrt((1+math.sqrt(1-a*a))/2)
    balanced=study(balanced_S,a/(2*balanced_S),a,pol,analyzer,h)
    # Table I marginal widths: statistical plus systematic, without a joint CL.
    ap_hi=ap+.0044+.0034
    phase_lo=cfg["production_phase_rad"]-.0159-.0056
    pol_lo=math.sqrt(1-ap_hi**2)*math.sin(phase_lo)*.75**1.5/(3*(.5+ap_hi*.875/3))
    aw=sum(cfg["particle"]["xi"][1:])
    aa_min,aa_max=abs(a)-aw,abs(a)+aw
    gamma_lo=math.sqrt(1-aa_max**2)*math.cos(abs(phi)+sum(cfg["particle"]["phi_rad"][1:]))
    alpha_lambda_lo=analyzer-sum(cfg["particle"]["lambda"][1:])
    g_lo=alpha_lambda_lo*pol_lo*(5/12)*(gamma_lo-(1-aa_min))/(4*(1-aa_min*.75*pol_lo))
    return dict(h=h,cone_solid_angle_fraction=.25,
                normalized_first_and_second_z_moments=["3/4","7/12"],
                minimal_positive_direction_count_for_pure_direction_kernels=4,
                common_parent_polarization=compact(pol),besiii_Xi_minus_candidate=real,
                single_kept_tree_partial_swap=tree,
                balanced_two_opposite_pulses_normalized=balanced,
                tree_single_raw_keep_factor=compact(norm**2),
                tree_cap_probability_per_full_random_sphere_trial=compact(
                    norm**2*.25*(1+a*pol*.75)),
                common_parameter_box_lower_Xi_minus_single_tree_hemisphere=compact(g_lo),
                forward_analyzer_probability_difference=compact(
                    real["analyzer_positive_hemisphere"]-tree["analyzer_positive_hemisphere"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if parser.parse_args().check:
        if data!=dest.read_bytes():
            raise SystemExit("the cap instrument or angular prediction changed")
    else:
        dest.write_bytes(data)
    print("2102 finite accepted spin aperture",hashlib.sha256(data).hexdigest()[:12])

