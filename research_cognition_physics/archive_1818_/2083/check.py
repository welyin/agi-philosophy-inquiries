"""External homothetic shell test of the archived cart. SI units throughout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def window(radius, layers, mu):
    return sum(w*(1+mu*u*radius)*math.exp(-mu*u*radius)/u for u,w in layers)


def i0(x):
    return math.sinh(x)/x if x else 1.0


def di0(x):
    return (x*math.cosh(x)-math.sinh(x))/x**2 if x else 0.0


def angular_force(mu, shell_radius, source_radius):
    # Independent numerical integral over a uniformly weighted sphere (per G dm).
    n = 2048
    def kernel(cosine):
        d=math.sqrt(shell_radius**2+source_radius**2-2*shell_radius*source_radius*cosine)
        return ((shell_radius-source_radius*cosine)/d**3
                *(1+mu*d)*math.exp(-mu*d))
    h=2/n
    return h/6*(kernel(-1)+kernel(1)+sum((4 if j%2 else 2)*kernel(-1+j*h) for j in range(1,n)))


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    previous=json.loads((HERE/cfg["mass_inputs"]).read_bytes())
    si=json.loads((HERE/cfg["mass_run"]).read_bytes())["SI_example"]
    G,Ms=cfg["G_SI"],cfg["receiver_kg"]
    layers=cfg["homothetic_layers"]
    assert all(u>0 and w>0 for u,w in layers) and abs(sum(w for _,w in layers)-1)<1e-12
    r1,r2=cfg["radii_m"]
    a,b=cfg["inside_radius_m"],cfg["outer_compensator_radius_m"]
    assert a<min(u for u,_ in layers)*r1 and b>max(u for u,_ in layers)*r2
    mu=1/cfg["yukawa_length_m"]
    eta=window(r1,layers,0)
    J=previous["binding_mixed_over_g"]
    seat=previous["empty_and_extra_seat_mixed"][1]
    m_unit=si["gap_eV"]*si["J_per_eV"]/si["c_m_per_s"]**2
    def newton(m,r):
        return -G*Ms*m*eta/r**2
    fin=[newton(J*m_unit,r) for r in (r1,r2)]
    raw=[newton((J+seat)*m_unit,r) for r in (r1,r2)]
    work=G*Ms*(J*m_unit)*eta*(1/r1-1/r2)
    assert work<0 and all(v>0 for v in fin)
    # With unit positive signed mass inside and its negative outside.
    def screened(r, external):
        local=i0(mu*a)*window(r,layers,mu)/r**2
        distant=math.exp(-mu*b)/b*sum(w*mu*u*di0(mu*u*r) for u,w in layers)
        return local+(distant if external else 0)
    for r in (r1,r2):
        for m in (0,mu):
            interior=sum(w*u*angular_force(m,u*r,a) for u,w in layers)
            exterior=sum(w*u*angular_force(m,u*r,b) for u,w in layers)
            expected=i0(m*a)*window(r,layers,m)/r**2
            assert abs(interior-expected)<2e-9*max(1,abs(expected))
            expected_ext=-math.exp(-m*b)/b*sum(w*m*u*di0(m*u*r) for u,w in layers)
            assert abs(exterior-expected_ext)<2e-11
    newt_ratio=(r1/r2)**2
    inner_ratio=screened(r2,False)/screened(r1,False)
    paid_ratio=screened(r2,True)/screened(r1,True)
    sigma=cfg["hypothetical_combined_force_error_N"]
    gap=abs(fin[0])*(newt_ratio-paid_ratio)
    assert 0<inner_ratio<paid_ratio<newt_ratio
    # 3 orthogonal orientations exactly cancel the calibrated P2 component.
    p2=[-0.5,-0.5,1.]
    spur=cfg["axisymmetric_quadrupole"]*3/5*(a/r1)**2*sum(w/u**3 for u,w in layers)
    equivalent=[cfg["displaced_mass_kg"]*spur*z/eta for z in p2]
    assert sum(equivalent)==0
    x=a/(r1*min(u for u,_ in layers))
    rem=(1/(1-x)**2-1)*cfg["contrast_total_variation_bound_kg"]
    return dict(coordinates="outward generalized force, external work positive when added to shell",
                shell_thickness_factor=eta, binding_energy_J=J*m_unit*si["c_m_per_s"]**2,
                force_binding_N=fin, force_whole_loaded_minus_empty_N=raw,
                external_expansion_work_binding_J=work,
                first_radius_recoil_derived_binding_force_interval_N=sorted(
                    newton(v*m_unit,r1) for v in previous["corrected_mixed_recoil_box"]),
                single_calibration_remote_over_near=dict(newton=newt_ratio,interior_yukawa=inner_ratio,
                    equal_opposite_external_compensator_yukawa=paid_ratio),
                paid_yukawa_far_force_N=paid_ratio*fin[0],
                far_holdout_force_separation_N=gap,
                guaranteed_two_model_separation_requires_per_radius_error_below_N=gap/(2*(1+newt_ratio)),
                single_force_amplitude_one_error_energy_J=sigma*r1**2*si["c_m_per_s"]**2/(G*Ms*eta),
                one_error_equivalent_number_of_binding_contrasts=sigma/abs(fin[0]),
                misplaced_mass_false_equivalent_kg_three_axes=equivalent,
                residual_angular_L1_for_half_binding=abs(J*m_unit)/(2*rem))


def rounded(x):
    if isinstance(x,float):
        return float(format(x,".11g"))
    if isinstance(x,list):
        return [rounded(i) for i in x]
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    return x


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=rounded(compute())
    raw=json.dumps(out,indent=2,sort_keys=True)+"\n"
    dst=HERE/"results.json"
    if args.check:
        assert json.loads(dst.read_bytes())==out,"Stored results differ"
    else:
        dst.write_bytes(raw.encode())
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
