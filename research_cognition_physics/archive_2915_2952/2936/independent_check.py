"""Independent audit of the 45-degree trap and scalar-dispersion identifiability."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAP = (35.6, 32.2)
TRAP_WIDTHS = (.4, .3)
MASS_RATIOS = [(1.04,.08),(.71,.07),(.62,.04)]


def two_modes(r, f1, f2):
    k=(f1*f1+f2*f2)/2
    d=(f1*f1-f2*f2)/2
    # Symmetric form of the mass-normalized squared-frequency matrix.
    rad=math.sqrt(((r-1)*k)**2+4*r*d*d)
    lower=math.sqrt(((r+1)*k-rad)/2)
    upper=math.sqrt(((r+1)*k+rad)/2)
    proj=math.sqrt(r*k)
    assert math.isclose((lower*upper/(f1*f2))**2,r,rel_tol=1e-12)
    # x initially displaced along recoil only (or initial velocity only).
    weight_hi=(proj*proj-lower*lower)/(upper*upper-lower*lower)
    return {"lower_Hz":lower,"upper_Hz":upper,"local_projected_Hz":proj,
            "x_response_upper_mode_weight":weight_hi}


def compute():
    rows=[]
    for r, dr in MASS_RATIOS:
        central=two_modes(r,*TRAP)
        corners=[two_modes(r+ir*dr,TRAP[0]+i*TRAP_WIDTHS[0],TRAP[1]+j*TRAP_WIDTHS[1])
                 for ir,i,j in itertools.product([-1,1],repeat=3)]
        bounds={k:[min(z[k] for z in corners),max(z[k] for z in corners)] for k in (
                "lower_Hz","upper_Hz","local_projected_Hz")}
        rows.append({"published_m_over_mstar":r,"published_width":dr,
                     "conditional_frequency_central":central,"frequency_one_width_box_Hz":bounds})
    h=6.62607015e-34
    mass=86.9091805291*1.66053906892e-27
    laser=790.032e-9
    kL=math.sqrt(2)*math.pi/laser
    vr=(h/(2*math.pi))*kL/mass
    EL_h=mass*vr*vr/(2*h)
    # a0+spin has H/E_L=x^2 I+gamma*x*Fz+Omega Fx+(4-epsilon)*(Fz^2-I).
    D=4+28450/EL_h
    curv=[]
    for omega in [9.9,12.]:
        gap=(D+math.hypot(D,2*omega))/2
        bright=(1-D/math.hypot(D,2*omega))/2
        curv.append({"Omega0_over_EL":omega,"relative_central_odd_gap_over_EL":gap,
                     "literal_alpha_2_curvature":1-4*bright/gap,
                     "two_photon_alpha_4_curvature":1-16*bright/gap})
    eta=1/16
    return {"reported_trap_principal_Hz":list(TRAP),"mechanical_comparisons":rows,
            "static_curvature_under_separate_parameter_identifications":curv,
            "quartic_witness":{"eta":eta,"recoil_Hz":EL_h,"vR_mm_per_s":1000*vr,
                              "at_x1_common_frequency_shift_Hz":eta*EL_h,
                              "at_x1_velocity_difference_mm_per_s":2000*eta*vr,
                              "at_x1_drift_difference_in_5ms_um":1e6*.005*2*eta*vr,
                              "at_x01_added_m_over_mstar":6*eta*.1**2}}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b):
            check(p,q)
    else:
        assert math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-14)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--write",action="store_true")
    modes.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=HERE/"independent_results.json"
    result=compute()
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        check(result,json.loads(out.read_bytes()))
    print("2936 independent two-axis trap, mass normalization and scalar-shift check passed")
