"""Time reversal with a spin reference, and two disjoint LHCb run periods."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fmt(value):
    return float(f"{value:.12g}") if abs(value)>0 else 0.0


def lower_ratio(asym):
    # |A| <= 2r/(1+r^2), 0<=r<=1.
    return abs(asym)/(1+math.sqrt(1-asym**2))


def rate(phi, delta_s, r):
    return abs(1+r*cmath.exp(1j*(phi+delta_s)))**2


def asymmetry(phi, strong, r):
    one,other=rate(phi,strong,r),rate(-phi,strong,r)
    return (one-other)/(one+other)


def baryon():
    # Nature 643, 1223 (2025), Methods, Extended Data Tables 1,2; all
    # measured asymmetries and errors in percentage points.
    rows = ((5.12,.96,1.08,.55,.042,.198),(3.42,.43,1.32,.25,.003,.084))
    result=[]
    for signal,es,control,ec,difference,systematic in rows:
        a=signal-control-difference
        stat=math.hypot(es,ec)
        e=math.hypot(stat,systematic)
        result.append({"A_percent":fmt(a),"stat_width_percent":fmt(stat),
                       "sys_width_percent":systematic,
                       "two_marginal_width_interval_percent":[fmt(a-2*e),fmt(a+2*e)]})
    common=.0245
    low=common-2*math.hypot(.0046,.0010)
    # Independently saturate the lower bound in both integrated and pure two-amplitude cases.
    for a in (common,low,.054):
        r=lower_ratio(a)
        assert abs(asymmetry(math.pi/2,-math.pi/2,r)-a)<1.e-12
    phi,strong,r=.92,-.79,.24
    assert abs(asymmetry(phi,strong,r)+asymmetry(-phi,strong,r))<1.e-12
    assert abs(asymmetry(phi,strong,r)-asymmetry(-phi,-strong,r))<1.e-12
    stat_both=math.sqrt(sum(row[1]**2+row[3]**2 for row in rows))
    width_min=math.hypot(stat_both,rows[0][-1]-rows[1][-1])
    width_max=math.hypot(stat_both,rows[0][-1]+rows[1][-1])
    d=result[0]["A_percent"]-result[1]["A_percent"]
    return {"runs":result,"run_1_minus_run_2_percent":fmt(d),
            "sum_or_difference_width_range_unknown_sys_correlation_percent":[fmt(width_min),fmt(width_max)],
            "standardized_difference_range_conditional_stat_independence":[fmt(d/width_max),fmt(d/width_min)],
            "published_full_percent":[2.45,.46,.10],
            "min_amplitude_norm_ratio_at_central_or_two_width_floor":
                [fmt(lower_ratio(common)),fmt(lower_ratio(low))],
            "regional_central_percent":5.4,"regional_central_ratio_floor":fmt(lower_ratio(.054))}


def spin_reference():
    # Finite spin check in a basis with both real and imaginary matrix entries.
    x=np.array([[0,1],[1,0]],complex)
    y=np.array([[0,-1j],[1j,0]])
    z=np.diag([1.,-1.])
    T=1j*y
    for component in (x,y,z):
        np.testing.assert_allclose(T@component.conj()@T.conj().T,-component,atol=1e-13)
    unit=(x+2*y+3*z)/math.sqrt(14)
    one,other=.13,.37
    plus=-(one+other)*unit
    minus=-(-one+other)*unit
    np.testing.assert_allclose(T@plus.conj()@T.conj().T,-(-one-other)*unit,atol=1e-13)
    partition=lambda h:sum(np.exp(-np.linalg.eigvalsh(h)))
    contrast=(partition(plus)-partition(minus))/(partition(plus)+partition(minus))
    assert abs(contrast-math.tanh(one)*math.tanh(other))<2e-15
    # Abel et al PRL 124,081803 (2020), eqs (1),(7); NIST 2022 neutron moment, SI constants.
    e_c=1.602176634e-19
    k_j=1.380649e-23
    upper_d=1.8e-26
    E_v_per_cm=11000
    B_t=1036e-9
    mu_j_per_t=9.6623653e-27
    a=upper_d*E_v_per_cm*e_c
    b=mu_j_per_t*B_t
    # One kelvin is an explicitly chosen *spin* temperature, not a measured one.
    return {"nEDM_2020_90_CL_limit_e_cm":upper_d,"E_V_per_cm":E_v_per_cm,"B_tesla":B_t,
            "chosen_spin_temperature_K":1.,"dipole_spin_half_split_eV_upper":fmt(a/e_c),
            "beta_dE_upper":fmt(a/k_j),"beta_abs_muB":fmt(b/k_j),
            "spin_partition_contrast_upper":fmt(math.tanh(a/k_j)*math.tanh(b/k_j)),
            "spin_partition_contrast_any_B_upper":fmt(math.tanh(a/k_j))}


def calculate():
    return {"baryon":baryon(),"finite_spin_and_independent_physical_scale":spin_reference()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode()
    output=HERE/"independent_results.json"
    if args.check:
        if json.loads(output.read_bytes())!=json.loads(data):
            raise ValueError("Published result changed")
    else:
        output.write_bytes(data)
    print("2025 independent",hashlib.sha256(data).hexdigest()[:12])
