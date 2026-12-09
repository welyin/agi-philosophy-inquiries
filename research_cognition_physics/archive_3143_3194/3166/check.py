"""Thickness-induced sign, ring current, and finite bias tests in SFS loops."""
import argparse
import cmath
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PI=math.pi


def root(f,lo,hi):
    assert f(lo)*f(hi)<0
    for _ in range(80):
        mid=(lo+hi)/2
        if f(mid)*f(lo)>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def signed_shape(x):
    a,b=math.cos(x)*math.cosh(x),math.sin(x)*math.sinh(x)
    return (a+b)/(a*a+b*b)


def run(c):
    con=c["constants_SI"]
    phi0=con["h"]/(2*con["elementary_charge"])
    f=c["frolov"]
    k=c["kontos"]
    b=c["bauer"]
    L=b["geometric_L_pH"]*1e-12
    ic=b["reported_critical_magnitude_uA_at_2K"]*1e-6
    beta=2*PI*L*ic/phi0
    x=root(lambda t:t-beta*math.sin(t),1e-6,PI)
    angle=math.acos(1/beta)
    delta=beta*math.sin(angle)-angle
    E_L=(phi0/(2*PI))**2/L
    barrier=(beta-x*x/2-beta*math.cos(x))*E_L
    magnetic_flux=x/(2*PI)*phi0
    flux_response_denominator=1-beta*math.cos(x)
    x0=root(signed_shape,PI/2,PI)
    branches=[signed_shape(d/k["xi_fit_nm"]) for d in k["devices_nm"]]
    assert [math.copysign(1,v) for v in branches]==[1,-1,-1]
    assert abs(magnetic_flux/L-ic*math.sin(x))<1e-16
    assert abs(signed_shape(x)-((1+1j)/cmath.cosh((1+1j)*x)).real)<1e-12
    return {"first_material_zero_d_over_xi":x0,
            "Kontos_zero_nm_from_fit":x0*k["xi_fit_nm"],
            "Kontos_signed_dimensionless_coefficients":branches,
            "Bauer_shape_with_quoted_xi":signed_shape(b["thickness_nm"]/b["quoted_xi_nm"]),
            "Bauer_shape_with_Kontos_xi":signed_shape(b["thickness_nm"]/k["xi_fit_nm"]),
            "Bauer_beta":beta,"critical_current_for_bifurcation_uA":phi0/(2*PI*L)*1e6,
            "zero_bias_well_phase_rad":x,"zero_bias_flux_units":x/(2*PI),
            "zero_bias_current_uA":magnetic_flux/L*1e6,"barrier_in_kelvin":barrier/con["kB"],
            "barrier_over_kBT":barrier/(con["kB"]*b["temperature_K"]),
            "small_signal_total_flux_slope":1/flux_response_denominator,
            "field_margin_to_nearest_spinodal_uT":delta/(2*PI)*b["measured_field_period_pi_uT"],
            "half_period_fields_uT":[b["measured_field_period_pi_uT"]/2,b["measured_field_period_conventional_uT"]/2],
            "half_bias_reduced_fields":[b["sweep_halfbias_uT"]/b[key] for key in
            ["measured_field_period_pi_uT","measured_field_period_conventional_uT"]],
            "positive_second_harmonic_to_first_for_local_restabilization":(beta-1)/(2*beta),
            "isolated_Frolov_geometry_threshold_uA":phi0/(2*PI*f["L_geo_pH"]*1e-12)*1e6}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return float(f"{v:.10g}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    arg=p.parse_args()
    res=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    out=HERE/"results.json"
    if arg.check:
        assert json.loads(out.read_text(encoding="utf-8"))==res
        print("3166 OK")
    else:
        out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")

