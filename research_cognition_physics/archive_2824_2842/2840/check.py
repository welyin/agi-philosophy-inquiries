import argparse
import json
import math
from pathlib import Path

import numpy as np


q=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding="utf8"))


def compute():
    c=read(q/"inputs.json")
    fit=read(q/c["fit"])
    m=np.array(read(q/c["masses"])["light_neutral_masses_eV"])
    v=read(q/c["common_higgs"])["vev_from_same_weak_scale_GeV"]
    r=fit["minimum_worst_majorana_fraction"]
    w=c["scalar_radial_vev_GeV"]
    k=c["wall_inverse_length_eV"]*1e-9
    g=c["planck_energy_GeV"]**(-2)
    R=c["flat_inner_radius_in_wall_widths"]/k
    S=c["outer_support_radius_in_wall_widths"]/k
    max_slope=2/(3*math.sqrt(3))
    grad=(max_slope*k+2/R)*w
    vmax=2*k*k*w*w/27
    # Delta psi = -pi G psi |grad phi|^2 - 2pi G psi^5 V.
    # Integral kernel bound on a ball of radius S: 2pi S^2.
    b1=(g/4)*2*math.pi*S*S*grad**2
    b5=(g/2)*2*math.pi*S*S*vmax
    umax=2*b1+32*b5
    lipschitz=b1+80*b5
    assert max(umax,lipschitz)<1e-33
    rows=[]
    for u in c["points_u"]:
        scaled_mass_sq=1-r*r+r*r*u
        z=math.log(u/(1-u))/2
        # R3/(8pi G k^2 w^2)= (1+psi^-4) u(1-u)^2.
        curve=u*(1-u)**2
        rows.append(dict(u=u,coordinate_in_wall_widths=z,normal_mass_squared_multiplier=scaled_mass_sq,
               effective_ee_eV=math.sqrt(u)*fit["common_ee_mass_eV"],
               flat_limit_curvature_in_8piGk2w2=2*curve,
               absolute_dimensionless_curvature_error=4*umax*curve))
    window_loss=c["local_read_duration_eV_inverse"]*r*max(m)*max_slope*c["wall_inverse_length_eV"]*c["local_causal_tube_radius_eV_inverse"]
    lam=c["UV_operator_scale_GeV"]
    # Coefficients refer to radial/H vacuum parameters (sqrt(2) convention
    # included in the coefficient); not individual microscopic Yukawa values.
    return dict(scalar_curvature_conformal_correction_upper=umax,contraction_constant_upper=lipschitz,
        compact_initial_flat_energy_upper_GeV=4*math.pi*S**3*(grad**2/2+vmax)/3,
        wall_tension_GeV3=k*w*w/4,allowed_curve_ratio_error_from_three=12*umax,
        local_mass_profile_amplitude_error_flat_test=window_loss,
        largest_radial_R_coefficient=r*max(m)*1e-9/w,
        largest_normalized_dimension_six_coefficient=r*max(m)*1e-9*lam**2/(w*v*v),
        corrected_atmospheric_squared_split_difference_fraction=rows[1]["normal_mass_squared_multiplier"]-rows[0]["normal_mass_squared_multiplier"],
        source_rows=rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args();d=compute();f=q/"results.json"
    if args.check:
        old=read(f)
        for key in d.keys()-{"source_rows"}:np.testing.assert_allclose(d[key],old[key],rtol=2e-12,atol=0)
        for x,y in zip(d["source_rows"],old["source_rows"]):
            for key in x:np.testing.assert_allclose(x[key],y[key],rtol=2e-12,atol=0)
    else:f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2840: two material regimes, paid finite scalar data and a unique small conformal constraint solution")
