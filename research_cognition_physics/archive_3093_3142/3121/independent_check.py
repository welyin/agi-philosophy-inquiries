"""Finite-window static force, exact wave pole, and an impulse outside the pole cone."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def compute():
    # rho0=rho2=C=B=1 sets ell and c to one. Supersedes point-source contact at r=0.
    r = .025
    static_ratio = 2*math.exp(r)
    force_ratio = 4*math.exp(r)*(1+r)/(1+2*r)
    points = []
    for k in (1., 3., 6.):
        D = k*k + k**4
        ordinary = math.sqrt(D)
        matched = math.sqrt(D/(1+k*k))
        assert math.isclose(matched, k)
        points.append({"k_ell": k, "ordinary_phase_speed": ordinary/k,
                       "ordinary_group_over_phase": 1+k*k/(1+k*k),
                       "matched_phase_speed": matched/k, "static_kernel": k*k/D})
    # Average the Yukawa kernel over a propagating spherical shell.
    distance, t = 1., .3
    nodes, weights = np.polynomial.legendre.leggauss(64)
    separation = np.sqrt(distance**2+t**2-2*distance*t*nodes)
    integral = -t/2*np.sum(weights*np.exp(-separation)/(4*math.pi*separation))
    closed = -math.exp(-distance)*math.sinh(t)/(4*math.pi*distance)
    assert distance > t and math.isclose(integral,closed,rel_tol=1e-13)
    # Published device calibration, Eq. 17, restricted to two tested frequencies.
    def specific_inertance(freq):
        return 212.3*math.exp(-.53*freq)
    return {"ell_over_candidate_lattice_spacing":1000,"r_over_ell":r,
            "U_at_r_over_U_at_2r":static_ratio, "F_at_r_over_F_at_2r":force_ratio,
            "same_static_kernel_two_inertias":points,
            "net_force_dilatation_impulse_prefront":{"distance_over_ell":distance,
            "t_times_c_over_ell": t, "retarded_dilatation_response":closed,
            "shell_angular_quadrature_64_confirms":True},
            "experimental_calibration_equation_17":{
            "specific_inertance_fit_at_2Hz":specific_inertance(2),
            "specific_inertance_fit_at_4Hz":specific_inertance(4),
            "ratio_4_to_2Hz":specific_inertance(4)/specific_inertance(2)}}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return float(format(value,".10g")) if isinstance(value,float) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=rounded(compute())
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==data
        print("3121 independent matched microinertia, impulse front and device calibration checked")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")

