"""Reversible charge work hidden from radial data and finitely many path integrals."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


EPS = .001
OMEGA = 4*math.pi


def h(q):
    return EPS*np.sin(OMEGA*q)**3


def hp(q):
    return 3*OMEGA*EPS*np.sin(OMEGA*q)**2*np.cos(OMEGA*q)


def hpp(q):
    sine = np.sin(OMEGA*q)
    return 3*OMEGA**2*EPS*(2*sine-3*sine**3)


def integrals(start, end):
    x,w = np.polynomial.legendre.leggauss(40)
    t = (x+1)/2
    A0,q0 = start
    A1,q1 = end
    A, q = A0+(A1-A0)*t, q0+(q1-q0)*t
    heat_excess = hp(q)*(q1-q0)*(1+A)
    entropy_excess = hp(q)*(q1-q0)
    return float(w@heat_excess/2), float(w@entropy_excess/2)


def run():
    L = 3*OMEGA**2*EPS
    guaranteed = 2-3*L
    assert guaranteed>0
    for A in np.linspace(1,2,9):
        r = math.sqrt(A/(4*math.pi))
        T = 1+A
        for q in np.linspace(0,1,33):
            # M(S,q) = f(S-h(q)) + q²; Hessian at S=A+h(q).
            Hess = np.array([[1,-hp(q)],[-hp(q),2+hp(q)**2-T*hpp(q)]])
            assert np.linalg.det(Hess)>=guaranteed-1e-13 and np.linalg.eigvalsh(Hess)[0]>0
            m = A+A*A/2+q*q
            def velocity(x,M,charge):
                area = 4*math.pi*x*x
                return (area+area*area/2+charge*charge-M)/(8*math.pi*x)
            assert abs(velocity(r,m,q)) < 1e-14
            step = 1e-6
            slope = (velocity(r+step,m,q)-velocity(r-step,m,q))/(2*step)
            assert abs(slope-T)<1e-8
    stations = [(A,q) for A in (1,1.5,2) for q in (0,.5,1)]
    count = 0
    for i, start in enumerate(stations):
        for end in stations[i+1:]:
            diff, qdiff = integrals(start,end)
            assert max(abs(diff),abs(qdiff))<1e-13
            count += 1
    heat, entropy = integrals((1.5,0.),(1.5,1/8))
    local = -2.5*hp(1/16)
    assert abs(heat-.0025)<1e-14 and abs(entropy-.001)<1e-14
    # Sharp Lipschitz endpoint recovery from one interval-averaged transverse slope.
    step, slope_error, regularity = .025,.0002,.08
    q = np.linspace(0,step,101)
    witness = slope_error+regularity*(step/2-q)
    assert abs((witness[0]+witness[-1])/2-slope_error)<1e-14
    return dict(round=2465, units="fixed dimensionless area, energy, charge, clock and k_B",
                open_chart=dict(area=[1,2],charge=[0,1], sigma=1, amplitude=EPS,
                                radial_T_over_kappa=1, r_dV_dM=round(-1/(8*math.pi),12)),
                strict_stability=dict(hpp_upper=round(L,12),hessian_determinant_floor=round(guaranteed,12)),
                blind_data=dict(charge_stations=[0,.5,1],example_straight_segments=count,
                                analytical_scope="all straight segments with endpoints at the three registered charges"),
                held_out=dict(fixed_area=1.5,charge_from_to=[0,1/8],entropy_excess=round(entropy,12),
                          reversible_heat_excess=round(heat,12),work_excess=round(-heat,12),
                          local_work_force_excess_at_q_1_over_16=round(float(local),12)),
                finite_scan_design=dict(mesh_spacing=step, certified_charge_second_derivative=regularity,
                    normalized_segment_entropy_error=slope_error,
                    pointwise_residual_bound=round(float(witness[0]),12),
                    applies_to="separate design with the stated curvature bound, not the sine witness"))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    raw = (json.dumps(result,indent=2)+"\n").encode()
    file = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result == json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
