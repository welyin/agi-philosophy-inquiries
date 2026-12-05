"""Finite-mode source excess for a common transported vacuum on a fixed metric."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from math import cos, exp, log, pi, sinh, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent


def evaluate(coefficients, x):
    result = Q(0)
    for coefficient in reversed(coefficients):
        result = result * x + coefficient
    return result


def solve_quadratic_frequency(f0, derivative, h, eta, degree=24):
    """Rational Taylor solution of f''+[1+(1+h*eta)^2]f=0; residual enclosure."""
    q = [Q(2), 2*h, h*h]
    c = [Q(f0), Q(derivative)]
    for j in range(degree-1):
        conv = sum(q[i]*c[j-i] for i in range(min(j,2)+1))
        c.append(-conv / ((j+1)*(j+2)))
    residual = [Q(0)] * (degree+3)
    for j, value in enumerate(c):
        for i, coefficient in enumerate(q):
            residual[j+i] += coefficient * value
        if j>=2:
            residual[j-2] += j*(j-1)*value
    assert all(x==0 for x in residual[:degree-1])
    bound = sum(abs(value)*eta**j for j,value in enumerate(residual))
    # Max-norm forcing bound for (f,f'); exp(eta * max(1,q)) <4.
    assert eta == Q(1,2) and (1+(1+h*eta)**2)*eta < Q(6,5)
    error = 4*eta*bound
    return evaluate(c,eta),evaluate([j*c[j] for j in range(1,len(c))],eta),error


def run():
    old=json.loads((ARCHIVE/"1838"/"results.json").read_bytes())["rows"]
    h,eta=Q(1,4),Q(1,2)
    a=1+h*eta
    u,du,eu=solve_quadratic_frequency(1,h,h,eta)
    v,dv,ev=solve_quadratic_frequency(0,1,h,eta)
    assert max(eu,ev)<Q(1,10**20)
    modulus=u*u+2*v*v
    gradient=(du-h*u/a)**2+2*(dv-h*v/a)**2
    omega2=1+a*a
    wronskian=u*dv-v*du
    assert abs(float(wronskian-1))<1e-18
    # Per-mode initial rho=1, physical time dt=a d eta.
    rho_kg=(gradient+omega2*modulus)/(4*a**4)
    pz_kg=(gradient-omega2*modulus)/(4*a**4)
    rho_particle=sqrt(float(omega2)/2)/float(a**4)
    ratio_kg=float(modulus/a**4)
    ratio_particle=sqrt(2/float(omega2))/float(a**4)
    beta2=(float(rho_kg)/rho_particle-1)/2
    rapidity_budget=.5*log(float(a**2)*sqrt(float(omega2)/2))
    assert 0<beta2<sinh(rapidity_budget)**2
    assert exp(-2*rapidity_budget) <= ratio_kg/ratio_particle <= exp(2*rapidity_budget)
    contrast0=(3+cos(pi/sqrt(2))**2)/9
    rows={}
    for lam in (-1,0,1):
        src=old[f"t2_lambda{lam}"]
        qx,qy=src["null_contractions_times_volume_over_gap"][:2]
        assert abs(qx-qy-lam*contrast0/2)<3e-10
        rows[str(lam)]={
            "KG_p_x_minus_y":round(lam*contrast0*ratio_kg/2,10),
            "particle_p_x_minus_y":round(lam*contrast0*ratio_particle/2,10)}
    for axis_scale in (.75,1.,1.4,2.):
        omega=sqrt(1+axis_scale**-2)
        az=sqrt(2)/(axis_scale**2*omega)
        assert abs(axis_scale**2*az*omega-sqrt(2))<1e-14
    return {
        "state_and_normalization":"R1838 2t*; all pressures in units kappa/V_initial, common transported reference",
        "prescribed_isotropic_metric":"a(eta)=1+eta/4",
        "final_conformal_time":float(eta),"final_proper_time":float(eta+h*eta**2/2),
        "per_real_solution_and_derivative_error_upper_bound":float(max(eu,ev)),
        "initial_lambda_plus_minus_pressure_contrast":round(contrast0,10),
        "initial_KG_minus_particle_contrast_proper_derivative_over_H":round(2.5*contrast0,10),
        "finite_rows":rows,
        "double_contrast_KG":round(contrast0*ratio_kg,10),
        "double_contrast_particle":round(contrast0*ratio_particle,10),
        "double_contrast_difference":round(contrast0*(ratio_kg-ratio_particle),10),
        "relative_to_common_vacuum_p_z":[round(float(Q(4,9)*pz_kg),10),0],
        "relative_to_common_vacuum_density":[round(float(Q(4,9)*rho_kg),10),round(4*rho_particle/9,10)],
        "instantaneous_beta_square":round(beta2,10),
        "integral_rapidity_upper_bound_beta_square":round(sinh(rapidity_budget)**2,10)
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=HERE/"independent_results.json"
    data=run()
    if args.check:
        if json.loads(output.read_bytes())!=data:
            raise SystemExit("1844 independent verification differs from archived results")
    else:
        output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("1844 independent",hashlib.sha256(output.read_bytes()).hexdigest()[:12])
