"""One real massive scalar: bulk Taylor bounds and compact-section momentum sum."""
import argparse
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def planar(mass):
    # q = Lambda^2/mass^2. Integrate the Taylor polynomial of exp(-1/q).
    with localcontext() as ctx:
        ctx.prec = 80
        lo, hi = Decimal("0.25"), Decimal(4)
        accum = hi-lo-(hi/lo).ln()
        for j in range(2, 72):
            moment = (lo**(1-j)-hi**(1-j))/(j-1)
            term = moment/Decimal(math.factorial(j))
            accum += (-1)**j * term
            if j == 70:
                upper = accum*mass**2
        lower = accum*mass**2
        return float(lower), float(upper-lower)


def momentum_grid(length, u_min):
    c = (2*math.pi/length)**2
    cutoff = math.ceil(math.sqrt(74/(u_min*c)))
    n = np.arange(cutoff+1)
    multiplicities = np.where(n == 0, 1, 2)
    first = cutoff+1
    tail = 2*math.exp(-c*u_min*first**2)/(-math.expm1(-c*u_min*(2*first+1)))
    return c*n**2, multiplicities, tail, 1+math.sqrt(math.pi/(c*u_min))


def section(lx, ly):
    # Direct periodic momentum eigenvalues; no use of the winding representation.
    a, b = .25, 4.
    kx, nx, tx, sx = momentum_grid(lx,a)
    ky, ny, ty, sy = momentum_grid(ly,a)
    missing_upper = (b-a)*math.exp(-a)*(tx*sy+ty*sx)/(12*a)
    nsteps = 8192
    u = np.linspace(a,b,nsteps+1)
    def heat(eigs, mult):
        return np.sum(np.exp(-u[:, None]*eigs[None, :])*mult[None, :],axis=1)
    values = np.exp(-u)*heat(kx,nx)*heat(ky,ny)/(12*u)
    h = (b-a)/nsteps
    s = float(h*(values[0]+values[-1]+4*sum(values[1:-1:2])+2*sum(values[2:-1:2]))/3)
    # Every term |d^4/du^4 (exp(-lambda*u)/u)| decreases with u.
    lam = 1+kx[:, None]+ky[None, :]
    deriv = sum(math.comb(4,j)*math.factorial(j)*lam**(4-j)/a**(j+1) for j in range(5))
    sup4 = np.sum(nx[:,None]*ny[None,:]*np.exp(-lam*a)*deriv)/12
    quadrature_upper = float((b-a)*h**4*sup4/180)
    return {"lengths_in_inverse_mass": [lx,ly], "ent_scalar": s,
            "momentum_tail_upper": missing_upper, "simpson_truncation_upper": quadrature_upper,
            "terms_per_axis_including_zero": [len(kx),len(ky)]}


def run():
    mh = 125
    xi_values = (0, 1/6, 1/4)
    moment, taylor_width = planar(mh)
    area_coeff = moment/(48*math.pi)
    area = 256/mh**2
    flat = area*area_coeff
    geometries = [section(16,16),section(2,128)]
    for geometry in geometries:
        induced = geometry["ent_scalar"]
        geometry["local_plane_entropy_same_area"] = flat
        geometry["shape_remainder"] = induced-flat
        geometry["curvature_and_entropy"] = [
            {"xi": xi, "local_inverse_G_shift_GeV2": (1-6*xi)*moment/(12*math.pi),
             "explicit_Wald": -6*xi*induced, "full_cone_susceptibility": (1-6*xi)*induced,
             "residue_if_only_local_Einstein_coefficient_transferred": (1-6*xi)*(induced-flat)}
            for xi in xi_values]
    # The rounded-down lower bound on the mass is enough for exponential decoupling.
    mass_col_lower = 1.0968e10
    cutoff_upper = 250
    log_rel = math.log10(6*(cutoff_upper**2-62.5**2)/moment)-(mass_col_lower/cutoff_upper)**2/math.log(10)
    difference = geometries[1]["ent_scalar"]-geometries[0]["ent_scalar"]
    assert difference > sum(g["simpson_truncation_upper"]+g["momentum_tail_upper"] for g in geometries)
    assert taylor_width < 1e-48 and log_rel < -8e14
    return {"mass_GeV": mh, "proper_time_inverse_energy_endpoints_GeV": [62.5,250],
            "I_GeV_squared": moment, "taylor_even_odd_width_GeV_squared": taylor_width,
            "plane_ent_per_area_GeV_squared": area_coeff, "transverse_area_GeV_minus2": area,
            "periodic_sections": geometries, "equal_area_plain_entropy_difference": difference,
            "six_real_heavy_modes_log10_band_relative_upper": log_rel}


def close(left,right):
    if isinstance(left,dict):
        return left.keys() == right.keys() and all(close(v,right[k]) for k,v in left.items())
    if isinstance(left,list):
        return len(left) == len(right) and all(close(x,y) for x,y in zip(left,right))
    return math.isclose(left,right,rel_tol=1e-10,abs_tol=6e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    options = parser.parse_args()
    result = run()
    output = HERE/"independent_results.json"
    if options.write:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if options.check or not options.write:
        assert close(result,json.loads(output.read_text(encoding="utf-8")))
    print("2857 independent one-loop and periodic momentum audit passed")
