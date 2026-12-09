"""Leading equilibrated electric-dipole pair interaction next to a perfect conductor."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MP_ME = 1836.15267
A0 = 5.29177210544e-11
ALPHA = 4.5 * (1 + 1/MP_ME)**3 * A0**3
KB = 1.380649e-23
C = 299792458
HBAR = 1.054571817e-34
R = 25e-6
T = 300.
IMAGE = np.diag([-1.,-1.,1.])


def dyad(vector, k):
    d = np.linalg.norm(vector)
    n = vector/d
    z = k*d
    return np.exp(-z)/d**3 * ((3+3*z+z*z)*np.outer(n,n)-(1+z+z*z)*np.eye(3))


def green(sep, height, k):
    return dyad(np.array([sep,0.,0.]),k) + dyad(np.array([sep,0.,2*height]),k)@IMAGE


def static_shape(u):
    s = 1+u*u
    g = 6+6/s**3-2*(4+u*u)/s**2.5
    gp = 6*u*((6+u*u)*math.sqrt(s)-6)/s**4
    return g, gp


def envelope(z, degree):
    return math.exp(-2*z)*(1+z)**degree / (1-2**degree*math.exp(-2*z))


def calculate():
    thermal_length = HBAR*C/(2*math.pi*KB*T)
    y = R/thermal_length
    e_unit = KB*T*ALPHA**2/(2*R**6)
    f_unit = e_unit/R
    rows = []
    for u in (.5,1.,2.):
        g, gp = static_shape(u)
        h = R*u/2
        direct = np.sum(green(R,h,0.)**2)*R**6
        assert abs(g-direct)<2e-14
        def energy(x,height):
            return -KB*T*ALPHA**2/2*np.sum(green(x,height,0.)**2)
        def derivative(dx,dh):
            delta = R*1e-5
            return -(energy(R+dx*delta,h+dh*delta)-energy(R-dx*delta,h-dh*delta))/(2*delta)
        horizontal = -f_unit*(6*g+u*gp)
        normal = f_unit*2*gp
        assert abs(horizontal-derivative(1.,0.)) < 5e-8*f_unit
        assert abs(normal-derivative(0.,1.)) < 2e-9*f_unit
        first_ratio = 2*np.sum(green(R,h,1/thermal_length)**2)*R**6
        assert first_ratio <= 200*envelope(y,4)
        rows.append({"height_um":h*1e6,"u":u,"dimensionless_energy_magnitude":g,
                     "free_energy_J":-e_unit*g,"ratio_to_no_plate_pair_energy":g/6,
                     "inplane_force_on_right_atom_N":horizontal,
                     "ratio_to_no_plate_horizontal_force":horizontal/(-36*f_unit),
                     "vertical_force_on_both_atoms_N":normal,
                     "opposite_force_on_plate_N":-normal,"n1_energy_upper_in_energy_units":first_ratio})
    return {"electric_polarizability_volume_a0_3":ALPHA/A0**3,"R_um":R*1e6,"temperature_K":T,
            "thermal_length_um":thermal_length*1e6,"y":y,"energy_unit_J":e_unit,"force_unit_N":f_unit,
            "thermal_tail_energy_in_units_bound":200*envelope(y,4),
            "thermal_tail_either_force_in_units_bound":3200*envelope(y,5),
            "lifting_both_atoms_at_fixed_R_work_J":rows[-1]["free_energy_J"]-rows[0]["free_energy_J"],
            "geometries":rows}


def canonical(a):
    if isinstance(a,dict):
        return {k:canonical(v) for k,v in a.items()}
    if isinstance(a,list):
        return [canonical(v) for v in a]
    if isinstance(a,(float,np.floating)):
        return float(format(a,".10g"))
    return a


if __name__ == "__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    args=arg.parse_args()
    result=canonical(calculate())
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
        print("3529 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
