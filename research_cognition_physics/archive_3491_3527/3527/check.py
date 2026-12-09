"""Single-charge radial susceptibility and finite-field spectroscopy of two quantum dots."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
ENERGY = DATA["confinement_meV"]
MASS = DATA["mass_fraction"] * DATA["electron_mass_kg"]
HBAR = DATA["hbar_Js"]
ELECTRON = DATA["charge_abs_C"]
OMEGA = ENERGY * 1e-3 * ELECTRON / HBAR
FIELD_UNIT = 2 * MASS * OMEGA / ELECTRON


def bessel_roots(count):
    x, w = np.polynomial.legendre.leggauss(DATA["quadrature_order"])
    angles = (x + 1) * math.pi / 2
    def value(z):
        return w @ np.cos(z * np.sin(angles)) / 2
    roots = []
    for n in range(1, count+1):
        a, b = (n - .26)*math.pi, (n - .20)*math.pi
        sign = np.sign(value(a))
        assert sign * value(b) < 0
        for _ in range(48):
            m = (a+b)/2
            if sign * value(m) > 0:
                a = m
            else:
                b = m
        roots.append((a+b)/2)
    return np.array(roots)


class Disk:
    def __init__(self, zeros):
        self.fraction = (1 - 2/zeros[0]**2)/3
        self.weight = 1/self.fraction
        self.energy = self.fraction * zeros[:-1]**2 / 2
        self.next_energy = self.fraction * zeros[-1]**2 / 2
        a = zeros[:-1]
        diff = a[:, None]**2 - a[None, :]**2
        np.fill_diagonal(diff, 1.)
        x = 8*a[:, None]*a[None, :] / diff**2
        np.fill_diagonal(x, (1-2/a**2)/3)
        self.x = x * self.weight
        self.suscept = 2 * self.x[0, 1:]**2 / (self.energy[1:]-self.energy[0])
        self.tail_bound = 2*(self.weight - np.sum(self.x[0]**2))/(self.next_energy-self.energy[0])
        assert self.tail_bound >= 0
        assert abs(self.x[0, 0]-1) < 1e-14

    def field_shift(self, field):
        t = (field/FIELD_UNIT)**2 / 2
        eig = np.linalg.eigvalsh(np.diag(self.energy)+t*self.x)[0]
        # Complement starts above the next disk level since t X is positive.
        err = (t*self.weight/2)**2 / (self.next_energy-eig)
        return ENERGY*(eig-self.energy[0]), ENERGY*err


def oscillator_shift(b):
    x = b/FIELD_UNIT
    return ENERGY*x*x/(math.sqrt(1+x*x)+1)


def polar_exchanges(disk):
    """Real radial bonds and azimuthal arc bonds; select exact angular sector j=0."""
    n = DATA["polar_radial_cells"]
    radius = math.sqrt(disk.weight)
    h = radius / n
    r = (np.arange(n)+.5)*h
    weights = r*h
    raw = np.zeros((n,n))
    for i in range(n-1):
        bond = (i+1)*h/(2*h)
        raw[i,i] += bond
        raw[i+1,i+1] += bond
        raw[i,i+1] = raw[i+1,i] = -bond
    raw[-1,-1] += radius/h
    rad = raw/np.sqrt(weights[:,None]*weights[None,:])
    e, v = np.linalg.eigh(rad)
    x = v.T @ (r[:,None]**2 * v[:,0:1])
    chi = np.sum(2*x[1:,0]**2/(e[1:]-e[0]))
    moment6 = np.sum(v[:,0]**2*r**6)
    rows = []
    for m in DATA["azimuthal_arcs"]:
        angle = 2*math.pi/m
        def shift(field):
            phase = field/FIELD_UNIT * r**2*angle
            azimuth = 2*np.sin(phase/2)**2/(r**2*angle**2)
            return np.linalg.eigvalsh(rad+np.diag(azimuth))[0]-e[0]
        def finite_chi(s):
            return -(2*shift(2*s)-8*shift(s))/(3*(s/FIELD_UNIT)**4)
        apparent = chi + angle**2*moment6/3
        # Extrapolate two independent small field stencils; direct diagonalizations.
        hfield = .25
        observed = (4*finite_chi(hfield/2)-finite_chi(hfield))/3
        assert abs(observed-apparent)<3e-5
        rows.append({"arcs":m,"actual_sites":m*n,"actual_bonds":m*(2*n-1),
                     "largest_azimuthal_hopping_meV": ENERGY/(2*r[0]**2*angle**2),
                     "apparent_chi":apparent,"finite_field_extrapolation":observed,
                     "at_1T_stencil_meV":ENERGY*(2*shift(2)-8*shift(1))})
    return {"radial_chi":chi,"mean_r2":x[0,0],"mean_r6":moment6,"rows":rows}


def compute():
    n = DATA["disk_radial_modes"]
    zeros = bessel_roots(n+1)
    disk = Disk(zeros)
    coarse = Disk(zeros[:DATA["coarse_radial_modes"]+1])
    # Independent normalized radial wavefunctions check signs and normalization.
    u, w = np.polynomial.legendre.leggauss(100)
    u, w = (u+1)/2, w/2
    th, tw = np.polynomial.legendre.leggauss(96)
    th = (th+1)*math.pi/2
    arg = zeros[:4,None,None]*u[None,:,None]*np.sin(th)
    modes = np.sum(np.cos(arg)*tw, axis=-1)/2
    j1 = np.sum(np.sin(zeros[:4,None]*np.sin(th))*np.sin(th)*tw, axis=-1)/2
    modes = math.sqrt(2)*modes/j1[:,None]
    integ = (modes*(w*u**3)) @ modes.T * disk.weight
    assert np.max(abs(integ-disk.x[:4,:4])) < 2e-12
    rb = math.sqrt(HBAR/(MASS*OMEGA))
    susceptibility = float(sum(disk.suscept))
    values = []
    for b in DATA["stencil_steps_T"]:
        a, ea = disk.field_shift(b)
        d, ed = disk.field_shift(2*b)
        stencil = 2*d-8*a
        ref = 2*oscillator_shift(2*b)-8*oscillator_shift(b)
        ecoarse = 2*coarse.field_shift(2*b)[0]-8*coarse.field_shift(b)[0]
        error = 2*ed+8*ea
        values.append({"b_T": b, "parabolic_shift_at_b_meV": oscillator_shift(b),
            "disk_shift_at_b_meV": a, "parabolic_difference_meV": ref,
            "disk_difference_meV": stencil, "disk_truncation_bound_meV": error,
            "coarse_fine_difference_meV": abs(stencil-ecoarse),
            "disjoint_per_field_budget_microeV": (abs(ref-stencil)-error)*1000/32})
    ewin = DATA["window_meV"]
    cross = FIELD_UNIT*(ENERGY/ewin-ewin/ENERGY)/2
    xf = DATA["text_visibility_T"]/FIELD_UNIT
    chi = HBAR/OMEGA**3
    return {"scale": {"field_unit_T": FIELD_UNIT, "oscillator_rms_nm": rb*1e9,
              "matched_disk_radius_nm": rb*1e9*math.sqrt(disk.weight),
              "common_I_kg_m2": HBAR/OMEGA, "parabolic_chi_Kg_m2_s2": chi,
              "parabolic_B2_meV_per_T2": ENERGY/(2*FIELD_UNIT**2),
              "parabolic_B4_meV_per_T4": -ENERGY/(8*FIELD_UNIT**4)},
            "disk": {"chi_over_parabolic": susceptibility, "upper_error_chi_ratio": disk.tail_bound,
              "first_radial_gap_meV": ENERGY*(disk.energy[1]-disk.energy[0]),
              "first_radial_strength_over_parabolic": disk.x[0,1]**2,
              "first_radial_share_of_truncated_chi": disk.suscept[0]/susceptibility,
              "first_excitation_radial_parabolic_meV": 2*ENERGY},
            "finite_field": values, "finite_arc_exchange": polar_exchanges(disk),
            "published_window_check": {"predicted_3meV_cross_T": cross,
             "predicted_angular_gap_at_4T_meV": ENERGY/(math.sqrt(1+xf*xf)+xf),
             "published_text_visibility_T": DATA["text_visibility_T"]}}


def normalize(obj):
    if isinstance(obj, dict):
        return {k: normalize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize(v) for v in obj]
    if isinstance(obj, (np.floating,float)):
        return float(format(obj, ".10g"))
    return obj


def compatible(a,b):
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(compatible(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compatible(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-13) if abs(a)>1e-20 else math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = HERE/"results.json"
    actual = normalize(compute())
    if args.check:
        assert compatible(actual,json.loads(path.read_text(encoding="utf-8")))
        print("3527 OK")
    else:
        path.write_text(json.dumps(actual,indent=2)+"\n",encoding="utf-8")
