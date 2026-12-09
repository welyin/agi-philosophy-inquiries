"""Finite-volume-normalized lattice kernel and certified thermal bounds, natural units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
SPEC = json.loads((HERE / CFG["spectrum_input"]).read_text(encoding="utf8"))
CLOCK = json.loads((HERE / CFG["thermal_clock_input"]).read_text(encoding="utf8"))
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def product(factors):
    result = np.array([[1.]])
    for op in factors:
        result = np.kron(result, op)
    return result


GAMMA = np.array([product([Z]*j + [pauli] + [I2]*(2-j))
                  for pauli in (X, Y) for j in range(3)]
                 + [product([Z]*3)])
ALPHA, ETA, BETA = GAMMA[:3], GAMMA[3:6], GAMMA[6]
IDENTITY = np.eye(8)


def mix(values, matrices):
    return np.einsum("i,ijk->jk", values, matrices)


def energy(p, b):
    kinetic = p if math.isinf(b) else 2*b*np.sin(p/(2*b))
    return math.sqrt(1 + kinetic @ kinetic)


def h(p, b):
    if math.isinf(b):
        return BETA + mix(p, ALPHA)
    return BETA + mix(b*np.sin(p/b), ALPHA) + mix(2*b*np.sin(p/(2*b))**2, ETA)


def vertex(start, k, pol, b):
    if math.isinf(b):
        return mix(pol, ALPHA)
    mid = (start+k/2)/b
    factors = pol*np.sinc(k/(2*np.pi*b))
    return mix(factors*np.cos(mid), ALPHA) + mix(factors*np.sin(mid), ETA)


def basis(n):
    cart = np.eye(3)[np.argmin(np.abs(n))]
    u = np.cross(n, cart)
    u /= np.linalg.norm(u)
    return [u, np.cross(n, u)]


def spin_sum(k1, k2, n, b):
    """Units m=1; unpolarized sum per Dirac copy of the full band."""
    w1, w2 = np.linalg.norm(k1), np.linalg.norm(k2)
    a = (k1+k2)/2
    lo, hi = CFG["radial_bracket_mass_units"]
    for _ in range(60):
        r = (lo+hi)/2
        if energy(r*n+a,b)+energy(r*n-a,b) > w1+w2:
            hi = r
        else:
            lo = r
    r = (lo+hi)/2
    p, l = r*n+a, r*n-a
    ep, el = energy(p,b), energy(l,b)
    assert abs(ep+el-w1-w2)<3e-15
    plus, minus = (IDENTITY+h(p,b)/ep)/2, (IDENTITY-h(l,b)/el)/2
    def resolvent(k, w):
        z = w-el
        return (z*IDENTITY+h(l+k,b))/(z*z-energy(l+k,b)**2)
    g1, g2 = resolvent(k1,w1), resolvent(k2,w2)
    norm2 = 0.0
    for e1 in basis(k1/w1):
        for e2 in basis(k2/w2):
            amp = (vertex(l+k1,k2,e2,b)@g1@vertex(l,k1,e1,b)
                   + vertex(l+k2,k1,e1,b)@g2@vertex(l,k2,e2,b))
            if math.isfinite(b):
                factors = e1*e2*np.sinc(k1/(2*np.pi*b))*np.sinc(k2/(2*np.pi*b))/b
                mid = r*n/b
                amp += mix(-factors*np.sin(mid),ALPHA)+mix(factors*np.cos(mid),ETA)
            norm2 += np.linalg.norm(plus@amp@minus)**2/8
    den1, den2 = 2*(ep*w1-p@k1), 2*(ep*w2-p@k2)
    x = 1/den1+1/den2
    continuum = 2*(den1/den2+den2/den1+4*x-4*x*x)/(4*ep*el)
    return norm2, continuum


def calculate():
    masses = SPEC["reference_electron_mass_MeV"]*np.array(SPEC["relative_masses"])
    bmin = SPEC["minimum_hopping_MeV"]/masses.max()
    alpha = CLOCK["fine_structure"]
    plo, phi = CFG["photon_energies_in_mass_units"]
    rlo = CFG["radial_bracket_mass_units"][0]
    block = (1-CFG["occupation_test"])/(1+CFG["occupation_test"])
    spin_lb = CFG["amplitude_norm_lower_in_inverse_mass_units"]
    cross = (4*np.pi*alpha)**2/(4*phi**2) * rlo**2*spin_lb**2/(2*np.pi)
    Tmin, Tmax = CLOCK["temperature_window_MeV"]
    bin_counts = (phi**3-plo**3)/(3*np.pi**2)*masses**3/np.expm1(phi*masses/Tmin)
    angle_fraction = np.diff(CFG["incoming_cosine_range"]).item()/2
    raw = 0.5*angle_fraction * bin_counts**2 * cross/masses**2
    H = math.sqrt(8*np.pi**3*CLOCK["rho_effective_dof_upper"]/90)*Tmax**2/CLOCK["planck_mass_unreduced_MeV"]
    nmax = np.pi*Tmax**3/4
    rate = raw.min()*block
    assert rate>3*H*nmax
    delay = nmax/(rate-3*H*nmax)
    K = raw.min()/(2*nmax)
    asym = K/(K+3*H)
    t99 = -math.log1p(-.99/asym)/(K+3*H)
    hbar = CLOCK["hbar_MeV_s"]
    bounds = {"v_sigma_times_m2_lower": cross, "masses_MeV": masses.tolist(),
              "per_copy_empty_event_density_lower_MeV4": raw.tolist(),
              "net_statistical_factor_lower":block, "H_upper_MeV":H,
              "all_underoccupied_duration_s":delay*hbar,"H_duration_upper":H*delay,
              "min_rate_fraction_for_one_percent_Hubble_time":
                  H*nmax*(3+1/CFG["deviation_budget_H_dt"])/rate,
              "common_shape_z99_duration_s":t99*hbar}
    rng = np.random.default_rng(3682)
    traces, errors, ratios = [], [], []
    for j in range(24):
        d, n = rng.normal(size=(2,3))
        d, n = d/np.linalg.norm(d), n/np.linalg.norm(n)
        u, v = basis(d)
        az = rng.uniform(0,2*np.pi)
        cosine = (-1.,-.9,rng.uniform(-1,-.9))[j%3]
        d2 = cosine*d + np.sqrt(1-cosine**2)*(u*np.cos(az)+v*np.sin(az))
        k1 = (plo,phi,rng.uniform(plo,phi))[j%3]*d
        k2 = (phi,plo,rng.uniform(plo,phi))[j%3]*d2
        nc, formula = spin_sum(k1,k2,n,math.inf)
        nb, _ = spin_sum(k1,k2,n,bmin)
        errors.append(abs(nc-formula))
        traces.append(math.sqrt(nb))
        ratios.append(nb/nc)
    assert max(errors)<1e-12 and min(traces)>spin_lb and H*delay<.01
    return {"round":3682, "certified_bounds":bounds,
            "numerical_check_only":{"points":len(traces), "smallest_sampled_RMS_times_m":min(traces),
                "largest_continuum_trace_error":max(errors),
                "sampled_lattice_to_continuum_intensity_range":[min(ratios),max(ratios)]}}


def compare(x,y,key=None):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k],k)
    else:
        np.testing.assert_allclose(x,y,rtol=2e-11,
                                   atol=4e-15 if key=="largest_continuum_trace_error" else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        compare(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3682 main checks passed")
    else:
        print(json.dumps(result,indent=2))
