"""Finite-bin check of pressure gravitation in a conserved massive momentum shell.

No nuclear rates or abundance measurements enter this independent calculation.
"""
import argparse
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")


def spectrum(u):
    return u*math.hypot(1, u)


def simpson(function, low, high, panels=512):
    h = (high-low)/panels
    middle = math.fsum((4 if j % 2 else 2)*function(low+j*h)
                       for j in range(1, panels))
    return h*(function(low)+middle+function(high))/3


def mixed(u, chi):
    return (1+chi)*spectrum(u)/2 + (1-chi)*math.asinh(u)/2


def primitive_average(function, low, high):
    return (function(high)-function(low))/(high-low)


def bin_moments(u, width):
    low, high = u*(1-width), u*(1+width)
    f = primitive_average(lambda t: math.hypot(1,t)**3/3, low, high)
    s = primitive_average(lambda t: t*math.asinh(t)-math.hypot(1,t), low, high)
    assert abs(f - simpson(spectrum, low, high)/(high-low)) < 2e-13
    assert abs(s - simpson(math.asinh, low, high)/(high-low)) < 2e-13
    return [1., u, u*u*(1+width**2/3), f, s]


def determinant(matrix):
    dim = len(matrix)
    signed = []
    for p in itertools.permutations(range(dim)):
        inversions = sum(p[i] > p[j] for i in range(dim) for j in range(i+1, dim))
        signed.append((-1)**inversions*math.prod(matrix[i][p[i]] for i in range(dim)))
    return math.fsum(signed)


@lru_cache(maxsize=1024)
def plasma(temperature, panels, cutoff):
    """Ideal photons, e+/e- at zero chemical potential, three decoupled nu."""
    t = temperature
    energy = pressure = cv = 0.
    for i in range(panels+1):
        y = cutoff*i/panels
        e = math.hypot(y,1/t)
        occ = 1/(math.exp(e)+1)
        weight = (1 if i in (0,panels) else 4 if i%2 else 2) * y*y * occ
        energy += weight*e
        pressure += weight*y*y/(3*e)
        cv += weight*e*e*(1-occ)
    fac = 2/math.pi**2 * cutoff/(3*panels)
    photon = math.pi**2*t**4/15
    rho = photon + t**4*fac*energy
    p = photon/3 + t**4*fac*pressure
    cv = 4*photon/t + t**3*fac*cv
    entropy = (rho+p)/t
    a = entropy**(-1/3)
    t_nu = t*(entropy/(2*math.pi**2*t**3/45*5.5))**(1/3)
    rho_nu = 7*math.pi**2/40*t_nu**4
    return a,rho+rho_nu,rho-3*p,cv/(3*entropy)


def thermal_window(t_lo, t_hi, panels, cutoff, time_panels):
    def integrand(v):
        a, _, trace, slope = plasma(math.exp(v),panels,cutoff)
        return a*a*trace*slope

    at_lo,rlo,_,_ = plasma(t_lo,panels,cutoff)
    at_hi,rhi,_,_ = plasma(t_hi,panels,cutoff)
    igr = at_hi**2*rhi-at_lo**2*rlo
    trace = simpson(integrand,math.log(t_lo),math.log(t_hi),time_panels)
    return 1+trace/igr


def calculate():
    centers = [.25, .5, 1., 2., 4.]
    width = .01
    bins = [bin_moments(u, width) for u in centers]
    normalized = [[val/row[3] for val in row] for row in bins]
    weights = []
    for dropped in range(len(bins)):
        remaining = [row[:4] for i, row in enumerate(normalized) if i != dropped]
        weights.append((-1)**dropped*determinant(remaining))
    norm = sum(abs(w) for w in weights)
    weights = [w/norm for w in weights]
    if weights[0] < 0:
        weights = [-w for w in weights]
    moment = [sum(w*row[j] for row,w in zip(normalized,weights)) for j in range(5)]
    assert max(abs(v) for v in moment[:4]) < 1e-11
    kappa = moment[4]/2
    variance_free_width = .0008
    assert kappa > 2*variance_free_width

    point = []
    for u in centers:
        for chi in (0., .35, 1.):
            integration = simpson(lambda v: math.hypot(1,v)+chi*v*v/math.hypot(1,v),
                                  0.,u)
            assert abs(integration-mixed(u,chi)) < 1e-9
        eta = (1-math.asinh(u)/spectrum(u))/2
        point.append({"u":u, "w": u*u/(3*(1+u*u)), "history_eta":eta,
                      "instantaneous_constant_w_eta": u*u/(1+2*u*u)})
    central_ratio = (1+bins[1][4]/bins[1][3])/(1+bins[3][4]/bins[3][3])
    tolerance = .01
    gain = (1+tolerance)/(1-tolerance)
    two_bin = {"chi_zero_ratio": central_ratio, "chi_one_ratio": 1.,
               "chi_zero_box": [central_ratio/gain, central_ratio*gain],
               "chi_one_box": [1/gain,gain]}
    assert two_bin["chi_zero_box"][0] > two_bin["chi_one_box"][1]
    # Changing common G / shell normalization, extra dust, radiation and integration
    # constant independently cannot change the null projection at chi=1.
    for gamma,dust,radiation,curvature in [(1,.2,.04,.08),(1.7,.5,-.01,.3)]:
        for chi in (0, .35, 1):
            samples = [gamma*((1+chi)/2+(1-chi)*r[4]/2) +
                       dust*r[1]+radiation*r[2]+curvature*r[0] for r in normalized]
            assert abs(sum(w*y for w,y in zip(weights,samples))
                       - gamma*(1-chi)*kappa) < 2e-11
    thermal = []
    for low,high in [(.15,.3),(1.,2.)]:
        coarse = thermal_window(low,high,384,48.,32)
        fine = thermal_window(low,high,768,56.,64)
        assert abs(fine-coarse) < 2e-7 and 1 < fine < 1.2
        thermal.append({"temperature_over_m_e": [low,high],
                        "chi0_over_half_GR_decrement":fine,
                        "refinement_abs_change":abs(fine-coarse)})
    return {
        "status": "Synthetic sensitivity test in homogeneous, conserved shell model",
        "primary_sources": ["https://doi.org/10.1103/PhysRevD.77.023515",
                            "https://doi.org/10.1140/epjc/s10052-018-5618-2",
                            "https://doi.org/10.1086/311375",
                            "https://arxiv.org/abs/hep-ph/0506164"],
        "ideal_electron_annihilation_windows": thermal,
        "cool_to_hot_double_ratio_for_chi_zero": (
            thermal[0]["chi0_over_half_GR_decrement"]
            /thermal[1]["chi0_over_half_GR_decrement"]),
        "relative_bin_halfwidth_in_u": width, "pointwise": point,
        "two_bins_known_contents_and_zero_integration_constant": two_bin,
        "five_bin_nuisance_null": {
            "bin_centers": centers, "weights_L1_one": weights,
            "moment_vector_C_dust_radiation_shell_asinh": moment,
            "coefficient_per_gamma_times_one_minus_chi": kappa,
            "absolute_per_bin_width_in_normalized_readout": variance_free_width,
            "chi0_chi1_disjoint_margin_for_unit_shell_strength":
                kappa-2*variance_free_width,
            "upper_limit_on_equal_halfwidth_for_disjoint_predictions": kappa/2,
        },
    }


def stable(value):
    if isinstance(value, float):
        return round(value, 11)
    if isinstance(value, list):
        return [stable(v) for v in value]
    if isinstance(value, dict):
        return {k:stable(v) for k,v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    calculated = stable(calculate())
    if args.write:
        OUT.write_text(json.dumps(calculated,indent=2)+"\n",encoding="utf-8")
    elif json.loads(OUT.read_text(encoding="utf-8")) != calculated:
        raise SystemExit("3023 stored independent results differ")
    else:
        print("3023 variable-pressure independent check OK")
