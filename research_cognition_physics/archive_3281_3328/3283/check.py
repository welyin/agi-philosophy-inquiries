"""Single-charge auxiliary ring trace, positive transfer and a finite open-box certificate."""
import argparse
from itertools import combinations
import json
from math import exp, expm1, isclose, log1p, pi, prod
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def log_weight(phases, beta, sites):
    # One representative per ring momentum. Work with shifted energies and log-sum-exp.
    first = -(sites//2)
    z = 2*pi*np.arange(first, first+sites) + np.asarray(phases)[..., None]
    exponents = -2*beta*(sites*np.sin(z/(2*sites)))**2
    return np.logaddexp.reduce(exponents, axis=-1)


def resolved_ring(sites, beta, cfg):
    z = beta*sites**2
    test_angles = cfg["test_total_phases"]
    for phi in test_angles:
        # Put the given flux on a single edge in the actual unit-charge tight-binding matrix.
        shift = np.roll(np.eye(sites, dtype=complex), 1, axis=0)
        shift[0,-1] *= np.exp(1j*phi)
        h = z*(np.eye(sites)-(shift+shift.conj().T)/2)
        actual_trace = np.logaddexp.reduce(-np.linalg.eigvalsh(h))
        assert abs(actual_trace-log_weight(phi,beta,sites)) < 1e-9
    angles = np.linspace(-pi, pi, cfg["angle_grid_size"], endpoint=False)
    density = np.exp(log_weight(angles,beta,sites))
    arguments = 2*pi*np.arange(cfg["bessel_quadrature_size"])/cfg["bessel_quadrature_size"]
    bessel_density = np.exp(-2*z*np.sin(arguments/2)**2)
    rows = {}
    for n in cfg["electric_harmonics"]:
        lamb = float(np.dot(density, np.cos(n*angles))/density.sum())
        bessel = float(np.dot(bessel_density, np.cos(n*sites*arguments))/bessel_density.sum())
        assert 0 < lamb <= 1 and abs(lamb-bessel) < 1e-12
        rows[str(n)] = {"temporal_transfer": lamb, "Villain": exp(-n*n/(2*beta))}
    # Further Gaussian images at phi=pi change log V by less than exp(-4*pi^2*beta).
    villain_pi = -beta*pi*pi/2 + np.log(2.)
    return {"harmonics": rows, "log_weight_ratio_at_pi": float(log_weight(pi,beta,sites)-villain_pi)}


def face_certificate(beta, sites, a):
    assert pi < a < pi*sites
    c = 2*beta/pi**2
    # In either tail the (j+1)-st image differs in |x| by 2*pi.
    tail = 2*exp(beta*pi*pi/2-c*a*a)/(1-exp(-c*((a+2*pi)**2-a*a)))
    core = beta*a**4/(24*sites**2)
    assert 0 <= tail < 1
    # 1-tail <= w/V <= exp(core)+tail. Avoid rounding exp(core) to unity.
    return core, tail, core + log1p(tail*exp(-core))-log1p(-tail)


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["villain_inputs"])
    gaussian = read(cfg["villain_results"])
    dims, beta = old["box_vertex_counts_xyzt"], old["beta"]
    sites = cfg["certified_ring_sites"]
    faces = sum(prod(dims[i]-int(i in axes) for i in range(4)) for axes in combinations(range(4),2))
    core, tail, osc = face_certificate(beta,sites,cfg["core_cutoff_in_pi"]*pi)
    all_osc = faces*osc
    difference = expm1(all_osc)
    pad = cfg["printed_source_padding"]
    loops_error = difference+gaussian["relative_W_error_upper"]+pad
    source = {}
    for r, entries in gaussian["forces"].items():
        row = entries["by_T"][str(cfg["source_time_extent"])]
        loops = row["gaussian_loop_expectations_R_T__R_Tp1__Rp1_T__Rp1_Tp1"]
        log_error = -sum(log1p(-loops_error/value) for value in loops)+pad
        center = row["creutz_gaussian"]
        assert center > log_error
        source[r] = {"gaussian_center": center, "absolute_error_upper": log_error,
                     "interval": [center-log_error, center+log_error]}
    flux = {}
    flux_error = difference + gaussian["absolute_flux_covariance_error_upper"] + pad
    for d,row in gaussian["flux"].items():
        center = row["sin_flux_covariance_gaussian"]
        assert center > flux_error
        flux[d] = [center-flux_error, center+flux_error]
    return {
        "small_single_charge_rings": {str(m):resolved_ring(m,beta,cfg) for m in cfg["small_rings"]},
        "uniform_certificate": {"beta": beta, "core_log_excess": core, "relative_tail_upper": tail,
                                "one_face_log_oscillation_upper": osc, "all_faces_log_oscillation_upper": all_osc,
                                "bounded_observable_absolute_error_upper": difference},
        "resources": {"four_dimensional_faces": faces, "orbitals_per_face": sites,
                      "orbital_occurrences_all_faces": faces*sites, "t_times_trace_interval": beta*sites**2/2},
        "matched_creutz_at_source_T": source, "matched_sine_flux_covariances": flux,
    }


def compatible(a, b):
    if isinstance(a, dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(compatible(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return len(a)==len(b) and all(compatible(v,w) for v,w in zip(a,b))
    if isinstance(a, int):
        return a==b
    return isclose(a,b,rel_tol=4e-9,abs_tol=1e-85)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = calculate()
    if args.check:
        assert compatible(report, read("results.json"))
        print("3283 flux-threaded auxiliary traces, temporal Bessel transfer and source bounds verified")
    else:
        (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
