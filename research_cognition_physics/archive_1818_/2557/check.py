"""Check published peak contrasts, full-array bounds and the phase-pair readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INS = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def lattice_cap(radius):
    # Triangular coordinates (m,n), Kagome omits odd/odd. The corner (0,0)
    # represents every site up to the space group. The disk tail is an upper bound.
    mmax = 2 * radius
    inside = []
    for m in range(-mmax, mmax+1):
        for n in range(-mmax, mmax+1):
            distance2 = m*m + m*n + n*n
            if not (m % 2 and n % 2) and 0 < distance2 < radius**2:
                inside.append(1 / distance2**3)
    tail = 2 * (1+1/(2*radius))**6 / (radius-.5)**4
    return sum(inside), sum(inside)+tail


def algebra_check():
    """A non-product input on a four-site subarray; no imitation of reader data."""
    positions = np.array([[0,0],[1,0],[.5,math.sqrt(3)/2],[2,0]])
    sites = len(positions)
    dims = 2**sites
    occupations = np.array([[(j >> k) & 1 for k in range(sites)] for j in range(dims)])
    layout = np.array([1,0,1,0])
    detuning = -2.3 + layout
    diagonal = occupations @ detuning
    pair_energy = np.zeros(dims)
    for j in range(sites):
        for k in range(j):
            coupling = 2.92 / np.linalg.norm(positions[j]-positions[k])**6
            pair_energy += coupling*occupations[:,j]*occupations[:,k]
    diagonal += pair_energy
    total_n = np.sum(occupations,axis=1)
    x = np.zeros((dims,dims))
    y = np.zeros((dims,dims), complex)
    for col in range(dims):
        for k in range(sites):
            row = col ^ (1 << k)
            x[row,col] = 1
            # Y=-i(|r><g|-|g><r|). Thus H=+Y gives Ndot=-X/2.
            y[row,col] = 1j if occupations[col,k] else -1j
    h = np.diag(diagonal) + .5*x
    coeff = np.arange(1, dims+1)
    psi = np.cos(.37*coeff) + 1j*np.sin(.52*coeff)
    psi /= np.linalg.norm(psi)
    def evolve(m,state,t):
        en, v = np.linalg.eigh(m)
        return v @ (np.exp(-1j*t*en)*(v.conj().T @ state))
    def phase_read(state,t):
        left = evolve(np.diag(diagonal)-.5*y,state,t)
        right = evolve(np.diag(diagonal)+.5*y,state,t)
        return (np.abs(left)**2 - np.abs(right)**2) @ total_n/(2*t)
    later = evolve(h,psi,.4)
    diff = np.abs(later)**2-np.abs(psi)**2
    x_difference = .5*(np.vdot(later,x@later)-np.vdot(psi,x@psi)).real
    assert abs(diff @ diagonal + x_difference) < 2e-13
    step = 1e-5
    x_probe = phase_read(later,step)-phase_read(psi,step)
    assert abs(x_difference-x_probe) < 0.0001
    virial_pred = -6*(diff @ (occupations @ detuning) + x_difference)
    assert abs(virial_pred-6*diff@pair_energy)<2e-12
    return {"diagonal_change":round(float(diff@diagonal),7),
            "exact_X_energy_change":round(x_difference,7),
            "probe_X_energy_change":round(float(x_probe),7),
            "virial_change_per_hbarOmega":round(float(virial_pred),7)}


def run():
    exp = INS["experimental"]
    p, q = exp["figure_4"]["entries"]
    ratio = q["numerical_peak"]/p["numerical_peak"]
    gain_residual = q["peak"]-ratio*p["peak"]
    independent_sigma = math.hypot(q["quoted_error"], ratio*p["quoted_error"])
    m = exp["methods"]
    a = m["quoted_blockade_radius_um"]/exp["figure_4"]["r_b_over_a"]
    v_nn = m["C6_over_2pi_MHz_um6"]/a**6
    omega_mhz = m["omega_over_2pi_MHz"]
    low, high = lattice_cap(INS["design"]["dimensionless_cutoff"])
    # On subsets of the full Kagome, pair shifts in [0, high*V_nn].
    # Nominal fields for masked and unmasked sites, full configuration domain.
    max_field = max(abs(-2.3+c+f) for c in (0,1) for f in (0,high*v_nn/omega_mhz))
    probe = 2*math.pi*omega_mhz*INS["design"]["probe_ns"]/1000
    double_err = 2*probe*(1+max_field)/4
    return {"geometry_peaks":{"predicted_d3_after_d2_gain":round(ratio*p["peak"],8),
                "heldout_residual":round(gain_residual,8),
                "residual_sigma_range_if_reported_errors_are_SD":[round(abs(q["quoted_error"]-ratio*p["quoted_error"]),8),
                                                                  round(q["quoted_error"]+ratio*p["quoted_error"],8)],
                "independent_fit_errors_sigma":round(independent_sigma,8)},
            "nominal_a_um":round(a,6), "pair_frequency_at_a_MHz":round(v_nn,8),
            "same_marginals_2a_pair_energy_gap_kHz":round(1000*v_nn/128,7),
            "same_marginals_2a_virial_gap_kHz":round(6000*v_nn/128,7),
            "kagome_shell_sum_bounds":[round(low,8),round(high,8)],
            "one_time_probe_error_per_atom_hbarOmega":round(double_err/2,8),
            "two_time_probe_error_per_atom_hbarOmega":round(double_err,8),
            "four_site_algebra_only":algebra_check()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    record = (json.dumps(run(), ensure_ascii=False, indent=2)+"\n").encode()
    out = HERE / "results.json"
    if parser.parse_args().check:
        if out.read_bytes()!=record:
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(record)
    print("2557 main",hashlib.sha256(record).hexdigest()[:12])
