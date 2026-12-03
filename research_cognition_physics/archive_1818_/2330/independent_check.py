"""All ten pair contacts on five stations, with self shifts and an all-shell gap bound."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    a = np.asarray(x)
    if a.ndim:
        return [rounded(i) for i in a]
    return float(f"{float(a):.9g}") if abs(float(a))>1.e-15 else 0.


def local_quadrature(order, width, length, potential):
    """Direct Gaussian integrals after averaging only over the second ground state."""
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    x,y = np.meshgrid(nodes*np.sqrt(2),nodes*np.sqrt(2),indexing="ij")
    gs = np.outer(weights,weights)/np.pi
    # Leave the first oscillator coordinate unintegrated after convolving the second.
    ell2 = length**2 + width**2/4
    v = 4*potential*(length**2/ell2)*np.exp(-width**2*(x*x+y*y)/(8*ell2))
    return np.sum(gs*v), np.sum(gs*v*((x*x-y*y)/2)**2), np.sum(gs*v*(x*y)**2)


def evaluate():
    opts = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old = json.loads((HERE/opts["previous_chain_assumptions"]).read_text(encoding="utf8"))
    width = opts["local_zero_point_rms"]
    length = opts["range_in_zero_point_rms"]*width
    amp = opts["four_identical_pair_amplitude_in_paid_gap"]
    sites = old["sites"]
    assert sites == 5
    distance = length*opts["axial_distances_over_range"][0]
    a = length**2 + width**2/2
    gamma = width**2/(4*a)
    d = np.arange(1,sites)
    pair = amp*np.exp(-.5*(d*distance/length)**2)
    vacuum = 4*pair*length**2/a
    hops = vacuum*gamma**2
    local = vacuum*((1-gamma)**2-1)
    for k,v in enumerate(pair):
        vac, plus, cross = local_quadrature(16,width,length,v)
        np.testing.assert_allclose([vac,plus-vac,cross-vac],[vacuum[k],local[k],local[k]],
                                   atol=1.e-16,rtol=2.e-11)
    matrix = np.zeros((sites,sites))
    for i in range(sites):
        for j in range(i+1,sites):
            k = j-i-1
            matrix[i,j] = matrix[j,i] = hops[k]
            matrix[i,i] += local[k]
            matrix[j,j] += local[k]
    eigen, modes = np.linalg.eigh(matrix)
    residues = modes[0,:]*modes[-1,:]
    assert np.allclose(abs(modes[0,:]),abs(modes[-1,:]))
    tangents = (matrix-np.diag(np.diag(matrix)))[0,1:]
    assert np.allclose(tangents,hops)
    # This bound is exact on the full oscillator Hilbert space, independent of projection.
    v_bound = float(np.dot(sites-d,4*pair))
    assert 0 < v_bound < .01
    upper_old_target = old["target_energies_in_gap_units"][1]
    halfwidth = old["band_halfwidth"]
    old_lower = upper_old_target - halfwidth
    old_upper = upper_old_target + halfwidth
    # Bare total energies differ by integer multiples of hbar*omega = epsilon/2.
    margin = min(old_lower-(1+v_bound),1.5-v_bound-old_upper)
    assert margin>0
    # Positive physical V also bounds the separate ground energy and excited shifts.
    assert np.max(abs(eigen))<=v_bound
    samples = old["window_length"]
    dt = old["time_step_in_inverse_gap"]
    times = [dt*(samples-1),dt*(2*samples-2)]
    transfer = [abs(residues@np.exp(-1j*t*eigen)) for t in times]
    # For the transition-frequency cluster about 1 only, the old finite filter at 1.12.
    dist = upper_old_target-1-v_bound
    window_leak = 1/(samples*np.sin(dt*dist/2))**2
    # Schur complement shell displacement per level, in even local parity.
    shell_error = (v_bound/2)**2/(1-v_bound)
    # Second/first and third/first are fixed together for a single isotropic range.
    rho = hops[1]/hops[0]
    assert np.isclose(hops[2]/hops[0],rho**(8/3))
    assert np.isclose(hops[3]/hops[0],rho**5)
    diff = abs(matrix[2,2]-matrix[0,0])/hops[0]
    assert np.isclose(diff,abs(local[0]/hops[0])*(1+rho-rho**(8/3)-rho**5))
    return {
        "round":2330,"all_pairs":sites*(sites-1)//2,"local_self_shift_per_hop":rounded(local[0]/hops[0]),
        "h_by_distance_in_gap":rounded(hops),"h_over_nearest":rounded(hops/hops[0]),
        "ground_energy_first_order_in_gap":rounded(np.dot(sites-d,vacuum)),
        "station_shifts_relative_to_ground_in_nearest_hops":rounded(np.diag(matrix)/hops[0]),
        "edge_to_center_detuning_in_nearest_hops":rounded(diff),
        "energies_minus_one_in_nearest_hops_first_order":rounded(eigen/hops[0]),
        "mode_residues_endpoint_to_endpoint_first_order":rounded(residues),
        "minimum_adjacent_splitting_in_gap_first_order":rounded(min(np.diff(eigen))),
        "individual_level_even_shell_schur_error_bound_in_gap":rounded(shell_error),
        "nominal_resolution_2pi_over_2048_in_gap":rounded(2*np.pi/(samples*dt)),
        "first_order_amplitude_at_times_in_inverse_gap":rounded(np.column_stack((times,transfer))),
        "all_shell_positive_potential_upper_bound_in_gap":rounded(v_bound),
        "old_second_band_from_2328":rounded([old_lower,old_upper]),
        "strict_all_shell_transition_free_margin_of_old_band_in_gap":rounded(margin),
        "finite_filter_max_gain_for_around_one_cluster_at_old_second_center":rounded(window_leak),
        "actual_cold_chain_implemented_or_measured":False
    }


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(evaluate(),indent=2,allow_nan=False)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=raw:
            raise SystemExit("2330 independent results mismatch")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2330 independent",sha256(raw).hexdigest()[:12])
