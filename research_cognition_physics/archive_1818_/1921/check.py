"""Direct 25-state spectrum versus exact Schur complement and same-edge return probes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_h(states, energies, hops, bound, price, extra):
    index = {label: i for i, label in enumerate(states)}
    h = np.zeros((len(states), len(states)), dtype=complex)
    for i, (n, site) in enumerate(states):
        flux = np.array([n+int(edge < site) for edge in range(3)])
        assert max(abs(flux)) <= bound
        assert all(flux[(v-1) % 3]-flux[v] == int(v == site)-int(v == 0) for v in range(3))
        bank = price*(bound**2-flux**2)
        assert np.all(bank >= 0)
        h[i, i] = energies[site] + extra*price*int(flux @ flux)
        next_label = (n+int(site == 2), (site+1) % 3)
        if next_label in index:
            j = index[next_label]
            h[j, i] = hops[site]
            h[i, j] = hops[site].conjugate()
    return h


def schur(energy, energies, hops, bound, price, extra):
    d0, d1, d2 = energies
    ns = np.arange(-bound, bound+1)
    h_eff = np.diag(d0 + 3*extra*price*ns**2).astype(complex)
    for j, n in enumerate(ns[:-1]):
        z1 = energy - d1 - extra*price*(3*n*n + 2*n + 1)
        z2 = energy - d2 - extra*price*(3*n*n + 4*n + 2)
        den = z1*z2 - abs(hops[1])**2
        h_eff[j, j] += abs(hops[0])**2*z2/den
        h_eff[j+1, j+1] += abs(hops[2])**2*z1/den
        phase_hop = np.prod(hops)/den
        h_eff[j+1, j] = phase_hop
        h_eff[j, j+1] = phase_hop.conjugate()
    return h_eff


def round_float(x):
    return round(float(x), 9)+0.0


def run():
    cfg = load(HERE/"inputs.json")
    parent = load(HERE/cfg["parent"])
    unit = parent["electric_energy_unit"]
    bound = math.isqrt(parent["reserve_energy_per_link"]//unit)
    ns = list(range(-bound,bound+1))
    d = len(ns)
    states = [(n,0) for n in ns] + [(n,j) for n in ns[:-1] for j in (1,2)]
    energies = cfg["site_costs"]
    hops = np.array(cfg["forward_edge_strengths"])*np.exp(1j*np.array(cfg["forward_edge_phases"]))
    h = make_h(states, energies, hops, bound, unit, 0)
    vals, vecs = np.linalg.eigh(h)
    cut = vals < 0
    assert sum(cut) == d
    v2 = abs(hops[0])**2 + abs(hops[2])**2
    gap = min(np.linalg.eigvalsh(h[d:,d:]))
    x = (math.sqrt(gap**2+4*v2)-gap)/2
    schur_zero = schur(0,energies,hops,bound,unit,0)
    low_error = x*v2/(gap*(gap+x))
    roots = vals[cut]
    assert max(abs(roots)) <= x
    static_errors = [min(abs(np.linalg.eigvalsh(schur_zero)-r)) for r in roots]
    assert max(static_errors) <= low_error
    for n, energy in enumerate(roots):
        projected = vecs[:d,n]
        exact = schur(energy,energies,hops,bound,unit,0)
        assert np.linalg.norm(exact @ projected - energy*projected) < 1e-12
    e = cfg["schur_sample_energy"]
    for extra in [0,cfg["residual_electric_coefficient"]]:
        sample = make_h(states,energies,hops,bound,unit,extra)
        explicit = sample[:d,:d] + sample[:d,d:] @ np.linalg.solve(e*np.eye(len(states)-d)-sample[d:,d:],sample[d:,:d])
        assert np.allclose(schur(e,energies,hops,bound,unit,extra),explicit)
    initial_ns = parent["initial_contiguous_circulations"]
    l = len(initial_ns)
    phi = math.pi/(l+1)
    clock = cfg["ramsey_time_in_hbar_over_energy_unit"]
    t = np.diag(np.ones(d-1),-1)
    rows = []
    for angle in (0, math.pi, math.pi/2):
        ket = np.zeros(len(states),complex)
        for j, n in enumerate(initial_ns):
            ket[ns.index(n)] = math.sqrt(2/(l+1))*math.sin((j+1)*phi)*np.exp(-1j*j*angle)
        weights = abs(vecs.conj().T @ ket)**2
        assert np.isclose(sum(weights), 1)
        rho_t = np.vdot(ket[:d], t @ ket[:d])
        moment = float(weights @ vals**3)
        base = abs(hops[0])**2*energies[1]+abs(hops[2])**2*energies[2]
        predicted = base+2*(np.prod(hops)*rho_t).real
        assert np.isclose(moment, predicted)
        loop_read = 1j*np.prod(hops)/abs(np.prod(hops))*rho_t
        assert np.isclose(moment,base+2*abs(np.prod(hops))*loop_read.imag)
        ret = weights @ np.exp(-1j*vals*clock)
        rows.append({"preparation_phase_over_pi":round_float(angle/math.pi),
                     "active_reference_quadrature":round_float(loop_read.imag),
                     "first_second_third_energy_moments":[round_float(weights@vals**k) for k in (1,2,3)],
                     "finite_time_imaginary_bright_probability":round_float((1+ret.imag)/2),
                     "all_source_spectral_probability":round_float(sum(weights))})
    # Flipping one single-edge phase is invisible to any two-site single-edge spectroscopy.
    other = hops.copy()
    other[2] *= np.exp(1j*cfg["competing_edge_phase"])
    rival = make_h(states,energies,other,bound,unit,0)
    assert np.allclose(np.linalg.eigvalsh(rival), vals)
    v, u = np.linalg.eigh(rival)
    ket = np.zeros(len(states),complex)
    for j,n in enumerate(initial_ns):
        ket[ns.index(n)] = math.sqrt(2/(l+1))*math.sin((j+1)*phi)
    weights = abs(u.conj().T@ket)**2
    assert abs(float(weights@v**3)-rows[1]["first_second_third_energy_moments"][2]) < 1e-8
    den0=energies[1]*energies[2]-abs(hops[1])**2
    return {"physical_states_and_home_band":[len(states),d], "intermediate_gap":round_float(gap),
            "spectral_low_window_bound_abs_energy":round_float(x),
            "full_low_energy_range":[round_float(roots[0]),round_float(roots[-1])],
            "static_schur_spectral_distance_bound_and_max_actual":
               [round_float(low_error),round_float(max(static_errors))],
            "zero_energy_ring_coefficient":round_float(abs(np.prod(hops))/den0),
            "leading_cubic_coefficient":round_float(abs(np.prod(hops))/(energies[1]*energies[2])),
            "home_probability_lower_bound_in_each_low_eigenvector":round_float(1/(1+v2/gap**2)),
            "registered_moments_and_finite_time_holdout":rows,
            "uncompensated_field_norm_at_registered_extra":
                round_float(3*bound**2*unit*cfg["residual_electric_coefficient"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    wire = json.dumps(result,indent=2)+"\n"
    path = HERE/"results.json"
    if args.check:
        assert load(path) == result
    else:
        path.write_text(wire,encoding="utf8")
    print("1921 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
