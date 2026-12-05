"""Resolve spin sectors, test complete return maps and compare independent thermal and recoil records."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def spin_matrices(twice_spin):
    dimension = twice_spin + 1
    spin = twice_spin / 2
    magnetic = np.arange(dimension) - spin
    raising = np.diag(np.sqrt((spin - magnetic[:-1]) * (spin + magnetic[:-1] + 1)), -1)
    return (raising + raising.T) / 2, (raising - raising.T) / (2j), np.diag(magnetic)


def sectors(left, right):
    coupling = sum(np.kron(a, b) for a, b in zip(spin_matrices(left), spin_matrices(right)))
    energies, basis = np.linalg.eigh(coupling)
    output = []
    for twice_total in range(abs(left-right), left+right+1, 2):
        eigenvalue = (twice_total*(twice_total+2) - left*(left+2) - right*(right+2)) / 8
        vectors = basis[:, np.isclose(energies, eigenvalue)]
        assert vectors.shape[1] == twice_total + 1
        output.append(vectors @ vectors.conj().T)
    assert np.allclose(sum(output), np.eye(coupling.shape[0]), atol=1e-12)
    return output


def operator_weights(projector, a, b):
    tensor = projector.reshape(a, b, a, b).transpose(0, 2, 1, 3).reshape(a*a, b*b)
    singular = np.linalg.svd(tensor, compute_uv=False)
    weights = singular[singular > 1e-10]**2
    return weights / sum(weights)


def teleport_check(d, b):
    """Contract the two travelling legs and Bell projection, then recover on the original near leg."""
    bell = np.eye(d) / np.sqrt(d)
    shift = np.roll(np.eye(d), 1, axis=0)
    phase = np.diag(np.exp(2j * np.pi * np.arange(d)/d))
    checks = 0
    for projector in sectors(d-1, b-1):
        for i in range(d):
            for j in range(d):
                correction = np.linalg.matrix_power(shift, i) @ np.linalg.matrix_power(phase, j)
                read = (correction @ bell).conj()
                local_map = np.einsum("aw,vw,vkij->akij", bell, read, projector.reshape(d,b,d,b))
                corrected = np.einsum("za,akij->zkij", correction, local_map).reshape(d*b, d*b)
                assert np.allclose(corrected, projector/d, atol=1e-12)
                checks += 1
    return {"dimensions": [d,b], "conditional_maps_checked": checks, "message_dimension": d*d}


def thermal_bright_fraction(exchange, beta):
    energies = np.array([-exchange, exchange/2])
    populations = np.array([2,4]) * np.exp(-beta * energies)
    return populations[0] / sum(populations)


def causal_readout():
    projectors = sectors(1,1)
    marginals = []
    for remote_bit in (0,1):
        state = np.diag(np.eye(4)[remote_bit])
        post = sum(proj @ state @ proj for proj in projectors)
        marginals.append(np.trace(post.reshape(2,2,2,2), axis1=1, axis2=3))
    distance = sum(abs(np.linalg.eigvalsh(marginals[1]-marginals[0])))/2
    assert np.isclose(distance, 0.5)
    return {"local_output_trace_distance":distance, "spacelike_worst_input_error_at_least":distance/2}


def thermal_force_freedom(beta):
    sigma_x, _, sigma_z = (2*matrix for matrix in spin_matrices(1))
    gap, omega, slope = 2.0, 1.5, 0.7
    def material(r, rotate, shift):
        angle = omega*r if rotate else 0
        hamiltonian = gap*(np.cos(angle)*sigma_z + np.sin(angle)*sigma_x)/2 + shift*r*np.eye(2)
        energies,basis = np.linalg.eigh(hamiltonian)
        weights = np.exp(-beta*(energies-energies[0]))
        rho = (basis * (weights/sum(weights))) @ basis.conj().T
        return hamiltonian, rho
    for r in (-0.3, 0, 0.6):
        _, fixed = material(r, False, 0)
        _, rotated = material(r, True, 0)
        _, shifted = material(r, True, slope)
        assert np.allclose(np.linalg.eigvalsh(fixed), np.linalg.eigvalsh(rotated))
        assert np.allclose(rotated, shifted)
    plus_x = np.array([1,1])/np.sqrt(2)
    step = 1e-5
    means = []
    for rotate, shift in ((False,0),(True,0),(True,slope)):
        force = -(material(step,rotate,shift)[0]-material(-step,rotate,shift)[0])/(2*step)
        means.append(float((plus_x @ force @ plus_x).real))
    assert np.allclose(means, [0, -gap*omega/2, -gap*omega/2-slope])
    return {"gap":gap,"rotation_per_position":omega,"scalar_slope":slope,
            "forces_in_same_plus_x_state":[round(value,8) for value in means]}


def spin_and_motion(cfg, mirror):
    hbar, mass, tau = (cfg[k] for k in ("hbar","reduced_mass","duration"))
    sigma, beta = cfg["rms_position"], cfg["beta"]
    k = mirror * cfg["phase_gradient"]
    theta = 2*np.pi/3
    a0, slope = hbar*theta/tau, hbar*k/tau
    count = cfg["grid_size"]
    limit = cfg["grid_halfwidth_in_rms"] * sigma
    x = np.linspace(-limit, limit, count, endpoint=False)
    p = hbar*2*np.pi*np.fft.fftfreq(count, d=x[1]-x[0])
    incident = np.exp(-x*x/(4*sigma*sigma))
    incident /= np.linalg.norm(incident)
    initial_ke = sum(abs(np.fft.fft(incident, norm="ortho"))**2 * p*p/(2*mass))
    all_ports = []
    for t in (-1, 0.5):
        row = []
        for y in (1, -1):
            # Bright (-1) exits the plus port at x=0.
            state = incident * (1+y*np.exp(-1j*(t*(theta+k*x)+theta)))/2
            density = abs(np.fft.fft(state, norm="ortho"))**2
            prob = sum(density)
            row.append({"prob": prob, "mean_p": sum(density*p)/prob,
                        "raw_delta_ke": sum(density*p*p/(2*mass))-prob*initial_ke})
            assert np.isclose(row[-1]["mean_p"], -hbar*k*t/2)
        assert np.isclose(sum(port["prob"] for port in row), 1)
        all_ports.append(row)
    weights = np.array([1/3, 2/3])
    v = np.exp(-0.5*(k*sigma*np.array([-1,0.5]))**2)
    signed = sum(weights[i]*y*row[j]["prob"]*row[j]["mean_p"]
                 for i,row in enumerate(all_ports) for j,y in enumerate((1,-1)))
    ke = sum(weights[i]*port["raw_delta_ke"] for i,row in enumerate(all_ports) for port in row)
    assert np.isclose(signed, hbar*k*sum(v)/6) and np.isclose(ke, (hbar*k)**2/(8*mass))
    r = cfg["clamp_offset"]
    occupations = [thermal_bright_fraction(a0+slope*z, beta) for z in (-r,r)]
    logits = np.log(np.array(occupations)/(1-np.array(occupations)))
    measured_slope = (logits[1]-logits[0])/(2*r)
    heldout = (2*beta/tau)*(all_ports[0][0]["mean_p"]-all_ports[1][0]["mean_p"])
    assert np.isclose(measured_slope, heldout)
    bright = thermal_bright_fraction(a0, beta)
    heat_mean = heat_momentum = 0
    for old, old_weight in zip((-1,0.5),weights):
        for i,(new,new_weight) in enumerate(zip((-1,0.5),(bright,1-bright))):
            heat = a0*(new-old)
            for port in all_ports[i]:
                weight = old_weight*new_weight*port["prob"]
                heat_mean += weight*heat
                heat_momentum += weight*heat*port["mean_p"]
    assert np.isclose(heat_mean, a0*(0.5-1.5*bright))
    assert np.isclose(heat_momentum, -a0*hbar*k*(0.25+0.75*bright)/2)
    return {"kappa":k, "spin_readout_rows_plus_minus": [[p0["prob"] for p0 in row] for row in all_ports],
            "sector_conditioned_impulses": [row[0]["mean_p"] for row in all_ports],
            "unpolarized_joint_y_times_p":signed, "unpolarized_added_kinetic_energy":ke,
            "thermal_bright_probability_at_clamps": occupations,
            "thermal_log_odds_slope":measured_slope, "recoil_prediction_of_slope":heldout,
            "thermal_bright_probability_at_center":bright, "mean_spin_heat_on_swap":heat_mean,
            "joint_stock_heat_times_final_momentum": heat_momentum}


def round_values(value):
    if isinstance(value, dict):
        return {k:round_values(v) for k,v in value.items()}
    if isinstance(value, list):
        return [round_values(v) for v in value]
    if isinstance(value, (float,np.floating)):
        return float(format(value, ".10g"))
    return value


def moving_wave_packet(cfg):
    """Exact finite square pulse with free relative motion throughout, evaluated in momentum space."""
    hbar, mass, tau = (cfg[k] for k in ("hbar","reduced_mass","duration"))
    width, k = cfg["rms_position"], cfg["phase_gradient"]
    spread = hbar/(2*width)
    momenta = np.linspace(-16*spread-abs(hbar*k), 16*spread+abs(hbar*k), cfg["grid_size"])
    packet = np.exp(-momenta**2/(4*spread**2))
    norm = np.linalg.norm(packet)
    idle = packet/norm * np.exp(-1j*momenta**2*tau/(2*mass*hbar))
    theta = 2*np.pi/3
    rows = []
    for t,sign in ((-1,1),(0.5,-1)):
        kick = hbar*k*t
        shifted = np.exp(-(momenta+kick)**2/(4*spread**2))/norm
        active = shifted*np.exp(-1j*(t*theta + tau*(momenta**2+momenta*kick+kick**2/3)/(2*mass*hbar)))
        plus = abs((idle+np.exp(-1j*theta)*active)/2)**2
        minus = abs((idle-np.exp(-1j*theta)*active)/2)**2
        mean = sum((plus+minus)*momenta)
        delta_ke = sum((plus+minus-abs(idle)**2)*momenta**2/(2*mass))
        vis = np.exp(-0.5*(t*k)**2*(width**2+(tau*spread/(2*mass))**2))
        expected = (1+sign*vis*np.cos(kick**2*tau/(12*mass*hbar)))/2
        assert np.isclose(sum(plus), expected) and np.isclose(mean, -kick/2)
        assert np.isclose(delta_ke, kick**2/(4*mass))
        rows.append({"sector_X":t,"plus_probability":sum(plus),"sector_impulse":mean,
                     "kinetic_energy_change":delta_ke,"mean_p_given_plus":sum(plus*momenta)/sum(plus)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    ranks = []
    for left,right in cfg["twice_spin_pairs"]:
        top = sectors(left,right)[-1]
        rank = len(operator_weights(top, left+1, right+1))
        assert rank == (min(left,right)+1)**2
        ranks.append({"twice_spins":[left,right], "maximal_sector_operator_rank":rank})
    hyperfine = [operator_weights(p0, 3, 2) for p0 in sectors(2,1)]
    assert np.allclose(hyperfine[0], [1/3,2/9,2/9,2/9])
    assert np.allclose(hyperfine[1], [2/3,1/9,1/9,1/9])
    out = round_values({"highest_spin":ranks, "whole_map_tests":[teleport_check(*pair) for pair in cfg["teleport_local_dimensions"]],
                        "hyperfine_choi_probabilities":[row.tolist() for row in hyperfine],
                        "hyperfine_rank3_max_conditional_overlap":[sum(row[:3]) for row in hyperfine],
                        "causal_witness":causal_readout(),
                        "thermal_force_freedom":thermal_force_freedom(cfg["pulse"]["beta"]),
                        "signed_contact":[spin_and_motion(cfg["pulse"],s) for s in (1,-1)],
                        "finite_duration_free_motion":moving_wave_packet(cfg["pulse"])})
    if args.check:
        assert json.loads((HERE/"results.json").read_bytes()) == out
        print("2219 verified whole spin instruments, one-message cost, relative recoil and independent thermal slopes.")
    else:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
