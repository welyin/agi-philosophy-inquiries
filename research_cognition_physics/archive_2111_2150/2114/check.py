"""Parent-triggered mechanical response in the matter and work-register code of 2112."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def unitary(h, t):
    energies, modes = np.linalg.eigh(h)
    return (modes * np.exp(-1j * energies * t)) @ modes.conj().T


def weighted_norm(matrix, weights):
    return float(np.sum(abs(matrix) ** 2 * weights[None, :]))


def rectangle(cutoff, om, eta, nbar, g, theta, zeta, p):
    # The two active addresses include respectively the full and empty bank.
    # The inactive Q(p) block evolves freely at all times.
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    hp = om * np.diag(np.arange(cutoff) + .5)
    hc = hp - om * eta * (a + a.T)
    eye = np.eye(cutoff)
    tau = math.pi / (2 * g)
    dwell = theta / om
    plus = unitary(np.block([[hp, g*eye], [g*eye, hc]]), tau)
    minus = unitary(np.block([[hp, -g*eye], [-g*eye, hc]]), tau)
    left = minus[:cutoff, :cutoff] @ unitary(hp, dwell) @ plus[:cutoff, :cutoff]
    right = minus[:cutoff, cutoff:] @ unitary(hc, dwell) @ plus[cutoff:, :cutoff]
    dark = unitary(hp, dwell + 2*tau)
    w = (nbar/(1+nbar)) ** np.arange(cutoff)
    w /= w.sum()
    left = p*left + (1-p)*dark
    right = p*np.exp(1j*zeta)*right
    return {"coherent": weighted_norm(left+right, w),
            "unread_copy_of_site": weighted_norm(left, w)+weighted_norm(right, w)}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return 0.0 if abs(value) < 5e-9 else round(float(value), 8)
    return value


def calculate():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    for source in ("parent", "parent_receipt"):
        assert (HERE/data[source]).is_file()
    upstream = json.loads((HERE/data["parent_receipt"]).read_text(encoding="utf-8"))
    assert upstream["initial_atoms"] == 2
    assert upstream["parent_to_split_energy"] == data["trigger_gap"]
    assert upstream["two_prepaid_children_return_banks"] == data["packet_energy"]
    assert upstream["encoded_dimension_preserved_with_arbitrary_partner"] == 2
    supply = json.loads((HERE/"../../archive_2067_2110/2109/results.json").read_text(encoding="utf-8"))["buffer_and_routing"]
    for index, stock in enumerate(("fixed_kinetic_offsets", "enabled_two_packet_kinetic_exchange")):
        ready = upstream["original_four_packet_trials"][stock]["enough_for_both_working_children"]
        fixed = supply[stock]["best_two_packet_service_with_1_to_6_messages"][0]
        assert float(Fraction(ready)) == data["inventory_ready"]["routed"][index]
        assert float(Fraction(fixed)) == data["inventory_ready"]["two_named"][index]
    x1, x2 = data["clamp_x"]
    y1, y2 = data["joint_child_minus_parent_gap"]
    force = (y1-y2)/(x2-x1)
    assert abs(y1+force*x1) < 1e-15
    om, mass, nb = data["omega"], data["mass"], data["mean_thermal_quanta"]
    g = data["rabi_energy"]
    xzp = 1/math.sqrt(2*mass*om)
    eta = force*xzp/om
    d = force/(mass*om**2)
    tau = math.pi/(2*g)
    sigma = xzp*math.sqrt(2*nb+1)
    p = .5
    # Original logical P is not a one-dimensional known spin preparation.
    spin_y = np.array([[0,-1j],[1j,0]])
    proj = (np.eye(4)-np.kron(spin_y,spin_y))/2
    z2 = np.kron(np.eye(2),np.diag([1,-1]))
    assert np.linalg.matrix_rank(proj)==2 and np.linalg.norm(proj@z2@proj)<1e-13
    cuts = data["oscillator_cutoffs"]
    rows = {}
    worst_cutoff_change = 0.0
    for name, theta in [("half", math.pi), ("whole", 2*math.pi)]:
        phase = eta**2*(theta-math.sin(theta))
        contrast = math.exp(-(2*nb+1)*eta**2*(1-math.cos(theta)))
        displacement = d*(1-math.cos(theta))
        e1 = abs(eta)*om*tau*math.sqrt(2*nb+1)
        error = e1+abs(eta)*om*tau*math.sqrt(2*nb+1+16*eta**2*math.sin(theta/2)**2)
        quadratures = {}
        for label,zeta in [("zero", 0),("minus_quarter", -math.pi/2)]:
            ideal = p**2+(1-p)**2+2*p*(1-p)*contrast*math.cos(phase+zeta)
            sims = [rectangle(n, om, eta, nb, g, theta, zeta, p) for n in cuts]
            for k in sims[0]:
                worst_cutoff_change=max(worst_cutoff_change,abs(sims[0][k]-sims[1][k]))
            assert abs(sims[-1]["coherent"]-ideal)<error
            assert abs(sims[-1]["unread_copy_of_site"]-.5)<error
            quadratures[label]={"ideal":ideal,"copied_ideal":.5,"finite_rectangle":sims[-1]}
        rows[name]={"theta":theta,"time":theta/om,"phase":phase,"visibility":contrast,
                    "active_relative_displacement":displacement,"active_extra_Hp_energy":force*displacement,
                    "two_pulse_probability_error_bound":error,"parent_return_quadratures":quadratures}
    def tail(center):
        return math.erfc((data["position_threshold"]-center)/(math.sqrt(2)*sigma))/2
    a0,a1 = tail(0),tail(2*d)
    half_survey = {"inactive":a0,"active":a1,"phi_pi_over_3":(a0+3*a1)/4,
                   "phi_pi":a0,"difference":.75*(a1-a0),"per_setting_first_pulse_error":e1}
    assert worst_cutoff_change < 5e-8
    e = rows["whole"]["two_pulse_probability_error_bound"]
    return clean({"calibration":{"force":force,"spring":mass*om**2,"thermal_position_sigma":sigma,
                        "x_zp":xzp,"d":d,"eta":eta,"pulse_duration":tau},
                  "half_period_position_probability":half_survey,"parent_phase_pi_over_2":rows,
                  "complete_cycle_coherent_minus_copied_min_probability_gap":.5-2*e,
                  "max_Fock_cutoff_change":worst_cutoff_change,
                  "comparison_ready_probabilities":data["inventory_ready"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    computed = calculate()
    result_file = HERE/"results.json"
    encoded = (json.dumps(computed, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode()
    if args.check:
        assert computed == json.loads(result_file.read_text(encoding="utf-8"))
    else:
        result_file.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
