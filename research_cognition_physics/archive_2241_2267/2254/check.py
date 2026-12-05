"""Thermal and electrochemical equilibrium tested by physically crossing two sorts of cargo."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_bytes())


def normalised(log_weights):
    weights = np.exp(log_weights-np.max(log_weights))
    return weights/weights.sum()


def rounded(value):
    return round(float(value), 10) + 0.


def routed_cargo(high, low):
    # Full-carrier transfer includes its energy and charge. The second option
    # only transfers a neutral energy quantum, using a different physical shuttle.
    inputs = [(high,1),(low,-1)]
    blank = (0,0)
    rows = {}
    for full_swap, energy_swap in ((False,False),(True,False),(False,True),(True,True)):
        cargo = inputs.copy()
        if full_swap:
            courier = blank
            for station in (0,1,0):
                cargo[station], courier = courier, cargo[station]
                assert np.allclose(np.sum(cargo,axis=0)+courier,[high+low,0])
            assert courier == blank
        if energy_swap:
            carried = 0
            for station in (0,1,0):
                e,z = cargo[station]
                cargo[station] = (low+carried,z)
                carried = e-low
                assert np.isclose(sum(item[0] for item in cargo)+carried, high+low)
            assert carried==0
        rows[f"whole_{int(full_swap)}_energy_{int(energy_swap)}"] = cargo
    assert len({tuple(row) for row in rows.values()})==4
    return rows


def run_model(theta, gamma):
    lapse = np.array(DATA["clock_rates"])
    voltage = np.array(DATA["electrostatic_energy_per_unit_charge"])
    high, low = DATA["conserved_child_energy_high_low"]
    shells = np.array([0, high, high, low, low])
    signs = np.array([0, 1, -1, 1, -1])
    ep = np.array([0., high+low])
    beta = lapse*np.array(theta)
    states = [normalised(-beta[0]*ep/lapse[0])]
    mu = []
    for j in (1, 2):
        energy = (shells-voltage[j]*signs)/lapse[j]
        potential = gamma[j-1]/beta[j]-voltage[j]/lapse[j]
        assert np.allclose(lapse[j]*energy+voltage[j]*signs, shells)
        states.append(normalised(-beta[j]*(energy-potential*signs)))
        mu.append(potential)
    prob = np.kron(np.kron(states[0],states[1]),states[2])
    energy = (ep[:,None,None]+shells[None,:,None]+shells[None,None,:]).ravel()
    charge = np.broadcast_to(signs[None,:,None]+signs[None,None,:],(2,5,5)).ravel()
    initial = np.ravel_multi_index((1,0,0),(2,5,5))
    rows = []
    for (e,z), strength in zip(DATA["route_order_energy_and_charge_at_A"], DATA["swap_probabilities"]):
        ia = np.flatnonzero((shells==(high if e==1 else low)) & (signs==z))[0]
        ib = np.flatnonzero((shells==(low if e==1 else high)) & (signs==-z))[0]
        target = np.ravel_multi_index((0,ia,ib),(2,5,5))
        u = np.eye(len(prob), dtype=complex)
        u[initial,initial] = u[target,target] = np.sqrt(1-strength)
        u[initial,target] = u[target,initial] = -1j*np.sqrt(strength)
        assert np.allclose(u.conj().T@u,np.eye(len(prob)))
        for generator in (energy,charge):
            assert np.allclose(u*generator[None,:],generator[:,None]*u)
        plus = abs(u[target,initial])**2*prob[initial]
        minus = abs(u[initial,target])**2*prob[target]
        affinity = np.log(plus/minus)
        analytic = ((high+low)*((theta[1]+theta[2])/2-theta[0])
                    +e*(high-low)/2*(theta[1]-theta[2])-z*(gamma[0]-gamma[1]))
        assert np.isclose(affinity, analytic)
        rows.append({"energy_sign": e, "charge":z, "forward":rounded(plus),
                     "reverse":rounded(minus),"log_forward_over_reverse":rounded(affinity)})
    values = [r["log_forward_over_reverse"] for r in rows]
    assert np.isclose(values[3], values[1]+values[2]-values[0])
    return {"local_inverse_temperatures":list(map(rounded,beta)),
            "local_chemical_potentials_per_unit_charge":list(map(rounded,mu)), "routes":rows}


def run():
    high,low = DATA["conserved_child_energy_high_low"]
    routes = DATA["route_order_energy_and_charge_at_A"]
    matrix = np.array([[1,e,-z] for e,z in routes])
    assert np.linalg.matrix_rank(matrix[[0,3]])==2
    for omit in range(4):
        assert np.linalg.matrix_rank(np.delete(matrix,omit,axis=0))==3
    wrong = run_model(DATA["theta_locked_countermodel"],DATA["gamma_children_locked_countermodel"])
    balanced = run_model(DATA["theta_four_balanced"],DATA["gamma_children_four_balanced"])
    p = DATA["fourth_route_zero_energy_flag_ready_probability"]
    branch = balanced["routes"][-1]
    hidden = (p*branch["forward"], (1-p)*branch["reverse"])
    eps = DATA["example_absolute_log_rate_error_per_measured_route"]
    return {"actual_routes_from_one_split_via_returned_shuttles":routed_cargo(high,low),
            "locked_two_routes_countermodel":wrong, "common_equilibrium":balanced,
            "hidden_fourth_route_forward_reverse":list(map(rounded,hidden)),
            "hidden_fourth_route_log_odds":rounded(np.log(hidden[0]/hidden[1])),
            "absolute_theta_difference_bound_for_three_balanced_readouts":rounded(2*eps/(high-low)),
            "absolute_gamma_difference_bound":eps,
            "absolute_parent_theta_minus_child_mean_bound":rounded(eps/(high+low)),
            "heldout_log_odds_prediction_error_bound":rounded(3*eps)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    blob = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(blob):
            raise ValueError("changed crossed-exchange rates")
    else:
        path.write_bytes(blob)
    print("2254 crossed exchange", hashlib.sha256(blob).hexdigest()[:12])
