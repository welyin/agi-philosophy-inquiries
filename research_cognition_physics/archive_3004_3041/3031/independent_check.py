"""Two physical crossovers; local pulse and four-setting inertia contrasts."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
M, A0, EDGE_EPS, READ_I = 1., .5, .001, .002
PULSE, WINDOW = .25, .25
DELAYS = (3.5,6.5)
FLAGS = tuple(itertools.product((0,1),repeat=2))


def stiffness(n, flags, defect):
    """Two straight rails, with two independent 2x2 permutations at paired bonds."""
    k = np.eye(2*n)*M*M
    for leg in range(2):
        for j in range(n):
            station = {n-1:0,n//2-1:1}.get(j)
            target = leg if station is None else leg^flags[station]
            edge = np.zeros(2*n)
            edge[leg*n+j] = 1
            edge[target*n+(j+1)%n] = -1
            factor = 1+defect if station is not None else 1.
            k += factor*np.outer(edge,edge)/A0**2
    return k


def inertia(k):
    return M**4*sum(np.linalg.eigvalsh(k)**(-2.5))/8


def readouts(k,n,t):
    eigen,basis = np.linalg.eigh(k)
    omega = np.sqrt(eigen)
    j = 1
    source = basis[j,:]
    receiver = basis[n+j,:]
    smooth = np.sinc(omega*PULSE/(2*np.pi))
    read = np.sinc(omega*WINDOW/(2*np.pi))
    signal = np.sum(receiver*source*smooth*read*np.sin(omega*t)/omega)
    delivered = sum(source**2*smooth**2)/2
    return float(signal),float(delivered)


def four(vals):
    return (vals[1,0]+vals[0,1]-vals[0,0]-vals[1,1])/2


def run_ring(n):
    vals,lower,upper = {},{},{}
    configurations = {}
    for flags in FLAGS:
        k = stiffness(n,flags,0.)
        vals[flags] = inertia(k)
        # K monotone in the four independently perturbed, positive edge weights.
        lower[flags] = inertia(stiffness(n,flags,EDGE_EPS))
        upper[flags] = inertia(stiffness(n,flags,-EDGE_EPS))
        cases = {}
        for t in DELAYS:
            signal,work = readouts(k,n,t)
            radius = (.014 + .001 + .002/M)
            if flags[0]^flags[1]:
                # Each vertex belongs to at most one of the reconfigurable bonds.
                # The Duhamel bound is for two already smeared read windows.
                radius += (1+.002)*2*EDGE_EPS/A0**2*(t+(PULSE+WINDOW)/2+.001)/M**2
            else:
                assert abs(signal) < 1e-12
            cases[str(t)] = {"receiver":signal, "source_work":work,
                             "observable_box":[signal-radius,signal+radius]}
        configurations["".join(map(str,flags))] = cases
    center = four(vals)
    raw_offsets = {(i,j):vals[i,j]+207+.34*i-1.7*j for i,j in FLAGS}
    assert abs(four(raw_offsets)-center) < 1e-12
    low = (lower[1,0]+lower[0,1]-upper[0,0]-upper[1,1])/2 - 2*READ_I
    high = (upper[1,0]+upper[0,1]-lower[0,0]-lower[1,1])/2 + 2*READ_I
    k_old,k_new = stiffness(n,(0,0),0.),stiffness(n,(1,0),0.)
    ev,basis = np.linalg.eigh(k_old)
    inv_root = (basis / np.sqrt(ev)) @ basis.T
    pulse_switch = np.trace((k_new-k_old)@inv_root)/4
    field_offset = (np.sum(np.sqrt(np.linalg.eigvalsh(k_new)))-np.sum(np.sqrt(ev)))/2
    assert pulse_switch > field_offset
    return {"I_four_contrast":center,"inertia_obs_box_with_edges_and_read":[low,high],
            "sudden_empty_ring_exchange":{"work_on_field":pulse_switch,
                    "change_in_field_ground_energy":field_offset,
                    "field_excitation_above_new_ground":pulse_switch-field_offset},
            "ideal_topology_inertias":{"".join(map(str,f)):v for f,v in vals.items()},
            "configurations":configurations}


def calculate():
    rings = {str(n):run_ring(n) for n in (6,10)}
    b6 = rings["6"]["inertia_obs_box_with_edges_and_read"]
    b10 = rings["10"]["inertia_obs_box_with_edges_and_read"]
    double = [b6[0]-b10[1],b6[1]-b10[0]]
    # If an unmodelled pair contact lambda_N*u*v is the only added inertia,
    # its double contrast is -(lambda_6-lambda_10)/2.
    contact_difference_allowance = .01
    all_read_error = 4*READ_I
    artifact_upper_abs = contact_difference_allowance/2 + all_read_error
    assert double[1] < -artifact_upper_abs
    var_q = 1/math.tanh(M)/ (2*M) + .05
    shots,stat = 10000000,.01
    fail = 16*var_q/(2*shots*stat**2)
    assert fail < .01
    for n,t in [("6","3.5"),("10","6.5")]:
        odd = rings[n]["configurations"]["10"][t]["observable_box"]
        even = rings[n]["configurations"]["11"][t]["observable_box"]
        assert odd[1] < even[0] or even[1] < odd[0]
    return {"inputs":{"cell_length":A0,"mass":M,"relative_edge_halfwidth":EDGE_EPS,
                      "I_absolute_per_setting":READ_I,"source_width":PULSE,
                      "receiver_width":WINDOW,"delay_halfwidth":.001,
                      "unit_impulse_halfwidth":.002,"response_bias":.004,
                      "response_statistical_width":stat,"shots_per_polarity":shots,
                      "switch_interaction_spread_allowance":contact_difference_allowance},
            "rings":rings,"I_N6_minus_N10_observable_box":double,
            "sole_extra_pair_contact_model_obs_halfwidth":artifact_upper_abs,
            "two_size_current_model_vs_contact_only_gap":-artifact_upper_abs-double[1],
            "two_size_gap_with_same_pair_nuisance_also_on_field_prediction":
                 -artifact_upper_abs-double[1]-contact_difference_allowance/2,
            "family_statistical_failure_probability_upper":fail}


def round_data(v):
    if isinstance(v,dict): return {k:round_data(x) for k,x in v.items()}
    if isinstance(v,list): return [round_data(x) for x in v]
    if isinstance(v,(float,np.floating)): return round(float(v),11)
    return v


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=round_data(calculate())
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    elif json.loads(target.read_text(encoding="utf-8")) != result:
        raise SystemExit("3031 saved independent results differ")
    else:
        print("3031 independent crossover and pulse check OK")
