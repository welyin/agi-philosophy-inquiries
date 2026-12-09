"""Tagged complement classes, an eighteen-copy common path and an eight-state reversible meter."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def compute():
    x = np.array([[0,1],[1,0]],complex)
    y = np.array([[0,-1j],[1j,0]])
    z = np.diag([1.,-1.])
    rail = -(x+y+z)
    lowest = np.linalg.eigh(rail)[1][:,0]
    bits = np.array(list(product((1,0),repeat=4)))
    ket = lowest
    for _ in range(3):
        ket = np.kron(ket,lowest)
    old_ham = np.zeros((16,16), complex)
    for k in range(4):
        old_ham += np.kron(np.eye(2**k), np.kron(rail,np.eye(2**(3-k))))
    even_class = np.minimum(np.arange(16),15-np.arange(16))
    joint = np.zeros((16,8),complex)
    joint[np.arange(16),even_class] = ket
    reduced = joint@joint.conj().T
    prob = np.abs(ket)**2
    class_weights = np.sum(abs(joint)**2,axis=0)
    quota = np.rint(18*class_weights).astype(int)
    np.testing.assert_allclose(quota/18,class_weights)
    recovered = np.array([row[c] for row,c in zip(joint,even_class)])
    assert np.linalg.norm(ket-recovered)<1e-12
    rail_exchange = np.kron(np.array([[0,1],[0,0]]),np.eye(8))
    initial_energy = np.vdot(ket,old_ham@ket).real
    rearmed_energy = np.trace(reduced@old_ham).real
    loss = rearmed_energy-initial_energy
    assert abs(loss-8/math.sqrt(3))<1e-12

    # Independent schedules: exact k=0 energies of a directed four-site packet in all 16 sectors.
    cfg = json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))
    t = cfg["hopping"]
    h = np.pi*cfg["h_over_pi"]*np.array(cfg["source"])
    probe = cfg["probe_P_angle"]
    p_angle = probe*np.array(cfg["P"])
    q_angle = 8*math.asin(math.sqrt(2)*math.sin(probe/16))*np.array(cfg["Q_integer"])
    left = [h+p_angle,h-p_angle,q_angle,-q_angle]
    right = [h+q_angle,h-q_angle,p_angle,-p_angle]
    def energy(angles):
        return -2*t*np.sum(np.cos(bits@np.array(angles).T/4),axis=1)
    diff = energy(left)-energy(right)
    # The nonzero difference with smaller magnitude is negative for this convention.
    tick = -min(np.abs(diff)[np.abs(diff)>1e-10])
    tick_values = np.rint(diff/tick).astype(int)
    np.testing.assert_allclose(tick_values*tick,diff,atol=1e-13)
    assert np.array_equal(tick_values,tick_values[::-1])
    chunks = {str(int(val)):int(np.sum(quota[tick_values[:8]==val])) for val in set(tick_values)}
    assert sum(int(v)*n for v,n in chunks.items())==0
    rows = []
    for factor in [.25,.5,1.,2.]:
        pulse = np.exp(-1j*factor*math.pi*tick_values*np.sign(tick))
        single = np.vdot(ket,pulse*ket)
        sorted_single = np.trace(reduced@np.diag(pulse))
        np.testing.assert_allclose(single,sorted_single)
        sorted_joint = np.prod(pulse[:8]**quota)
        assert abs(sorted_joint-1) < 1e-12
        rows.append({"time_over_tau":factor,"one_dark":(1-single.real)/2,
                     "independent_18_common_path_dark":(1-(single**18).real)/2,
                     "balanced_18_common_path_dark":abs(1-sorted_joint)**2/4,
                     "one_misassigned_minus2_to_plus1_common_path_dark":
                         (1-np.cos(3*factor*np.pi))/2})

    phases = np.exp(1j*np.pi/4*(bits@np.array([2,-1,-1,0])))
    loop = prob@phases
    class_loops = (prob[:8]*phases[:8]+prob[::-1][:8]*phases[::-1][:8])/class_weights
    collective = np.prod(class_loops**quota)
    assert abs(collective)<2e-15
    return {
        "minimal_balanced_quota_by_complement_class":quota.tolist(),
        "pointer_entropy_bits":float(-class_weights@np.log2(class_weights)),
        "single_return_probability_in_original_pure_preparation":float(np.vdot(ket,reduced@ket).real),
        "magnitude_one_color_coherence_before_and_after":[float(abs(np.vdot(ket,rail_exchange@ket))),
                                                        float(abs(np.trace(reduced@rail_exchange)))],
        "prepared_and_rearmed_old_rail_energies":[float(initial_energy),float(rearmed_energy)],
        "energy_above_old_ground_after_reading_class":float(loss),
        "eighteen_copy_echo_tick_counts":chunks,
        "echo_comparisons":rows,
        "single_oriented_loop":[float(loop.real),float(loop.imag)],
        "independent_18_collective_oriented_loop":[float((loop**18).real),float((loop**18).imag)],
        "balanced_18_collective_oriented_loop":[float(collective.real),float(collective.imag)],
    }


def compare(first,other):
    if isinstance(first,dict):
        assert first.keys()==other.keys()
        for key in first:
            compare(first[key],other[key])
    elif isinstance(first,list):
        assert len(first)==len(other)
        for a,b in zip(first,other):
            compare(a,b)
    else:
        assert math.isclose(first,other,abs_tol=2e-12,rel_tol=1e-10),(first,other)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=parser.parse_args()
    result=compute()
    dest=BASE/"independent_results.json"
    if cfg.check:
        compare(result,json.loads(dest.read_text(encoding="utf-8")))
        print("3358 independent class-register, collective echo and rearming verified")
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
