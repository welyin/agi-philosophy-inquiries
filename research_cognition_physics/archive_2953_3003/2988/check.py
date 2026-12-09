"""Single-excitation transfer and interference on a twelve-site exchange chain."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PI = math.pi
N = 12
AXES = np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]], dtype=float) / 2


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8-sig"))


def coupled_blocks(start, theta):
    # Order 11112222 -> 12121212. Entries are left endpoints of real adjacent links.
    routing = []
    for j in range(3):
        for left in range(3+j, 2*j, -1):
            routing.append((start+left, PI))
    assert len(routing) == 6
    pairs = [(start+2*j,theta) for j in range(4)]
    return routing + pairs + routing[::-1]


def routed_pair(left,right,theta):
    move = [(n,PI) for n in range(left,right-1)]
    return move+[(right-1,theta)]+move[::-1]


def link_program():
    return (routed_pair(4,6,4*PI/3) + routed_pair(5,7,4*PI/3)
            + routed_pair(4,7,2*PI/3) + routed_pair(5,6,2*PI/3))


def evolution(word):
    op = np.eye(N,dtype=complex)
    for left,angle in word:
        # Multiply two rows by exp(i angle P_s), including the triplet/singlet-relative phase.
        difference = (op[left] - op[left+1]).copy() * (np.expm1(1j*angle)/2)
        op[left] += difference
        op[left+1] -= difference
    return op


def receipts(word,u,jmax,old):
    bound = PI*(1-u/math.hypot(u,4*jmax))
    n = 0
    duration = 0.
    for _,theta in word:
        count = math.ceil(theta/bound)
        gap = u/(1-theta/(PI*count))
        hop = .25*math.sqrt((gap-u)*(gap+u))
        tau = 2*PI/gap
        assert hop<=jmax+1e-12 and abs((-np.exp(-.5j*u*tau))**count-np.exp(1j*theta))<2e-12
        n += count
        duration += count*tau
    # Safe for all twelve electrons; there can be six doublons if a run leaves the intended support.
    dh = 6*old["onsite_U_readout_error"]+2*old["hopping_readout_error"]+old["unwanted_hamiltonian_norm_during_pulse"]
    error = duration*dh+n*(6*u+2*jmax+dh)*old["clock_error_per_cycle"]
    return dict(gates=len(word), cycles=n, time=duration, pulse_state_error=error)


def solve():
    cfg = read("inputs.json")
    old = read(cfg["pulse_errors"])
    u, jmax = read(cfg["sites"])["finite_onsite_U"], read(cfg["chain"])["reference_hopping"]
    first, second, unload = coupled_blocks(0,PI/2), coupled_blocks(0,PI/3), coupled_blocks(4,PI)
    local_z = link_program()
    prep = [(1,PI/2),(0,PI/2),(2,PI/2)]
    refs = np.eye(N)[:,:4] @ AXES.T
    ideal_prepared = evolution(prep)[:,1]
    assert np.allclose(abs(ideal_prepared[:4]),[.5]*4) and not np.any(ideal_prepared[4:])
    gap, tau = cfg["field_gap"], cfg["dwell_in_units_of_pi"]*PI
    phase = np.exp(-1j*gap*tau)
    delay = np.diag([1]*4+[phase]*4+[1]*4)
    lo = np.diag([0]*4+[1]*4+[0]*4)
    other = np.eye(N)-lo
    link_axes = np.eye(N)[:,4:8] @ AXES.T
    reference_z = np.diag(np.exp(2j*PI*np.arange(3)/3))
    z = evolution(local_z)
    assert np.linalg.norm(z@link_axes-link_axes@reference_z)<2e-13
    assert np.linalg.norm(z@refs-refs)<2e-13
    encoded = sum(np.eye(N)[:,j:j+4] @ AXES.T @ AXES @ np.eye(N)[j:j+4] for j in [0,4,8])
    for gates in [first,second,unload,local_z]:
        assert np.linalg.norm((np.eye(N)-encoded)@evolution(gates)@encoded)<2e-13
    half=evolution(first)@refs
    p_first= np.real(np.diag(half.conj().T @ lo @ half))
    assert np.allclose(half.conj().T @ lo @ half,np.eye(3)/2)
    end = evolution(unload)@evolution(second)@delay
    expected_arrival_map = -1j*np.exp(1j*(PI/2+PI/3)/2) * (
        math.sin(PI/6)*math.cos(PI/4)*np.eye(3)
        + math.cos(PI/6)*math.sin(PI/4)*phase*reference_z)
    assert np.linalg.norm((end@z@half)[8:,:] - AXES.T@expected_arrival_map)<2e-13
    table = {}
    for name, gate, coherence in [("active",z,1.),("frozen",np.eye(N),1.),("recorded",z,0.)]:
        a = (end @ other @ gate @ half)[8:,:]
        l = (end @ lo @ gate @ half)[8:,:]
        effect = a.conj().T@a+l.conj().T@l+coherence*(a.conj().T@l+l.conj().T@a)
        zz = reference_z if name!="frozen" else np.eye(3)
        analytic = .5*np.eye(3)+math.sqrt(3)/8*coherence*(phase*zz+(phase*zz).conj().T)
        assert np.linalg.norm(effect-analytic)<2e-13
        probabilities = np.real(np.diag(effect))
        table[name] = dict(arrival_by_axis=probabilities.tolist(),
                           maximally_entangled_joint=(probabilities/3).tolist(),
                           arrival_ignoring_partner=float(np.mean(probabilities)))
    assert np.allclose(table["active"]["arrival_by_axis"],[.5,.875,.125])
    assert np.allclose(table["recorded"]["arrival_by_axis"],[.5]*3)
    assert np.allclose(table["frozen"]["arrival_by_axis"],[.5]*3)
    cost = {k:receipts(w,u,jmax,old) for k,w in
            [("first_loaded",prep+first),("active",prep+first+local_z+second+unload),
             ("frozen",prep+first+second+unload),("recorded",prep+first+local_z+second+unload)]}
    shot = math.sqrt(math.log(2*cfg["simultaneous_probability_events"]/cfg["family_failure_rate"])
                     /(2*cfg["trials_per_setting"]))
    dgap, dt = cfg["absolute_gap_error"],cfg["absolute_dwell_error"]
    dphase = tau*dgap + gap*dt + dgap*dt + cfg["extra_phase_error_from_switching_integral"]
    widths={}
    for name,row in cost.items():
        base=(row["pulse_state_error"]+cfg["aggregate_idle_and_routing_state_error"]
              +2*cfg["onsite_preparation_phase_cap"]+old["preparation_and_meter_bias"]+shot)
        if name!="first_loaded":
            base+=dphase
            base+=(cfg["additional_record_gate_error"] if name=="recorded"
                   else math.sqrt(3)/4*cfg["extra_source_overlap_error"])
        widths[name]=base
    assert 2*max(widths.values())<.375
    pwidth=widths["first_loaded"]
    work=[max(0,gap-dgap)*(.5-pwidth),(gap+dgap)*(.5+pwidth)]
    return dict(interleaving_bonds_one_based=[l+1 for l,_ in first[:6]],
                first_storage=p_first.tolist(), field_on_mean=gap*.5, first_field_energy_interval=work,
                dwell_phase=gap*tau, dwell_phase_error=dphase, probabilities=table, costs=cost,
                simultaneous_sampling_halfwidth=shot, probability_halfwidths=widths)


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-13,rel_tol=3e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=solve()
    if args.write:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    elif not matches(result,read("results.json")):
        raise SystemExit("Stored results differ")
    else:
        print("2988 local route, dynamic storage, encoded transfer, three controls and finite errors verified.")
