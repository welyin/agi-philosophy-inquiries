"""Recompute the actual conditional energy blocks, realize the optimal rotations, and test null flux."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
NB = np.diag([0., 1., 0., 1.])
SINGLE = [1, 2]


def api(rel):
    return runpy.run_path(str(HERE / rel))


def read(rel):
    return json.loads((HERE / rel).read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-10)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(x) for key,x in value.items()}
    if isinstance(value, (list, np.ndarray)):
        return [clean(x) for x in value]
    return round(float(value), 11) or 0.


def birth(cfg):
    """Y=1-ell is read on the relation, preserving the coherence internal to AB."""
    circuit = api(cfg["original_controlled_unitary"])["compose"](read(cfg["original_birth_and_heat"]))
    thermal = read(cfg["two_thermal_preparations"])
    pa, pb = thermal["probability_excited_A"], thermal["probability_excited_B"]
    s = cfg["register_sin_theta"]
    reg = np.array([-1j*s,math.sqrt(1-s*s)])
    material = np.zeros((2,4,4),complex)
    for a,b in np.ndindex(2,2):
        pr = (pa if a else 1-pa)*(pb if b else 1-pb)
        out = (circuit @ np.kron(reg, np.eye(4)[:,2*a+b])).reshape(2,4)[::-1]
        for y in (0,1):
            material[y] += pr * np.outer(out[y],out[y].conj())
    for y, w in enumerate((20,24)):
        direction = np.array([math.sqrt(3),2*y-1])/2
        expected = np.diag([45,0,0,6] if y==0 else [15,0,0,2]).astype(float)
        expected[np.ix_(SINGLE,SINGLE)] = w*np.outer(direction,direction)
        close(112*material[y],expected)
    return material


def physical_rotator():
    """Use the original paid 64-dimensional routing and the old tunable real exchange."""
    src, route = api("../../archive_1930_1965/1935/check.py"), api("../../archive_1930_1965/1956/check.py")
    basis, embed = route["BASIS"], route["embed"]
    eye = np.eye(2)
    receive = np.diag([1j**w[5] for w in basis]) @ embed(src["gate"](eye,3,math.pi/2),5)
    move = route["swap_slots"](1,4) @ route["swap_slots"](4,5) @ receive
    phase = np.diag([1j**w[1] for w in basis])
    ready = [i for i,w in enumerate(basis) if w[1]==w[4]==w[5]==0]
    h = np.diag([sum(w[1:]) for w in basis])
    def rotate(theta):
        op = move.conj().T @ phase @ embed(src["gate"](eye,2,theta),1) @ phase.conj().T @ move
        close(op.conj().T@op,np.eye(64))
        close(h@op,op@h)
        low = op[np.ix_(ready, ready)]
        rot = np.eye(4)
        c, s = math.cos(theta), math.sin(theta)
        rot[np.ix_(SINGLE,SINGLE)] = [[c,s],[-s,c]]
        close(low,np.kron(eye,rot))
        return low[:4,:4]
    return rotate


def score(t, d):
    distance = lambda a,b: math.sqrt(a*a-a*b+b*b)
    return (-11+(distance(20*t,24*(t+d))+
                 distance(20*(1-t),24*(1-t-d)))/2)/112


def range_for(d):
    t = min(1-d,max(0.,.5-21*d/31))
    bounds = [score(t,d), max(score(0,d),score(1-d,d))]
    # The extremizers are analytic. Also check 51 interior examples per degree of access.
    for intercept in np.linspace(0,1-d,51):
        assert bounds[0]-2e-14 <= score(intercept,d) <= bounds[1]+2e-14
    return {"minimizing_h0":t,"maximizing_h0":0. if score(0,d)>score(1-d,d) else 1-d,
            "optimal_gain_interval_in_quanta":bounds}


def infer(blocks, probs, rotate):
    layers = [sum((p if r else 1-p)*block for p,block in zip(probs,blocks)) for r in (0,1)]
    rotations, angles, final = [], [], np.zeros((4,4),complex)
    for mat in layers:
        sub = mat[np.ix_(SINGLE,SINGLE)]
        theta = .5*math.atan2(2*sub[0,1].real,(sub[0,0]-sub[1,1]).real)
        unitary = rotate(theta)
        after = unitary @ mat @ unitary.conj().T
        close(after[1,1],max(np.linalg.eigvalsh(sub)))
        final += after
        rotations.append(unitary)
        angles.append(theta)
    before = sum(blocks)
    gain = np.trace(NB@(final-before)).real
    close(np.trace(final),1)
    return {"page_one_given_Y":probs,"rotation_angles_by_visible_page":angles,
            "probability_B_high_before":np.trace(NB@before).real,
            "probability_B_high_after":np.trace(NB@final).real,
            "optimized_extra_quanta_into_B":gain}, rotations


def compute(cfg):
    blocks, rotate = birth(cfg), physical_rotator()
    ck = read(cfg["selection_kernel"])
    m = ck["masses"]
    z = ck["prospective_bin"][1]
    def phase_space(lepton):
        x = 4*(m[lepton]/m["K"])**2/z
        return (1+x/2)*math.sqrt(1-x)
    d = phase_space("mu")/phase_space("e")
    close(d,read("../1980/results.json")["common_bin_sharp_ratio_interval"][1])
    marginal_one = d * 41/112
    contracts = {"fresh":[0.,d],"same_distance_reflected":[1-d,1.],
                 "stale_same_record_marginal":[marginal_one,marginal_one],
                 "complete":[0.,1.]}
    words = 2**cfg["independent_native_fair_bits"]
    limit = math.floor(words*d)
    contracts["fresh_finite_native_program"] = [0.,limit/words]
    data, gates = {}, {}
    for key, probs in contracts.items():
        data[key],gates[key] = infer(blocks,probs,rotate)
        close(data[key]["optimized_extra_quanta_into_B"],score(probs[0],probs[1]-probs[0]))
    decohered = [np.diag(np.diag(b)) for b in blocks]
    counter,_ = infer(decohered,contracts["fresh"],rotate)
    close(counter["optimized_extra_quanta_into_B"],0)
    # The same marginal bit driving a stale, unadapted controller can actively hurt.
    rho = sum(blocks)
    forced = sum(w*(g@rho@g.conj().T) for w,g in zip([1-marginal_one,marginal_one],gates["fresh"]))
    stale_uncorrected = np.trace(NB@(forced-rho)).real
    geometry_cfg = read(cfg["light_pulse_and_clocks"])
    transfer = read(cfg["wire_and_receiver"])
    receiver = read("../../archive_1818_1854/1845/inputs.json")["receiver_rest_mass"]
    gap = read("../../archive_1855_1892/1865/results.json")["retuned"]["proper_gaps_a_b_KG"][1]
    report = {}
    geom = api("../../archive_1930_1965/1964/check.py")
    for te in (0,1):
        coeff = {}
        # n_other includes A, the returned post-swap B, and common apparatus at the center.
        for n_other in range(3):
            params = (geometry_cfg,receiver,transfer["central_mass_at_both_low"]+n_other*gap,gap,0,1)
            fire = geom["one_history"](*params,1,te)
            keep = geom["one_history"](*params,0,te)
            for role,limits in geometry_cfg["windows"].items():
                vec = geom["compare"](fire,keep,limits,geometry_cfg,0)
                k = geometry_cfg["boost_normalization"]
                x = geometry_cfg["emitter_position"]
                expected = {"early":k*(x+te)*gap/2,"late":k*(x-te)*gap/2,
                            "center":-k*x*gap,"all":0.}[role]
                close(vec[1],expected)
                coeff[role] = expected
        for record in data.values():
            gain = record["optimized_extra_quanta_into_B"]
            record["extra_calorimeter_energy"]=gain*gap
            record["calorimeter_energy_since_its_own_preparation"]=gap*(
                record["probability_B_high_after"]-cfg["calorimeter_initial_high"])
        report[str(te)]={"per_high_quantum":coeff,"by_record":{
            key:{role: value*record["optimized_extra_quanta_into_B"] for role,value in coeff.items()}
            for key,record in data.items()}}
    diff = data["fresh"]["optimized_extra_quanta_into_B"]-data["stale_same_record_marginal"]["optimized_extra_quanta_into_B"]
    late_delta = diff*report["1"]["per_high_quantum"]["late"]
    # Independent readout budgets include residual differential control stress on each side.
    e = cfg["norm_budget_per_window_and_protocol_in_Estar"]
    assert late_delta>2*e
    return clean({"birth_blocks_in_units_one_over_112":112*blocks.real,"retuned_local_gap":gap,
             "finite_program_num_accepted_words":limit,"finite_program_num_words":words,
             "selection_distance":d,"record_scenarios":data,"premeasured_B_same_record":counter,
             "stale_bit_driving_fresh_unadjusted_gates_gain":stale_uncorrected,
             "sharp_bounds_given_only_distance":{str(v):range_for(v) for v in cfg["distinguishabilities_to_check"]+[d]},
             "null_flux_differences_against_no_feedback":report,"delayed_right_fresh_minus_stale":late_delta,
             "example_minimum_separation_after_two_readout_budgets":late_delta-2*e})


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    result = compute(read("inputs.json"))
    body = json.dumps(result,sort_keys=True,indent=2)+"\n"
    path = HERE/"results.json"
    if arg.parse_args().check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit("Stored results differ")
    else:
        path.write_text(body,encoding="utf-8")
    print("1981 verified",sha256(body.encode()).hexdigest()[:12])
