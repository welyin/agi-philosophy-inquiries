"""Two tagged loads, the same two quantum optical modes and one recoil support."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
G1, G2, DOCK = 0, 1, 2


def build(count, layout, old):
    settings = list(product([G1,G2,DOCK],repeat=count))
    if layout=="hard":
        settings = [s for s in settings if s.count(DOCK)<=1]
    size = len(settings)
    q = 2*math.pi*old["mode"]/old["length"]
    total = 2*math.pi*old["support_momentum_index"]/old["length"]
    omega = old["light_speed"]*q
    vacuum = np.array(old["leg_half_gaps"])/np.sqrt(np.array(old["photon_occupancies_at_excited"])+1.)
    partners = []
    bare, physical = [], []
    vertices = np.zeros((size,size))
    for index,state in enumerate(settings):
        numbers = np.array(old["photon_occupancies_at_excited"])+[state.count(G1),state.count(G2)]
        auxiliary = state.count(DOCK)
        momentum = total-q*(numbers[0]-numbers[1])
        cargo = state.count(G2)*old["initial_g2_energy"]
        support = momentum**2/(2*old["support_mass"])
        light = sum(numbers)*omega
        stored = auxiliary*(omega+old["excitation_detuning"])
        assert abs(momentum+q*(numbers[0]-numbers[1])-total)<3e-15
        partners.append([*map(int,numbers),auxiliary,float(momentum)])
        physical.append([cargo,support,light,stored])
        bare.append(cargo+support+auxiliary*old["excitation_detuning"])
        for tag, leg in enumerate(state):
            if leg==DOCK:
                continue
            dest = state[:tag]+(DOCK,)+state[tag+1:]
            if dest not in settings:
                continue
            target = settings.index(dest)
            raised = math.sqrt(1+auxiliary) if layout=="harmonic" else 1.
            value = vacuum[leg]*math.sqrt(numbers[leg])*raised
            vertices[index,target] = vertices[target,index] = value
    diag = np.array(bare)
    assert np.linalg.norm(np.sum(physical,axis=1)-diag-(4+count)*omega)<8e-14
    return settings, np.diag(diag)+vertices, np.array(partners), np.array(physical)


def spectral_reference(states,h):
    # In all three layouts a label-odd load has no double-parking amplitude.
    odd_columns = []
    for i,(a,b) in enumerate(states):
        if a>=b:
            continue
        col = np.zeros(len(states))
        col[i],col[states.index((b,a))] = 1/math.sqrt(2),-1/math.sqrt(2)
        odd_columns.append(col)
    odd = np.array(odd_columns).T
    oh = odd.T@h@odd
    assert np.linalg.norm(h@odd-odd@oh)<1e-14
    eigs, vectors = np.linalg.eigh(h)
    odds, ov = np.linalg.eigh(oh)
    ref = odd@ov[:,0]
    tag_probe = np.array([(int(a==G1)-int(b==G1)) for a,b in states])
    strength = abs(np.vdot(ref,tag_probe*vectors[:,0]))**2
    assert strength>.001
    isolations = np.sort(abs(eigs-odds[0]))
    assert isolations[0]<1e-13 and isolations[1]>.08
    return dict(ground_energy=float(eigs[0]),common_odd_reference=float(odds[0]),
                line_energy=float(odds[0]-eigs[0]),squared_probe_matrix_element=float(strength),
                reference_nearest_distinct_level=float(isolations[1]))


def run_layout(old, name, duration):
    states,h,partners,physical = build(2,name,old)
    e,v = np.linalg.eigh(h)
    start = states.index((G1,G1))
    amps = v@(np.exp(-1j*e*duration)*v[start].conj())
    prob = abs(amps)**2
    assert abs(sum(prob)-1)<3e-15
    on,off = 0.,float(-np.vdot(amps,(h-np.diag(np.diag(h)))@amps).real)
    energy_diff = prob@(physical-physical[start])
    assert abs(sum(energy_diff)-on-off)<5e-14
    dp = prob@partners[:,3]-partners[start,3]
    q = 2*math.pi*old["mode"]/old["length"]
    light_dp = q*(prob@(partners[:,0]-partners[:,1])-(partners[start,0]-partners[start,1]))
    assert abs(dp+light_dp)<6e-15
    double = states.index((DOCK,DOCK)) if (DOCK,DOCK) in states else None
    out = dict(dimension=len(states), double_g2_probability=float(prob[states.index((G2,G2))]),
               double_park_probability=0. if double is None else float(prob[double]),
               support_momentum_change=float(dp), optical_momentum_change=float(light_dp),
               microscopic_energy_changes=energy_diff.tolist(), mean_switch_off_work=off,
               norm=float(max(abs(e))))
    out.update(spectral_reference(states,h))
    return out


def calculate(inp):
    old = json.loads((HERE/inp["source_calibration"]).read_bytes())
    same = [build(1,typ,old) for typ in ["hard","separate","harmonic"]]
    for _,h,partners,receipts in same[1:]:
        assert np.array_equal(h,same[0][1]) and np.array_equal(partners,same[0][2])
        assert np.array_equal(receipts,same[0][3])
    result = {model:run_layout(old,model,inp["clock_time"]) for model in ["hard","separate","harmonic"]}
    ref = result["separate"]
    assert all(abs(row["common_odd_reference"]-ref["common_odd_reference"])<1e-13
               for row in result.values())
    for row in result.values():
        row["shared_minus_separated_ground_energy"] = row["ground_energy"]-ref["ground_energy"]
    b1,b2 = old["leg_half_gaps"]
    # The only new pair-sensitive column points at dd. A deviation in its ladder factor
    # gives an arrowhead matrix of norm |dr| times the Euclidean length of this column.
    amplitude_vector_norm = math.sqrt(2*(b1*b1+b2*b2))
    eps = (inp["other_generator_error"]+amplitude_vector_norm*inp["max_second_to_first_amplitude_ratio_error"]
           +inp["max_second_step_energy_residual"])
    dt = inp["time_uncertainty"]
    t = inp["clock_time"]
    stat = math.sqrt(math.log(2*6/inp["family_failure"])/(2*inp["all_launches_per_setting"]))
    bound = inp["probability_combined_io_error"]+stat+2*t*eps+2*(max(x["norm"] for x in result.values())+eps)*dt
    ticket_gaps = np.diff(sorted(x["double_g2_probability"] for x in result.values()))
    assert min(ticket_gaps)>2*bound
    line_bound = inp["spectral_line_error_per_setting"]+2*eps
    eig_gaps = np.diff(sorted(x["line_energy"] for x in result.values()))
    assert min(eig_gaps)>2*line_bound
    v1 = b1*math.sqrt(4/3)
    coeff = {}
    for mode,ratio in [("hard",0.),("separate",1.),("harmonic",math.sqrt(2))]:
        coeff[mode]=(v1*b1*ratio)**2
    return dict(layouts=result, exposure=t, leading_t4_double_park=coeff,
                generator_error_bound=eps, delta_second_ladder_column_norm=amplitude_vector_norm,
                probability_sampling_bound=stat, probability_total_halfwidth=bound,
                line_total_halfwidth=line_bound)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k,a in x.items():
            compare(a,y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            compare(a,b)
    else:
        assert math.isclose(x,y,rel_tol=1e-11,abs_tol=3e-12),(x,y)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=parser.parse_args()
    data=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        compare(data,json.loads(path.read_bytes()))
        print("2938: finite sources, one-cargo identity, double-load lines and work verified")
