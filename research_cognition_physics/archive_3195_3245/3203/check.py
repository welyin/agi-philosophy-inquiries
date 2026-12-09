"""Exhaust both swap layers of the released 128-edge state using integer energies."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def compute():
    source = runpy.run_path(str(HERE / INPUT["geometry_and_initial_state"]))
    release = runpy.run_path(str(HERE / INPUT["release_helpers"]))
    _, sites, edges, neighbors = source["graph"](source["INPUT"]["conventional_box"])
    initial, next_states, _, charges, count = release["local_data"]()
    assert len(sites) == count == 64 and len(edges) == 128
    a = INPUT["onsite_quadratic"]
    c = INPUT["bond_cross_relaxation"]
    b = INPUT["site_relaxation"] + 2*c

    def features(q):
        u = [v*v for v in q]
        return sum(u), sum(x*x for x in u), sum(u[i]*u[j] for i,j in edges)

    def energy(t):
        return a*t[0] - b*t[1] - c*t[2]

    def feature_delta(u, v):
        return tuple(y-x for x,y in zip(u,v))

    def unpaired(q):
        twos = [i for i,x in enumerate(q) if x == 2]
        ones = [i for i,x in enumerate(q) if x == 1]
        if len(twos)!=2 or len(ones)!=2 or q.count(-2)!=3 or q.count(-1):
            return False
        return all(not (u in neighbors[twos[0]] and v in neighbors[twos[1]])
                   for u,v in [ones,ones[::-1]])

    def stepids(x,y):
        mask=x^y
        ids=[i for i in range(len(edges)) if mask >> i & 1]
        assert len(ids)==2
        return ids

    def do(x,pair):
        t=x ^ sum(1<<i for i in pair)
        assert t in next_states(x)
        return t

    initial_q=charges(initial)
    ref=features(initial_q)
    mass_gap=a-4*(b+2*c)
    assert mass_gap>0 and not unpaired(initial_q)
    one=sorted(next_states(initial))
    first_features={v:features(charges(v)) for v in one}
    histogram=Counter(feature_delta(ref,p) for p in first_features.values())
    first_gaps=[energy(p)-energy(ref) for p in first_features.values()]
    assert len(one)==234 and min(first_gaps)==8
    threshold={v for v in one if unpaired(charges(v))}
    assert len(threshold)==8 and all(energy(first_features[v])-energy(ref)==8*c for v in threshold)
    second=defaultdict(list)
    for step in one:
        for y in next_states(step):
            second[y].append(step)
    exact_leaks=[]
    lowest=energy(ref)
    for y,via in second.items():
        q=charges(y)
        f=features(q)
        lowest=min(lowest,energy(f))
        if ref!=f or not unpaired(q):
            continue
        paths=[]
        for step in via:
            paths.append({"first":stepids(initial,step), "second":stepids(step,y),
                          "intermediate_gap_over_Jzz":(energy(first_features[step])-energy(ref))/INPUT["denominator"]})
        exact_leaks.append({"changed_sources":[[i,old,new] for i,(old,new) in enumerate(zip(initial_q,q)) if old!=new],
                            "paths":sorted(paths,key=lambda p:p["intermediate_gap_over_Jzz"])})
    exact_leaks.sort(key=lambda row:row["changed_sources"])
    assert len(exact_leaks)==3 and all([p["intermediate_gap_over_Jzz"] for p in r["paths"]]==[.08,.72] for r in exact_leaks)
    up,down=INPUT["downhill_example"]
    bridge=do(initial,up)
    ending=do(bridge,down)
    fallback=features(charges(ending))
    assert fallback==(18,66,28) and energy(fallback)==lowest
    u,v=INPUT["virtual_two_step_example"]
    end=do(do(initial,u),v)
    assert end==do(do(initial,v),u) and features(charges(end))==ref and unpaired(charges(end))
    return {"round":3203,"initial_features":ref,"coefficients_a_b_c_over_Jzz":[v/100 for v in (a,b,c)],
            "vacuum_lower_energy_per_Q_squared_over_Jzz":mass_gap/100,
            "smallest_diagonal_energy_in_two_steps_over_Jzz":lowest/100,
            "original_packet_energy_over_Jzz":energy(ref)/100,"number_of_distinct_one_step_states":len(one),
            "possible_feature_changes_at_one_step":[{"quadratic_quartic_neighbor_difference":d,"count":n,
                "energy_gap_over_Jzz":energy(d)/100} for d,n in sorted(histogram.items())],
            "distinct_endpoints_after_exactly_two_steps_including_returns":len(second),
            "minimum_one_step_energy_gap_over_Jzz":min(first_gaps)/100,
            "number_same_feature_dissociated_endpoints":len(exact_leaks),
            "same_feature_dissociated_endpoints":exact_leaks,
            "fast_oscillator_second_order_matrix_element_over_g_squared_per_Jzz":round(-sum(1/p["intermediate_gap_over_Jzz"] for p in exact_leaks[0]["paths"]),10),
            "downhill_witness":{"intermediate":first_features[bridge],"final":fallback,
                "signed_final_gap_over_Jzz":(energy(fallback)-energy(ref))/100}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=json.dumps(compute(),ensure_ascii=False,indent=2)+"\n"
    target=HERE/"results.json"
    if args.check:
        assert target.read_text(encoding="utf-8")==payload
        print("3203 OK: all first edges cost energy; reachable two-step partners defeat uniform binding.")
    else:
        target.write_text(payload,encoding="utf-8")

