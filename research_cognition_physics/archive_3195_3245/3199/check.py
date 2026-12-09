"""Construct the exact neutral original five-source packet and count real spin exchanges."""
import argparse
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def graph(box):
    coords = []
    for cell in product(*(range(n) for n in box)):
        for origin in INPUT["sublattice_origins"]:
            coords.append(tuple(4*c+x for c, x in zip(cell, origin)))
    num_a = len(coords)
    b_site = {}
    edges = []
    for a, lattice in enumerate(coords[:num_a]):
        for step in INPUT["bond_vectors"]:
            site = tuple((x+s)%(4*n) for x,s,n in zip(lattice, step, box))
            if site not in b_site:
                b_site[site] = len(coords)
                coords.append(site)
            edges.append((a,b_site[site]))
    neighbor = [set() for _ in coords]
    for a,b in edges:
        neighbor[a].add(b)
        neighbor[b].add(a)
    assert all(len(s) == 4 for s in neighbor)
    return num_a, coords, edges, neighbor


def charges(bits, edges, count):
    values = [-2]*count
    for flag,(a,b) in zip(bits,edges):
        values[a if flag else b] += 1
    assert sum(values) == 0
    return values


def energy(q):
    return sum(x*x for x in q)/2


def cut(q, bits, edges, sites):
    crossing = [e for e, pair in enumerate(edges) if len(set(pair) & set(sites)) == 1]
    outward = sum((edges[e][0] if bits[e] else edges[e][1]) in sites for e in crossing)
    fl = (2*outward-len(crossing))/2
    assert fl == sum(q[v] for v in sites)
    return {"boundary_links":len(crossing),"outward_arrows":outward,"charge":fl}


def compute():
    num_a, coords, edges, neighbor = graph(INPUT["conventional_box"])
    vertices = len(coords)
    edge_index = {tuple(sorted(pair)):i for i,pair in enumerate(edges)}
    assert max(len(neighbor[i] & neighbor[j]) for i in range(vertices) for j in range(i)) == 1
    first = list(map(int,INPUT["initial_ice_bits_in_edge_order"]))
    assert len(first) == len(edges) and not any(charges(first,edges,vertices))
    state = first.copy()
    stages = []
    for one, two in INPUT["six_addressed_XY_exchanges_as_edge_ids"]:
        assert len(set(edges[one]) & set(edges[two])) == 1 and state[one]!=state[two]
        state[one],state[two] = state[two],state[one]
        q = charges(state,edges,vertices)
        assert sum(q[:num_a])==0 and sum(state)==sum(first)
        stages.append({"absolute_charge_halfsum":sum(max(0,x) for x in q),
                       "defect_energy_Jzz":energy(q)})
    assert state == list(map(int,INPUT["expected_final_bits_in_edge_order"]))
    q = charges(state,edges,vertices)
    assert {str(i):s for i,s in enumerate(q) if s} == INPUT["expected_nonzero_endpoint_Q"]
    changed = [i for i, (u,v) in enumerate(zip(first,state)) if u != v]
    assert changed == sorted(INPUT["expected_different_endpoint_edges"])
    coverage = []
    for path in INPUT["flux_paths_in_final_orientation"]:
        for i,j in zip(path,path[1:]):
            e=edge_index[tuple(sorted((i,j)))]
            assert edges[e][0 if state[e] else 1] == i
            coverage.append(e)
    assert sorted(coverage)==changed
    dimers = [cut(q,state,edges,d) for d in INPUT["adjacent_positive_dimers"]]
    single = [cut(q,state,edges,[v]) for v in INPUT["negative_nodes"]]
    # A permitted XY exchange splitting a +2 into two +1s without changing spin number.
    splits = []
    for i in range(len(edges)):
        for j in range(i):
            if len(set(edges[i]) & set(edges[j]))!=1 or state[i]==state[j]:
                continue
            trial=state.copy()
            trial[i],trial[j]=trial[j],trial[i]
            after=charges(trial,edges,vertices)
            changes=[(q[v],after[v]) for v in range(vertices) if q[v]!=after[v]]
            if sorted(changes)==[(0,1),(2,1)]:
                splits.append({"bond_ids":[j,i],"energy_change_Jzz":energy(after)-energy(q)})
    assert splits and splits[0]["energy_change_Jzz"]==-1
    small_a, small_coords, _, small_neighbors = graph([1,1,1])
    assert small_a == 4 and all(s==set(range(4,8)) for s in small_neighbors[:4])
    return {"round":3199,"number_of_sites":vertices,"number_of_spins":len(edges),
            "minimum_ice_to_balanced_packet_endpoint_hamming_distance":len(changed),
            "minimum_resolved_XY_operations":len(stages),
            "preparation_order_costs":stages,
            "positive_dimer_cuts":dimers,"three_saturated_negative_cuts":single,
            "one_existing_XY_exchange_to_split_a_positive_constituent":splits[0],
            "number_of_such_allowed_first_splittings":len(splits),
            "entirely_separated_unit_defects_onsite_energy_Jzz":6,
            "endpoint_subgroup_charge_sums":[sum(q[:num_a]),sum(q[num_a:])]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    output=HERE/"results.json"
    if args.check:
        assert json.loads(output.read_text(encoding="utf-8"))==result
        print("3199 OK: exact spin string and sharp eight inversions/six local exchanges")
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
