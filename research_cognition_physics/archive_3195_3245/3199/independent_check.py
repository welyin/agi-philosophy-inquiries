"""Periodic spin ice with five named charge packets: translation and form factor."""

import argparse
import cmath
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
SIDE = 4


def site(sub, x, y, z):
    return (sub, x % SIDE, y % SIDE, z % SIDE)


def diamond():
    edges = []
    for x,y,z in product(range(SIDE),repeat=3):
        a = site(0,x,y,z)
        for dx,dy,dz in ((0,0,0),(-1,0,0),(0,-1,0),(0,0,-1)):
            edges.append((a,site(1,x+dx,y+dy,z+dz)))
    return edges


def prepare(edges, charges, prescribed):
    """Assign every edge one tail, filling exactly Q+2 outgoing slots per site."""
    vertices = sorted({v for pair in edges for v in pair})
    fixed_count = Counter(prescribed.values())
    choices = {v:[(v, j) for j in range(2+charges.get(v,0)-fixed_count[v])]
               for v in vertices}
    matched = {}
    def place(edge_index, tried):
        for v in edges[edge_index]:
            for slot in choices[v]:
                if slot in tried:
                    continue
                tried.add(slot)
                if slot not in matched or place(matched[slot],tried):
                    matched[slot] = edge_index
                    return True
        return False
    result = dict(prescribed)
    for i,edge in enumerate(edges):
        if edge not in prescribed:
            assert place(i,set())
    for (v,_),i in matched.items():
        result[edges[i]] = v
    return result


def read_charges(edges, tails):
    counts = Counter(tails.values())
    return {v:counts[v]-2 for edge in edges for v in edge if counts[v] != 2}


def scattering(charges, h):
    # In primitive fcc coordinates B is displaced by (a1+a2+a3)/4 from A.
    total = 0j
    for (sub,x,y,z),q in charges.items():
        fractional = [x+sub/4, y+sub/4, z+sub/4]
        angle = 2*math.pi*sum(i*j for i,j in zip(h,fractional))/SIDE
        total += q*cmath.exp(1j*angle)
    return total


def all_checks():
    edge_list = diamond()
    left, center, right = site(0,0,0,0),site(1,0,0,0),site(0,1,0,0)
    route = [left,site(1,0,-1,0),site(0,1,-1,0),site(1,1,-1,0),right]
    second_a, second_b = site(0,2,2,2),site(1,2,2,2)
    sources = {left:1, center:2, second_a:2, second_b:1,
               site(0,0,2,2):-2,site(0,2,0,2):-2,site(1,2,2,0):-2}
    prescribed = {tuple(sorted((a,b))):a for a,b in zip(route,route[1:])}
    assert all(e in edge_list for e in prescribed)
    tails = prepare(edge_list,sources,prescribed)
    assert read_charges(edge_list,tails) == sources
    old_tails = dict(tails)
    def neighbors(v):
        return {b if a==v else a for a,b in edge_list if a==v or b==v}
    assert neighbors(left) & neighbors(right) == {center}
    steps = []
    original_spin_sum = sum(1 if v[0] == 0 else -1 for v in tails.values())/2
    for i,v in enumerate(route):
        values = read_charges(edge_list,tails)
        expected = dict(sources)
        del expected[left]
        expected[v] = 1
        assert values == expected
        spin_difference = sum(1 if s[0] == 0 else -1 for s in tails.values())/2-original_spin_sum
        if i % 2 == 0:
            assert spin_difference == 0
        steps.append({"mobile_plus_one": list(v), "delta_sum_Sz":spin_difference,
                      "sum_Q2_all":sum(q*q for q in values.values()),
                      "contact_with_center": int(v in neighbors(center))})
        if i+1 < len(route):
            nxt = route[i+1]
            e = tuple(sorted((v,nxt)))
            assert tails[e] == v
            tails[e] = nxt
    # Genuine internal flip: initially center -> left; exchange left/center occupancies.
    original = dict(sources)
    swapped = dict(sources)
    swapped[left],swapped[center] = 2,1
    center_edge = tuple(sorted((left,center)))
    assert old_tails[center_edge] == center
    old_tails[center_edge] = left
    assert read_charges(edge_list,old_tails) == swapped
    states = [original,swapped]
    h = (1,1,2)
    packet = [abs(scattering(s,h))**2 for s in states]
    isolated = [abs(scattering({v:s[v] for v in (left,center)},h))**2 for s in states]
    assert max(abs(z-5.) for z in isolated) < 1e-12
    assert abs(packet[0]-packet[1]) > 1.
    t, binding = 1., 2.
    transfer = 4*t*t/(4*t*t+binding*binding)
    return {"primitive_cells_per_axis":SIDE, "vertices":2*SIDE**3, "edges":len(edge_list),
            "neutral_packet":sum(sources.values()),"shortest_alternative_length":len(route)-1,
            "single_link_steps":steps,"full_packet_Qs": [[list(v),q] for v,q in sorted(sources.items())],
            "interference_reciprocal_indices": list(h),
            "original_and_swapped_full_amplitudes": [[round(scattering(s,h).real,9),round(scattering(s,h).imag,9)] for s in states],
            "isolated_intensities": [round(x,9) for x in isolated],
            "full_intensities": [round(x,9) for x in packet],
            "uncompensated_two_addressed_pulses_at_binding_over_t_2":
                {"each_selected_pair":transfer,"full_target":transfer**2}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = all_checks()
    if parser.parse_args().check:
        assert result == json.loads(OUT.read_text(encoding="utf-8"))
        print("3199 independent check passed")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
