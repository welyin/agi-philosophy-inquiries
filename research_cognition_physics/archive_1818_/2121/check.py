"""Source-compiled quartet response, checked by moving actual charged roles."""
import argparse
import hashlib
import itertools
import json
from collections import deque
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
NODES = "ABCDXY"


def energy(edge, n):
    a, b, c = edge[3:]
    return a*n*n+b*n**4+c*n


def occupied(n):
    return tuple(int(n*sign>=k) for sign in (1,-1) for k in (1,2,3))


def level_gaps(edge):
    return tuple(energy(edge,k*sign)-energy(edge,(k-1)*sign)
                 for sign in (1,-1) for k in (1,2,3))


def tree_path(edges, start, end):
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        if node == end:
            return path
        for i, edge in enumerate(edges[:5]):
            a, b = edge[:2]
            target = b if node == a else a if node == b else None
            if target is not None and target not in seen:
                queue.append((target,path+[(i,1 if node==a else -1)]))
                seen.add(target)
    raise ValueError((start,end))


def moved(cfg, pair_paths, switches, root_sign, shortcut=False):
    edges = cfg["edges"]+([cfg["optional_shortcut"]] if shortcut else [])
    n0 = [edge[2] for edge in edges]
    flux = n0.copy()
    stock = [cfg["bank_plus_field_per_edge"]-energy(e,n) for e,n in zip(edges,flux)]
    initial_stock = stock.copy()
    site = [cfg["root_site"]]*4
    charges = [root_sign,-root_sign,-root_sign,root_sign]
    operations = []

    def hop(body, i, direction):
        e=edges[i]
        depart, arrive = e[:2] if direction==1 else e[1::-1]
        assert site[body] == depart
        n=flux[i]
        flux[i]+=direction*charges[body]
        delta=energy(e,flux[i])-energy(e,n)
        changes=[b-a for a,b in zip(occupied(n),occupied(flux[i]))]
        assert sum(map(abs,changes))==1
        gaps=level_gaps(e)
        assert min(gaps)>0 and sum(change*gap for change,gap in zip(changes,gaps))==delta
        stock[i]-=delta
        assert cfg["flux_window"][0]<=flux[i]<=cfg["flux_window"][1]
        assert 0<=stock[i]<=cfg["bank_plus_field_per_edge"]
        assert stock[i]+energy(e,flux[i])==cfg["bank_plus_field_per_edge"]
        site[body]=arrive
        for node in NODES:
            received=sum((int(e[1]==node)-int(e[0]==node))*(f-f0)
                         for e,f,f0 in zip(edges,flux,n0))
            assert received==sum(q for q,v in zip(charges,site) if v==node)

    def go(body,path):
        for i,sign in path:
            hop(body,i,sign)
            operations.append((body,i,sign))

    for index, (route,switch) in enumerate(zip(pair_paths,switches)):
        a,b=route
        positive,negative=(2*index,2*index+1) if index==0 else (2*index+1,2*index)
        if switch==-1:
            positive,negative=negative,positive
        # Send both partners to the departure leaf, then send only one onwards.
        for body in (negative,positive):
            go(body,tree_path(edges,site[body],a))
        if shortcut and route in ("BD","DB"):
            path=[(5,1 if a=="B" else -1)]
        else:
            path=tree_path(edges,a,b)
        go(positive,path)
    payment=sum(initial_stock)-sum(stock)
    final_stock=sum(stock)
    for body,i,sign in reversed(operations):
        hop(body,i,-sign)
    assert flux==n0 and stock==initial_stock and site==[cfg["root_site"]]*4
    return payment,final_stock,len(operations)


def double_cost(cfg,pair,shortcut=False):
    costs=[moved(cfg,[pair,pair],[s,s],1,shortcut)[0] for s in (1,-1)]
    assert sum(costs)%2==0
    return sum(costs)//2


def crossed(cfg,pair1,pair2,shortcut=False):
    tags=[]
    exposures=[]
    counts=[]
    for root in (1,-1):
        total=0
        accumulator=0
        individual=[]
        count=0
        for s,t in itertools.product((1,-1), repeat=2):
            w,bank,hops=moved(cfg,[pair1,pair2],[s,t],root,shortcut)
            total+=s*t*w
            accumulator=(accumulator-s*t*bank)%cfg["degenerate_sum_register_modulus"]
            individual.append(w)
            count+=2*hops
        assert accumulator==total%cfg["degenerate_sum_register_modulus"] and total%4==0
        tags.append(total//4)
        exposures.append(individual)
        counts.append(count)
    assert tags[0]==tags[1] and counts[0]==counts[1]
    return {"chi":tags[0],"raw_payments_by_root":exposures,"full_forward_reverse_hops":counts[0]}


def contract(cfg,shortcut):
    pairs=["AB","CD","AC","AD","BC","BD"]
    d={p:double_cost(cfg,p,shortcut) for p in pairs}
    q={p+"_"+r:crossed(cfg,p,r,shortcut) for p,r in
       [("AB","CD"),("AC","BD"),("AD","BC"),("AC","DB")]}
    predicted=d["AD"]+d["BC"]-d["AC"]
    if not shortcut:
        assert sorted([d["AB"]+d["CD"],d["AD"]+d["BC"],d["AC"]+d["BD"]])==[28,124,124]
        for a,b,c,d1 in itertools.permutations("ABCD"):
            get=lambda u,v:d["".join(sorted((u,v)))]
            measured=crossed(cfg,a+b,c+d1)["chi"]
            assert 4*measured==get(a,d1)+get(b,c)-get(a,c)-get(b,d1)
    return {"two_copropagating_dipoles":d,"cross_receipts":q,"heldout_BD_tree_prediction":predicted}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    children=runpy.run_path(str(HERE/cfg["old_family_gate"]))["children"]
    assert children(0,0)==(1,1)
    assert children(1,0)==(3,2)
    assert json.loads((HERE/cfg["old_link_and_bank"]).read_bytes())["link_reserve_in_electric_units"]==4
    active=contract(cfg,False)
    other=contract(cfg,True)
    for route in cfg["trained_double_transport_pairs"]:
        assert active["two_copropagating_dipoles"][route]==other["two_copropagating_dipoles"][route]
    assert active["cross_receipts"]["AC_BD"]["chi"]==24
    assert other["cross_receipts"]["AC_BD"]["chi"]==0
    assert active["cross_receipts"]["AC_BD"]["raw_payments_by_root"][0]!=active["cross_receipts"]["AC_BD"]["raw_payments_by_root"][1]
    edge=cfg["edges"][2]
    n=edge[2]
    single=(energy(edge,n+1)+energy(edge,n-1)-2*energy(edge,n))/2
    # The Gram matrix of the two final pointer states gives the Bell return.
    challenge=active["cross_receipts"]["AC_BD"]
    raw=challenge["raw_payments_by_root"]
    final_tags=[sum(a*b for a,b in zip((1,-1,-1,1),rows)) for rows in raw]
    f_coarse=(1+int(final_tags[0]==final_tags[1]))/2
    f_first_page=(1+int(raw[0][0]==raw[1][0]))/2
    assert final_tags==[96,96] and f_coarse==1 and f_first_page==0.5
    return {"three_births_from_one_O":["C_s","B_minus_s","C_minus_s","B_s"],
            "physically_registered_cell_energies_positive_then_negative":
                {"".join(e[:2]):level_gaps(e) for e in cfg["edges"]},
            "tree":active,"additional_BD_route":other,"central_single_step_metric":single,
            "root_Bell_fidelity_coarse_only_and_first_raw_page":[f_coarse,f_first_page],
            "quadratic_extrapolation_of_chi_from_single_step":2*single,
            "registered_BD_prediction_error_in_J":3*cfg["each_training_error_in_J"],
            "registered_chi_prediction_error_in_J":cfg["each_training_error_in_J"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(calculate(),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==raw,"stored material quartet numbers differ"
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
