"""Enumerate all sign assignments and all possible nonzero-edge graphs (3 by 3)."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent
DATA=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
MASKS=range(8)
EDGES=list(itertools.product(range(3),repeat=2))


def anomalies(v):
    q,u,d,l,e=v
    return (2*q-u-d,2*q-4*u+2*d,3*q-3*l,
            6*q-192*u+24*d-54*l+216*e,
            6*q-12*u+6*d-6*l+6*e)


def choices(edges,positive_tau):
    total=0
    for up,down in itertools.product(MASKS,repeat=2):
        k=up.bit_count()
        if down.bit_count()!=k or any(((up>>i)^(down>>j))&1 for i,j in edges):
            continue
        multiplicity=math.comb(3,k)
        l_options=(math.comb(2,k-1) if 1<=k<=3 else 0) if positive_tau else multiplicity
        total+=multiplicity**3*l_options  # three singlet-role triples and L
    return total


def graph_classification():
    counts=[0]*10
    for mask in range(1<<9):
        selected=[e for i,e in enumerate(EDGES) if mask&(1<<i)]
        # A subset of disconnected components carrying equal numbers of both
        # types is the same as nonconstant balanced signs on all incidences.
        if choices(selected,False)==2:
            counts[len(selected)]+=1
    return counts


def run():
    counts={}
    for v in itertools.product(range(-3,4,2),repeat=5):
        if not any(anomalies(v)):
            assert len(set(v))==1
            counts[v[0]]=math.comb(3,(v[0]+3)//2)**5
    assert len(counts)==4
    stars=[[(1,j) for j in range(k)] for k in range(4)]
    accepted=[choices(s,False) for s in stars]
    anchored=[choices(s,True) for s in stars]
    assert accepted[0]==1460 and accepted[-1]==2 and anchored[-1]==1
    all_graphs=graph_classification()
    assert all_graphs[:4]==[0,0,0,6]
    channels=DATA["BESIII"]["channels"]+[DATA["BABAR"]]
    floors=[]
    for row in channels:
        b,stat,sys=row["branching_percent"]
        floor=max(0.,(b-3*(stat+sys))/100)
        floors.append({"channel":row["channel"],"hypothetical_B_floor":round(floor,8),
                       "other_amplitude_threshold":round(math.sqrt(floor),8)})
    r, minus, plus = DATA["CMS_W_cb"]["fitted_signal_strength_central_minus_plus"]
    cms_interval = [round(r-minus, 3), round(r+plus, 3)]
    assert cms_interval[0] > 0
    return {"CMS_W_cb_published_one_sigma_strength_interval":cms_interval,
            "anomaly_only_labelled_gauge_signs":sum(counts.values()),
            "by_net_sign_gauge_basis":{str(k):n for k,n in counts.items()},
            "mass_active_components_bookkept_separately":{"star_edges_0_1_2_3":accepted,
                 "same_with_tau_anchor":anchored},
            "selecting_graphs_by_positive_edge_count_0_through_9":all_graphs,
            "spectral_norm_floors":floors}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    out=HERE/"results.json"
    if parser.parse_args().check:
        if raw!=out.read_bytes():
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(raw)
    print("2563 main",hashlib.sha256(raw).hexdigest()[:12])
