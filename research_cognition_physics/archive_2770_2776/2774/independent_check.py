"""Discrete reaction histories with exact momentum conservation and identical exterior packets."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path


def history():
    events=defaultdict(int)
    for cfg in itertools.product((0,1), repeat=3):
        t=sum(cfg)
        x=cfg[0]-cfg[1]
        events[(t,x)]+=(-1)**t
    # Local reaction coefficient +1 means one left plus one right becomes one rest.
    dx={-1:-1,0:1,1:-1}
    ep={-1:(1,-1),0:(2,0),1:(1,1)}
    changes=defaultdict(list)
    for (t,x), sign in events.items():
        for component in (0,1):
            assert sum(ep[v][component]*sign*dx[v] for v in dx)==0
        for v in dx:
            intercept=x-v*t
            changes[v,intercept].append((t,sign*dx[v]))
    # Prepare physically positive stocks on the incoming legs. Each outgoing leg
    # has exactly its original population after the last reaction on that line.
    for trace in changes.values():
        stock=3
        for _,count in sorted(trace):
            stock+=count
            assert stock>=0
        assert stock==3
    return events, changes, ep


def flux(changes, ep, tau, orientation, degree):
    values=[Q(0),Q(0)]
    for (vel,x0), trace in changes.items():
        energy,momentum=ep[vel]
        pminus=energy-orientation*momentum
        if pminus==0:continue
        crossing=(tau+orientation*x0)/(1-orientation*vel)
        diff=sum(count for t,count in trace if t<crossing)
        assert all(t!=crossing for t,_ in trace)
        score=pminus*crossing**degree
        values[0]+=3*score
        values[1]+=(3+diff)*score
    return values


def run():
    events,changes,ep=history()
    tau=Q(1,2)
    rows=[]
    for s in [-1,1]:
        for deg in range(3):
            first,second=flux(changes,ep,tau,s,deg)
            expect=0 if deg<2 else -1
            assert second-first==expect
            rows.append({"null_orientation":s,"polynomial_degree":deg,
                         "baseline":str(first),"reaction":str(second),
                         "difference":str(second-first)})
    # Other timelike profiles with nonzero alternatives cannot disappear from a
    # different closing face unless those complete exterior records are matched.
    end=[(v,x,3,sum(n for _,n in terms)) for (v,x),terms in changes.items()]
    assert all(delta==0 for _,_,_,delta in end)
    return {"checks":"PASS","eight_signed_reactions":len(events),
            "finite_incoming_tracks":len(changes),"real_nonnegative_stocks":True,
            "identical_exterior_energy_momentum_by_track":True,"null_slice":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args=p.parse_args()
    blob=(json.dumps(run(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert blob==path.read_bytes()
    else:
        with path.open("xb") as f:f.write(blob)
    print("2774 independent verified",hashlib.sha256(blob).hexdigest()[:12])
