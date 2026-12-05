"""Finite phase comparisons and store-phase countermodel, with exact integer certificates."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
POINTS = list(itertools.product(range(3), repeat=2))
ZERO = (0,0)
AXES = ((1,0),(0,1))


def add(p, v):
    return tuple(x+y for x,y in zip(p,v))


def parent(p):
    i,j=p
    return ((i,j-1),AXES[1]) if j else ((i-1,0),AXES[0])


def energy(p,s):
    return (1 if s=="A" else 2)*sum(x*x for x in p)


def delta(r,v,s):
    return energy(add(r,v),s)-energy(r,s)


def veczero():
    return [0]*14


def plus(a,b):
    return [x+y for x,y in zip(a,b)]


def minus(a,b):
    return [x-y for x,y in zip(a,b)]


def run():
    # C tree differences relative to the two A pilot increments.
    gauges={("C",ZERO):veczero(),("A",ZERO):veczero()}
    registers=[]
    for p in POINTS[1:]:
        pred,v=parent(p)
        idx=len(registers)
        registers.append((ZERO,pred,v))
        vals=gauges["C",pred].copy()
        vals[idx]-=1
        gauges["C",p]=vals
    # A nonpilot tree differences use the now calibrated two C origin increments.
    for p in POINTS[1:]:
        pred,v=parent(p)
        if pred==ZERO:
            gauges["A",p]=veczero()
        else:
            idx=len(registers)
            registers.append((pred,ZERO,v))
            vals=plus(gauges["A",pred],gauges["C",v])
            vals[idx]+=1
            gauges["A",p]=vals
    assert len(set(registers))==14
    rows=[]
    for v in AXES:
        starts=[p for p in POINTS if add(p,v) in POINTS]
        for a,c in itertools.product(starts, repeat=2):
            acoef=minus(gauges["A",add(a,v)],gauges["A",a])
            ccoef=minus(gauges["C",add(c,v)],gauges["C",c])
            coef=minus(acoef, ccoef)
            typ=(a,c,v)
            if typ in registers:
                assert coef==[int(i==registers.index(typ)) for i in range(14)]
            work=delta(a,v,"A")-delta(c,v,"C")
            assert 0<=8-work<=16
            rows.append((typ,coef,work))
    assert len(rows)==72
    paid=[x for x in rows if x[2]!=0]
    # Independent arbitrary phases at all 18 ports; recover the 58 unused ratios.
    rng=[13,2,24,73,11,52,69,38,80,34,66,23,82,7,16,46,32,19]
    phi={(s,p):rng[j*9+i] for j,s in enumerate(("A","C")) for i,p in enumerate(POINTS)}
    def ratio(typ):
        a,c,v=typ
        return phi["A",add(a,v)]-phi["A",a]-phi["C",add(c,v)]+phi["C",c]
    observations=[ratio(typ) for typ in registers]
    assert all(sum(x*y for x,y in zip(coef,observations))==ratio(typ) for typ,coef,w in rows)
    gap=energy((2,2),"A")-energy((2,2),"C")
    assert gap==-8 and (gap+8)%16==0
    return {
       "port_phase_count_per_displacement":18,"independent_scalar_comparisons":14,
       "remaining_free_phases":4,"checked_direct_unit_transfers":len(rows),
       "holdout_unit_transfers":len(rows)-14,
       "all_nonzero_work_events_in_grid_catalog":len(paid),
       "registered_two_particle_energy_changes_in_Delta":sorted(set(w for _,_,w in rows)),
       "strongest_holdout_noise_amplification_l1":max(sum(map(abs,coef)) for typ,coef,w in rows if typ not in registers),
       "tested_exchange_list_A_lower_C_lower_unit":[[list(p),list(r),list(v)] for p,r,v in registers],
       "hidden_clock_time_angle_per_Delta":round(math.pi/8,10),
       "doubly_diagonal_energy_imbalance_in_Delta":gap,
       "whole_matter_plus_store_phase_bright_for_both_models":1,
       "independently_store_phase_compensated_diagonal_bright_for_two_models":[1,0],
       "address_dilation_sites":16**2,
       "single_site_ideal_selected_pair_rate_if_pi_flip":1/(16**2)**4,
    }


if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("--check",action="store_true")
    args=pa.parse_args()
    d=run()
    body=json.dumps(d,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    fn=HERE/"results.json"
    if args.check:
        if d!=json.loads(fn.read_text(encoding="utf-8")):
            raise SystemExit("2598 result changed")
        subprocess.run([sys.executable, "-B", str(HERE/"source_check.py"), "--check"],
                       check=True, stdout=subprocess.DEVNULL)
    else:
        fn.write_text(body,encoding="utf-8")
    print("2598 primary",hashlib.sha256(body.encode()).hexdigest()[:12])
