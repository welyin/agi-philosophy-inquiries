"""Independent finite-bank consequence of Dago/Ciliberto/Bellon Eq. (8)."""
from math import ceil, exp, log, pi, prod
from pathlib import Path
import hashlib
import json
import sys

from itertools import product


def fmt(a):
    return float(f"{a:.9g}")


def params(tau,Q):
    lam=2*pi*1.35/Q # time unit ms
    length=2*tau+2
    base=exp(-lam*(tau+2))*(2-lam*tau)
    return lam,length,base


def frozen_cycle(tau,bank_positions,n,Q=100):
    slots=sorted(bank_positions)
    gaps=[(slots[(i+1)%len(slots)]-p)%n for i,p in enumerate(slots)]
    assert len({p for p in slots})==3 and all(sum((t-bank)%n in slots for bank in range(n))==3 for t in range(n))
    lam,length,base=params(tau,Q)
    gains=[base*exp(-lam*length*(d-1)) for d in gaps]
    x=0
    for a in gains:
        x=1+a*x
    x=x/(1-prod(gains))
    first=x
    temps=[]
    idle=[]
    for d,a in zip(gaps,gains):
        temps.append(1+x)
        idle.append(x*exp(-lam*(tau+2))*(1-exp(-lam*length*(d-1))))
        x=1+a*x
    assert abs(first-x)<1e-11 and max(temps)<4
    return {"slots_for_one_hardware_cell":slots,"period":n,"gaps":gaps,"max_peak_over_T0":fmt(max(temps)),
            "extra_idle_bath_heat_per_event_kBT0_at_Q100":fmt(sum(idle))}


def solve():
    result={}
    for tau,n,offsets in [(1,11,(0,3,7)),(3,6,(0,2,4))]:
        lam,length,base=params(tau,100)
        min_ratio=1+log(base/(2/3))/(lam*length)
        assert ceil(3*min_ratio)==n
        a=frozen_cycle(tau,offsets,n)
        for Q in [80,90,95]:
            assert frozen_cycle(tau,offsets,n,Q)["max_peak_over_T0"]<=a["max_peak_over_T0"]
        a["cell_count_lower_bound_before_ceiling"]=fmt(3*min_ratio)
        result[f"{tau}ms"]=a
    odd1=frozen_cycle(1,[0,3,6],11)
    odd3=frozen_cycle(3,[0,1,4],7)
    lam,length,base=params(3,100)
    banned=[]
    for sequence in [[1,1],[1,3,1,3,1]]:
        x=1.
        for delta in sequence:
            x=1+base*exp(-lam*length*(delta-1))*x
        assert x>3
        banned.append(fmt(x))
    def forbidden(seq):
        return (any(a==b==1 for a,b in zip(seq,seq[1:])) or tuple(seq)==(1,3,1,3,1))
    assert all(forbidden(seq) for seq in product((1,3,5,7,9),repeat=5) if sum(seq)<11)
    assert ceil(3*11/5)==7
    return {"source":"Dago, Ciliberto, Bellon, doi:10.1002/apxr.202300074, Figs 4,6 and Eq.(8)",
            "observed_per_setting_initial_trajectories":2000,"observed_erasure_count_per_history":45,
            "full_history_success_from_text_Fig4":{"slow_4_and_6ms":"above 70 percent","fast_1ms":"below 2 percent"},
            "successful_plateau_work_kBT0":{"4ms":1.9,"6ms":1.5},
            "contract":"three writes per issued bit in every slot, mean merging-peak <= 4T0, independent like cells; all Q from 80 to 100",
            "frequency_Hz":1350,"restore_ms":2,"asymptotically_sustainable_ordinary":result,
            "additional_local_flip_contract":{"1ms":odd1,"3ms":odd3,"forbidden_3ms_ending_x":banned},
            "record_limit":"peak bound alone does not guarantee finite error, unbounded lifetime, or addressable recovery",
            "energy_limit":"model heat released during additional passive idle; distinct from successful-only work and calorimetry"}


if __name__=="__main__":
    raw=(json.dumps(solve(),indent=2)+"\n").encode()
    output=Path(__file__).with_name("independent_results.json")
    if sys.argv[1:]==["--check"]:
        assert output.read_bytes()==raw
    elif not sys.argv[1:]:
        with output.open("xb") as f:
            f.write(raw)
    else:
        raise SystemExit("Usage: independent_check.py [--check]")
    print(hashlib.sha256(raw).hexdigest()[:12])
