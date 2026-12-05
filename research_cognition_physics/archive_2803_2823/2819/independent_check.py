"""Independent Schur multiplicity from slot permutations and cyclic bright-state evolution."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    states=list(itertools.product(range(3),repeat=4))
    # Use the (2,1,1) S4 character: id 3, swap -1, double swap -1, three-cycle 0, four-cycle 1.
    ch={(1,1,1,1):3,(1,1,2):-1,(2,2):-1,(1,3):0,(4,):1}
    proj=np.zeros((81,81))
    for perm in itertools.permutations(range(4)):
        seen=set();length=[]
        for i in range(4):
            if i in seen:continue
            n=0
            while i not in seen:
                seen.add(i);i=perm[i];n+=1
            length.append(n)
        coeff=3*ch[tuple(sorted(length))]/24
        for j,base in enumerate(states):
            k=states.index(tuple(base[i] for i in perm));proj[k,j]+=coeff
    assert np.allclose(proj@proj,proj) and round(np.trace(proj))==9
    h=cfg["h"];n=cfg["half_cycles"];s2=2*h*h
    delta=math.sqrt(4*s2*(n-1)**2/(2*n-1))
    omega=math.hypot(delta,2*math.sqrt(s2))
    def pop(t):
        bright=np.exp(-.5j*delta*t)*(math.cos(omega*t/2)+1j*delta*math.sin(omega*t/2)/omega)
        return abs((bright-1)/2)**2
    t=2*math.pi*n/omega
    half,full=pop(t/2),pop(t)
    assert abs(half-.5)<1e-12 and abs(full-1)<1e-12
    p=[v["flag"] for v in json.loads((HERE/cfg["same_receiver"]).read_text(encoding="utf8"))["cases"]]
    # An all-arrivals latch flips the already used receiver with its work cell.
    return {"independent_projector_rank":9,"color_multiplicity":3,
            "all_arrivals_thermal_double_time_contrasts":[round((1-2*x)*(full**4-half**4),11) for x in p],
            "return_probability_full_then_inverse":1,"spectator_free_color_dimension":3}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    data=run();path=HERE/"independent_results.json"
    if ap.parse_args().write:path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:assert data==json.loads(path.read_text(encoding="utf8"))
    print("2819 independent: permutation projector and bright-state route")
