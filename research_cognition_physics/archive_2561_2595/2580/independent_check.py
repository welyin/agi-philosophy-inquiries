"""Same six labels, hidden three-state bath, two exact thermal calibrations."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def exterior_projector():
    triples=list(itertools.combinations(range(6),3))
    vectors=np.zeros((20,4))
    # Color-major order makes all 3-vectors with one of each color have matching signs.
    for weak_indices in itertools.product((0,1),repeat=3):
        j=sum(weak_indices)
        triple=tuple(2*a+b for a,b in enumerate(weak_indices))
        vectors[triples.index(triple),j]=1/math.sqrt(math.comb(3,j))
    return triples,vectors@vectors.T


def result():
    x=(1,4,4)
    y=(2,2,5)
    delta=-math.log(math.prod(y)/math.prod(x))/3
    energies=-np.log(np.array(x)/5)
    interaction=-np.log(np.array(y)/5)-energies-delta
    assert abs(np.sum(interaction))<1e-13
    triples,projector=exterior_projector()
    out=[]
    for temperature_power in (1,2,3):
        a=sum(z**temperature_power for z in x)
        b=sum(z**temperature_power for z in y)
        total=5*a+b
        pop=[F(a,total)]*5+[F(b,total)]
        vals=np.array([float(math.prod(pop[i] for i in tr)) for tr in triples])
        rho3=np.diag(vals)
        leak=np.linalg.norm((np.eye(20)-projector)@rho3@projector)**2
        ratio=F(b,a)
        exact=F(4,9)*(ratio-1)**2/(5+ratio)**6
        assert abs(leak-float(exact))<1e-16
        forward=float(np.trace(projector@rho3@(np.eye(20)-projector)@rho3))
        assert abs(forward-float(exact))<1e-16
        if temperature_power<3:
            assert all(w==F(1,6) for w in pop)
        cond=np.array(y,dtype=float)**temperature_power/b
        quench=-float(cond@interaction)
        out.append({"beta_multiple":temperature_power, "two_conditional_power_sums":[a,b],
                    "cross_odds":str(ratio), "ground_label_population":str(pop[0]),
                    "marked_label_population":str(pop[-1]),"L_exact":str(exact),
                    "L":float(f"{float(exact):.12g}"),"unordered_signed_mean":float(f"{float(2*exact):.12g}"),
                    "conditional_decoupling_work":round(quench,12),
                    "all_start_decoupling_work":round(float(pop[-1])*quench,12)})
    return {"units":"energies measured in beta0^-1","bare_cross_energy":round(delta,12),
            "baseline_acts_on_each_of_six_independent_preparations":True,
            "hidden_bath_size":3,"temperature_tests":out,
            "third_temperature_signed_mean_half":True,"physical_observation":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    txt=json.dumps(result(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"independent_results.json"
    if options.check:
        if path.read_text(encoding="utf-8")!=txt:
            raise SystemExit("stored results differ")
    else:
        path.write_text(txt,encoding="utf-8")
    print("2580 independent",hashlib.sha256(txt.encode("utf-8")).hexdigest()[:12])
