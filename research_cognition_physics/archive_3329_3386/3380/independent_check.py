"""Identical one-time pump readouts with different three-time histories."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def evaluate(cfg):
    pg,pe=cfg["ground_and_excited_site_half_step_fit"]
    transition=np.array([[pg,1-pg],[1-pe,pe]])
    n=cfg["half_steps"]
    observe=np.array(cfg["three_half_steps"])-1
    paths=np.array(list(itertools.product((0,1),repeat=n)))
    before=np.column_stack((np.zeros(len(paths),int),paths[:,:-1]))
    p=transition[before,paths].prod(axis=1)
    # A localized successful half-step moves by +/- one short site. A band flip stays in place.
    increments=(1-before-paths)
    positions=np.cumsum(increments,axis=1)/2
    coarse=paths[:,observe]@np.array([4,2,1])
    codes=np.array(list(itertools.product((0,1),repeat=3)))
    base=np.bincount(coarse,weights=p,minlength=8)
    parity=1-2*(codes.sum(axis=1)%2)
    lower=-float(np.min(base[parity>0]))
    upper=float(np.min(base[parity<0]))
    rows={}
    adjacent=(2*before+paths)
    adjacent_p=np.stack([np.bincount(col,weights=p,minlength=4) for col in adjacent.T])
    for name,delta in (("lower",lower),("markov",0.),("upper",upper)):
        q=p*(1+delta*parity[coarse]/base[coarse])
        q=np.maximum(0,q)
        assert np.isclose(q.sum(),1)
        joint=np.bincount(coarse,weights=q,minlength=8)
        prob=q@paths
        com=q@positions
        assert np.max(abs(q@positions-p@positions))<1e-14
        assert np.max(abs(q@paths-p@paths))<1e-14
        assert np.max(abs(np.stack([np.bincount(col,weights=q,minlength=4) for col in adjacent.T])-adjacent_p))<1e-14
        rows[name]={"deformation":delta,"all_three_in_excited":joint[7],
                    "excited_ground_excited":joint[5],"end_excited_given_excited_then_ground":joint[5]/sum(joint[4:6]),
                    "known_condition_probability":float(sum(joint[4:6])),
                    "each_excited_population":prob.tolist(),"cloud_centroid_long_cells":com.tolist(),
                    "final_cloud_variance":float(q@(positions[:,-1]-com[-1])**2)}
    return rows


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=1e-13,rtol=1e-9)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=evaluate(json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf8")))
    f=ROOT/"independent_results.json"
    if args.check:
        check(out,json.loads(f.read_text(encoding="utf8")))
        print("3380 three-time pump ambiguity and identical adjacent-pair readouts verified")
    else:
        f.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
