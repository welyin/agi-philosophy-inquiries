from pathlib import Path
import json
import math
import sys

import numpy as np


def run():
    q=Path(__file__).resolve().parent
    cfg=json.loads((q/"inputs.json").read_text(encoding="utf8"))
    fit=json.loads((q/cfg["flavor_source"]).read_text(encoding="utf8"))
    point=fit["same_two_tensor_mixed_type_I_and_II"][cfg["case"]]
    m=np.array(point["low"]["masses_eV"])
    t=np.linspace(.98,1.02,31)*math.pi/(4*max(m))
    p=np.linspace(0,min(m)/4,41)
    ee=np.hypot(m[None,:,None],p[:,None,None])
    exact=(m[None,:,None]/ee * np.sin(ee*t))**2
    floor=exact.min()
    assert floor>.0015 and floor>=.98**2*(min(m)/max(m))**2/4
    # Arbitrarily choose discrepant right bases and nonzero Majorana phases,
    # explicitly invert the off-shell left mass-squared kernel on both sides.
    z=np.exp(2j*np.pi/3)
    u=(z**np.outer(range(3),range(3)))/math.sqrt(3)
    right=u@np.diag(np.exp(1j*np.array([.4,-1.2,.7])))
    md=u@np.diag(m)@right.conj().T
    vm=u@np.diag(np.exp(1j*np.array([0,.6,-.2])))
    majorana=vm.conj()@np.diag(m)@vm.conj().T
    md2=md@md.conj().T
    mm2=majorana.conj()@majorana
    off=np.linalg.norm(np.linalg.inv(.006*np.eye(3)+md2)-np.linalg.inv(.006*np.eye(3)+mm2))
    assert off<1e-11
    return dict(exact_window_min_on_quadrature=float(floor),
                random_basis_left_resolvent_gap=float(off),
                rank_floor_from_input=float(.98**2*(min(m)/max(m))**2/4))


if __name__=="__main__":
    out=run()
    f=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:
        old=json.loads(f.read_text(encoding="utf8"))
        for k in out: np.testing.assert_allclose(out[k],old[k],atol=2e-12,rtol=2e-12)
    else:f.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("2829 independent: finite chirality windows, generic phases and resolvent inversion")
