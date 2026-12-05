"""Reconstruct the mixed Ramsey probability via density matrices and its unselected energy kick."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

HERE=Path(__file__).resolve().parent
def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    previous=json.loads((HERE/cfg["preparations"]).read_text(encoding="utf8"))["cases"]
    H=np.array([[1,1],[1,-1]])/math.sqrt(2)
    plus_y=np.array([[1,-1j],[1j,1]])/2
    nodes,weights=hermgauss(24)
    values=[]
    for item in previous:
        pop=item["flag"]
        reset=H@np.diag([1-pop,pop])@H
        assert np.allclose(reset.diagonal(),[.5,.5])
        for mu,var in ((.05,1234.),(-.05,1234.),(0.,49152.)):
            readout=0.
            for x,weight in zip(nodes,weights,strict=True):
                angle=cfg["alpha"]*(mu+math.sqrt(2*var)*x)/2
                gate=np.diag(np.exp(1j*angle*np.array([-1,1])))
                readout+=weight*np.trace(plus_y@gate@reset@gate.conj().T).real/math.sqrt(math.pi)
            expected=(1+(1-2*pop)*math.exp(-cfg["alpha"]**2*var/2)*math.sin(cfg["alpha"]*mu))/2
            assert abs(readout-expected)<1e-13
            values.append(float(readout))
    # Mode Hamiltonians are quadratic. Check source sign and integrated switch at two unequal masses.
    kick=cfg["alpha"]/2
    increments=[]
    for m in (1,2):
        omega=math.hypot(.73,m)
        ps=np.linspace(*cfg["window"],33)
        drive=np.exp(1j*omega*ps).mean()*kick
        base=.42-.17j
        avg=sum(abs(base+sign*drive)**2/2 for sign in (-1,1))/2-abs(base)**2/2
        assert abs(avg-abs(drive)**2/2)<2e-15
        increments.append(avg)
    return {"gaussian_density_matrix_readouts":values,"two_mode_energy_increments":increments}
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    res=run();path=HERE/"independent_results.json"
    if parser.parse_args().write:path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    else:
        prior=json.loads(path.read_text(encoding="utf8"))
        for k,v in res.items():np.testing.assert_allclose(v,prior[k],atol=1e-13)
    print("2803: thermal density matrices and signed impulses in both mass modes")
