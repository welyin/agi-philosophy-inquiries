"""Six-step flux witness, analytic weak-hopping sign and finite-cell interferometry."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf8"))
Q=json.loads((ROOT/P["parent"]).read_text(encoding="utf8"))
ARMS=np.array(Q["bare_reference_t_beta"])
PAULI=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
GATES=np.concatenate((np.eye(2,dtype=complex)[None],1j*PAULI))
MASS=abs(np.diff(Q["onsites_reference"])[0])/2


def squared_hops(n,flux):
    shape=(n,n,n)
    b=np.zeros((2*n**3,2*n**3),complex)
    for site in np.ndindex(shape):
        end=2*np.ravel_multi_index(site,shape)
        signs=(1,1,(-1)**site[0],(-1)**(site[0]+site[1])) if flux else (1,)*4
        for j in range(4):
            source=np.array(site)
            if j:
                source[j-1]-=1
            start=2*np.ravel_multi_index(source%n,shape)
            b[end:end+2,start:start+2]+=signs[j]*ARMS[j]*GATES[j]
    return np.maximum(0,np.linalg.eigvalsh(b.conj().T@b))


def stable_remainder(y):
    root=np.sqrt(1+y)
    return y**3*(root+3)/(8*(root+1)**3)


def run():
    x0,x1=[squared_hops(P["cells"],flux) for flux in (False,True)]
    triples=sum(math.prod(group)**2 for group in itertools.combinations(ARMS,3))
    sixth=12*triples
    moment_diff=[float(np.mean(x1**j)-np.mean(x0**j)) for j in (1,2,3)]
    assert np.allclose(moment_diff,[0,0,sixth],atol=2e-13)
    weak=[]
    for s in P["weak_amplitudes"]:
        x=(s*sum(ARMS)/MASS)**2
        lead=-1.5*triples*s**6/MASS**5
        bound=4*MASS*(5/128)*x**4/(1-x)
        diff=-2*MASS*(np.mean(stable_remainder(x1*(s/MASS)**2))-
                      np.mean(stable_remainder(x0*(s/MASS)**2)))
        assert abs(diff-lead) < bound < -lead
        weak.append({"amplitude":s,"leading_energy_difference_per_cell":lead,
                     "rigorous_remainder_bound":bound,"direct_finite_difference":diff})
    exact=-2*(np.mean(np.sqrt(MASS**2+x1))-np.mean(np.sqrt(MASS**2+x0)))
    trace=[]
    for t in P["local_wait_times"]:
        r=[float(np.mean(np.cos(t*np.sqrt(MASS**2+x)))) for x in (x0,x1)]
        trace.append({"time":t,"zero_flux":r[0],"pi_flux":r[1],"pi_minus_zero":r[1]-r[0]})
    return {"spin_averaged_moment_differences":moment_diff,"six_step_loop_prediction":sixth,
            "weak_hopping":weak,"full_strength_finite_energy_difference_per_cell":exact,
            "real_local_return_amplitude":trace}


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-17),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    f=ROOT/"independent_results.json"
    if args.check:
        saved=json.loads(f.read_text())
        # First two moments cancel exactly in arithmetic over the gates.
        assert max(abs(value) for value in result["spin_averaged_moment_differences"][:2])<5e-13
        result["spin_averaged_moment_differences"][:2]=[0.,0.]
        saved["spin_averaged_moment_differences"][:2]=[0.,0.]
        compare(result,saved)
        print("3382 six-link sign, finite energy and local return checks passed")
    else:
        f.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
