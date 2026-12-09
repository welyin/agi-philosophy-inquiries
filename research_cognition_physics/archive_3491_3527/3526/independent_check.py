"""Predict para-H2+ rotational curvature from frozen proton-electron Coulomb operators."""
import argparse
import json
import math
import runpy
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"independent_inputs.json").read_bytes())
old=runpy.run_path(str(ROOT/CFG["old_solver"]))
constants=json.loads((ROOT/CFG["old_constants"]).read_bytes())


def operators(row):
    nr,na,n,left,right=row
    kin,pot,_=old["electronic_blocks"](nr,na,0)
    p=constants["proton_over_electron_mass"]
    i=np.arange(1,n+1)
    r=left+(right-left)*i/(n+1)
    V=np.linalg.eigvalsh(kin/r[:,None,None]**2+pot/r[:,None,None])[:,0]+1/r
    U=np.sqrt(2/(n+1))*np.sin(np.pi*np.outer(i,i)/(n+1))
    h=(U*((i*np.pi/(right-left))**2/p))@U.T+np.diag(V)
    return h,1/(p*r*r)


def evaluate(row):
    H,B=operators(row)
    conversion=constants["hartree_over_hc_in_inverse_cm"]
    def spectrum(x):
        levels,vec=np.linalg.eigh(H+np.diag(x*B))
        weights=abs(vec[:,1:].T@(B*vec[:,0]))**2
        D=weights/(levels[1:]-levels[0])
        return levels[0],np.dot(B,vec[:,0]**2),D
    e0,b0,d0=spectrum(0)
    outputs=[]
    nodes,weights=np.polynomial.legendre.leggauss(CFG["quadrature_order"])
    obs=CFG["measured_terms_inverse_cm"]
    for n,measured in zip(CFG["rotation"],obs):
        x=n*(n+1)
        actual=(spectrum(x)[0]-e0)*conversion
        nodes_x=x*(nodes+1)/2
        integral=x*sum(w*(x-y)*spectrum(y)[2].sum() for w,y in zip(weights,nodes_x))
        pred=(x*b0-integral)*conversion
        assert abs(pred-actual)<2e-7
        outputs.append({"N":n,"term_from_internal_response":pred,"term_direct":actual,
                        "measured_term":measured,"residual":pred-measured,
                        "rigid_term":b0*x*conversion,"leading_distortion":d0.sum()*x*x*conversion})
    xratios=[20/6,7.]
    combinations=[]
    for ratio,pos in zip(xratios,(1,2)):
        val=ratio*outputs[0]["term_from_internal_response"]-outputs[pos]["term_from_internal_response"]
        measured=ratio*obs[0]-obs[pos]
        combinations.append({"levels":[2,CFG["rotation"][pos]],"predicted_curvature":val,"measured_curvature":measured,
                             "residual":val-measured,"absolute_linear_error_envelope":ratio*CFG["published_widths_inverse_cm"][0]+CFG["published_widths_inverse_cm"][pos]})
    return {"basis":row,"B0_inverse_cm":b0*conversion,"D0_inverse_cm":d0.sum()*conversion,
            "first_vibrational_share_of_D":d0[0]/d0.sum(),"levels":outputs,"rigid_free_combinations":combinations}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=[evaluate(row) for row in CFG["basis_rows"]]
    assert abs(result[0]["rigid_free_combinations"][-1]["predicted_curvature"]-
               result[1]["rigid_free_combinations"][-1]["predicted_curvature"])<.003
    path=ROOT/"independent_results.json"
    if args.check:
        assert close(result,json.loads(path.read_bytes()))
        print("3526 independent no-fit hydrogen ion terms and rigid-free curvature checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
