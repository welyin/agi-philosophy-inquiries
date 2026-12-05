"""Independent filter check at a rotated anchor and its phase-sensitive failure witness."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import numpy as np


def accepted_output(anchor, state, marker):
    # Positive branch of the joint L test followed by the plus readout.
    # The object acts on a full mixed marker density (no signed-vector shortcut).
    dim=len(anchor)
    projector=np.outer(anchor,anchor.conj())
    l=np.zeros((2*dim,2*dim),complex)
    l[:dim,:dim]=projector
    l[dim:,dim:]=np.eye(dim)
    plus=np.concatenate([np.eye(dim),np.eye(dim)],axis=1)/np.sqrt(2)
    operator=plus@l
    return operator@np.kron(marker,np.outer(state,state.conj()))@operator.conj().T


def run():
    rows=[]
    anchor=np.array([3,4,0,0],float)/5
    perpendicular=np.array([4,-3,0,0],float)/5
    for beta in [.12,.31,.56]:
        x=np.cos(beta)
        state=x*anchor+np.sin(beta)*perpendicular
        marker=np.array([1.,x])/np.sqrt(1+x*x)
        ideal=accepted_output(anchor,state,np.outer(marker,marker))
        deph=accepted_output(anchor,state,np.diag(marker**2))
        minus=(anchor-state)/np.linalg.norm(anchor-state)
        balanced=(anchor+state)/np.linalg.norm(anchor+state)
        p=x*x*(1+x)/(1+x*x)
        bad=x*x*(1-x)/(2*(1+x*x))
        assert np.linalg.norm(ideal-p*np.outer(balanced,balanced),2)<1e-14
        assert abs(np.vdot(minus,deph@minus)-bad)<1e-14
        rows.append({"beta":beta,"ideal_success":round(float(p),10),
                     "wrong_subspace_weight_for_dephased_marker":round(float(bad),10)})
    orders=[]
    prev=Fraction(1)
    for j in range(1,17):
        order=prev/2
        assert order*(2**(j-1))==Fraction(1,2)
        orders.append(str(order))
        prev=order
    chain=[]
    for bound in [.15,.4,.8]:
        beta=bound/2**np.arange(24)
        xx=np.cos(beta)
        product=np.prod(xx*xx*(1+xx)/(1+xx*xx))
        floor=np.exp(-2*bound*bound/(np.cos(bound)**2*(1+np.cos(bound))/(1+np.cos(bound)**2)))
        assert product>=floor
        chain.append([bound,round(float(product),10),round(float(floor),10)])
    return {"round":2709,"rotated_anchor_and_mixed_marker":rows,
            "success_products_24_and_uniform_floor":chain,
            "branch_orders_over_base":orders}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("independent_results.json")
    report=run()
    if args.check:
        assert report==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("2709 independent checks passed")
