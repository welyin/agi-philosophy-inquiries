"""Three site arrivals on both active work shells with arbitrary old matter."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])
H=(X+Z)/np.sqrt(2)


def one(gate,wire):
    factors=[gate if i==wire else I for i in range(4)]
    return np.kron(np.kron(factors[0],factors[1]),np.kron(factors[2],factors[3]))


def contact(left,right):
    # Wire order: energy shell, logical material, client A, client B.
    indexes=np.arange(16)
    l=(indexes>>(3-left))&1
    r=(indexes>>(3-right))&1
    return np.diag(1-2*l*r)


def calculate():
    rotation=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2)
    h_m=one(Z,1)@one(rotation,1)
    np.testing.assert_allclose(h_m,one(H,1))
    h_a=one(H,2)
    za=contact(1,2)
    c_am=h_m@za@h_m
    c_ma=h_a@za@h_a
    park=c_am@c_ma@c_am
    b=contact(1,3)
    circuit=park@b@park
    np.testing.assert_allclose(circuit,contact(2,3),atol=1e-13)
    # Let the source be entangled across the two active shells. No window
    # requires reading the source bit or the client's unknown state.
    old_m=np.array([1,0,0,1])/np.sqrt(2)
    plus=np.array([1,1])/np.sqrt(2)
    original=np.kron(old_m,np.kron(plus,plus))
    initial=np.outer(original,original)
    graph=circuit@original
    k_a=one(X,2)@one(Z,3)
    k_b=one(Z,2)@one(X,3)
    rows={}
    for visibility in (0.,.6,1.):
        midway=park@initial@park.T
        phase=one(Z,1)
        midway=(1+visibility)*midway/2+(1-visibility)*phase@midway@phase/2
        output=park@b@midway@b.T@park.T
        np.testing.assert_allclose(output.reshape(4,4,4,4).trace(axis1=1,axis2=3),
                                   np.outer(old_m,old_m),atol=1e-13)
        f=float(graph@output@graph)
        vals=[float(np.trace(output@op)) for op in (k_a,k_b)]
        np.testing.assert_allclose([f,*vals],[(1+visibility)/2,visibility,1],atol=1e-13)
        rows[str(visibility)]={"graph_return":round(f,9),"signed_stabilizers":np.round(vals,9).tolist()}
    return {"number_of_arrivals":3,"controlled_material_contacts":7,
            "one_way_channel_half_diamond_lower_bound":.5,
            "unread_middle_page_visibility":rows}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    opts=cli.parse_args()
    data=calculate()
    if opts.check:
        assert data==json.loads((HERE/"independent_results.json").read_bytes())
        print("2199 verified three-arrival charged-shell transport, parked unknown state, and old joint return")
    else:
        print(json.dumps(data,indent=2))
