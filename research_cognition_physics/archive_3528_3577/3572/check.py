"""Actual inter-dimer occupation-transfer channel and exact square-shell localization cost."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def core():
    p=HERE.parent/"3566"/"check.py"
    spec=importlib.util.spec_from_file_location("moving_dimer_3566",p)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg=json.loads((p.parent/"inputs.json").read_bytes())
    row,state=module.solve(cfg,cfg["half_boxes"][-1],[0,0],"full")
    return row,state


def overlap(state,offset,a,cut,half):
    n=state.shape[0]//2
    phi=state[n-half:n+half+1,n-half:n+half+1,:].reshape(-1,3)
    rs=np.arange(-half,half+1)*a
    rr=np.stack(np.meshgrid(rs,rs,indexing="ij"),axis=-1).reshape(-1,2)
    z=a*np.array(offset)
    def v(r):
        r2=(r*r).sum(axis=1)
        return r*(np.exp((1-r2)/2)*(r2<=cut*cut))[:,None]
    a2_b1=v(rr-z)
    a1_b2=v(rr+z)
    phi2=(phi*phi).sum(axis=1)
    # Two electrons in one three-role group. Subtract the Pauli-blocked parallel part.
    total=0.
    for i,u in enumerate(phi):
        forward=np.empty_like(phi)
        forward[:,0]=np.dot(a2_b1[i],u[1:])
        forward[:,1:]=a1_b2*u[0]
        backward=np.empty_like(phi)
        backward[:,0]=np.sum(a1_b2*phi[:,1:],axis=1)
        backward[:,1:]=phi[:,:1]*a2_b1[i]
        t1=(forward**2).sum(axis=1)*phi2-(forward*phi).sum(axis=1)**2
        t2=(backward**2).sum(axis=1)*phi2[i]-(backward@u)**2
        total+=t1.sum()+t2.sum()
    return float(total)


def compute(c):
    row,state=core()
    t=np.exp(15/32)
    sample={str(z):overlap(state,z,.25,c["interaction_cut"],c["cluster_sample_window"])
            for z in c["overlap_centres"]}
    assert min(sample.values())>1.e-3
    inner=c["cutoff_inner_shell"]
    caps={}
    for outer in c["cutoff_outer_shells"]:
        n=np.arange(inner,outer,dtype=float)
        resistance=1/(8*n+4)
        jumps=resistance/resistance.sum()
        cost=np.dot(8*n+4,jumps**2)
        np.testing.assert_allclose(cost,1/resistance.sum())
        caps[str(outer)]={"dirichlet_cost":cost,"two_node_cut_energy_upper":2*t*cost}
    return {"finite_box_single_dimer_energy":row["energy"],"sample_transfer_norm_squared":sample,
            "cutoff_costs":caps}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-7,atol=2e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"results.json"
    if p.parse_args().check:
        verify(data,json.loads(target.read_bytes()))
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
