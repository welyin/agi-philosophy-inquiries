"""Find every site- or nearest-bond-supported conserved charge, including nonuniform ones."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def site(n, *assignments):
    s = [0]*n
    for i,j in assignments:
        s[i % n] = j
    return tuple(s)


def bracket(a,b):
    """[Pauli(a),Pauli(b)]/(2i), in X=1,Y=2,Z=3 encoding."""
    factor=1
    for u,v in zip(a,b):
        if u and v and u!=v:
            factor *= 1j if (u,v) in ((1,2),(2,3),(3,1)) else -1j
    if not factor.imag:
        return None,0
    return tuple(u^v for u,v in zip(a,b)),int(factor.imag)


def material(cfg,n,zero_longitudinal=False):
    h={}
    basis=[]
    packets=[]
    for i in range(n):
        p=i%2
        x=site(n,(i,1))
        z=site(n,(i,3))
        bond=site(n,(i,3),(i+1,3))
        back=site(n,(i-1,3),(i,3))
        f=cfg["x_fields"][p]
        longitudinal=0 if zero_longitudinal else cfg["z_fields"][p]
        coupled=cfg["zz_bonds"][p]
        h.update({x:f,z:longitudinal,bond:coupled})
        packets.append({x:f,z:longitudinal,bond:coupled/2,back:cfg["zz_bonds"][1-p]/2})
        basis.extend(site(n,(i,u)) for u in (1,2,3))
        basis.extend(site(n,(i,u),(i+1,v)) for u in (1,2,3) for v in (1,2,3))
    outputs={}
    for j,b in enumerate(basis):
        for a,coeff in h.items():
            c,sign=bracket(a,b)
            if sign and coeff:
                if c not in outputs:
                    outputs[c]=np.zeros(len(basis))
                outputs[c][j] += 2*coeff*sign
    mat=np.stack(list(outputs.values()))  # coefficients of [H,Q]/i
    energy=np.array([h.get(b,0.) for b in basis])
    assert np.linalg.norm(mat@energy)<1e-12
    return mat, energy, basis, packets, list(outputs)


def branching_witness(n, edges, cfg):
    basis=[site(n,(i,u)) for i in range(n) for u in (1,2,3)]
    h={site(n,(i,1)):cfg["x_fields"][i%2] for i in range(n)}
    for index,(i,j) in enumerate(edges):
        basis.extend(site(n,(i,u),(j,v)) for u in (1,2,3) for v in (1,2,3))
        h[site(n,(i,3),(j,3))]=cfg["zz_bonds"][index%2]
    rows={}
    for j,q in enumerate(basis):
        for op,coef in h.items():
            support,sign=bracket(op,q)
            if sign:
                if support not in rows:
                    rows[support]=np.zeros(len(basis))
                rows[support][j]+=2*sign*coef
    mat=np.stack(list(rows.values()))
    sv=np.linalg.svd(mat,compute_uv=False)
    assert max(abs(mat@np.array([h.get(b,0.) for b in basis])))<1e-12
    assert sum(sv>1e-10)==len(basis)-1
    return {"dimension":len(basis),"singular_gap":sv[-2]}


def compute(cfg):
    reports={}
    for n in cfg["sizes"]:
        mat,energy,basis,packets,out=material(cfg,n)
        sv=np.sqrt(np.maximum(0,np.linalg.eigvalsh(mat.T@mat)))
        # The known H zero may acquire O(sqrt(machine epsilon)) in a Gram solve.
        assert sv[0]<1e-6 and sv[1]>1e-4
        q=np.array([sum(math.cos(2*math.pi*i/n)*p.get(b,0) for i,p in enumerate(packets))
                    for b in basis])
        q-=energy*(q@energy)/(energy@energy)
        defect=np.linalg.norm(mat@q)/np.linalg.norm(q)
        reports[str(n)]={"local_traceless_dimension":len(basis),
                         "singular_gap":sv[1],"slow_energy_profile_defect":defect}
    n=6
    mat,energy,basis,packets,out=material(cfg,n)
    # An uncalibrated gain on B's on-site energy, with all bonds unchanged.
    q=energy.copy()
    for k,b in enumerate(basis):
        support=[j for j,tag in enumerate(b) if tag]
        if len(support)==1:
            q[k]*=cfg["field_gain_test"][support[0]%2]
    drift=-(mat@q)
    y1,z2=site(n,(1,2)),site(n,(2,3))
    yz=site(n,(1,2),(2,3))
    val=sum(drift[j] for j,b in enumerate(out) if b in (y1,z2,yz))
    assert abs(val + 2*cfg["zz_bonds"][1]*cfg["x_fields"][1]*(cfg["field_gain_test"][1]-1))<1e-13
    free,_,basis,_,_=material(cfg,n,True)
    singular=np.linalg.svd(free,compute_uv=False)
    expected_current=np.zeros(len(basis))
    for i in range(n):
        j=cfg["zz_bonds"][i%2]
        expected_current[basis.index(site(n,(i,2),(i+1,3)))]+=j*cfg["x_fields"][i%2]
        expected_current[basis.index(site(n,(i,3),(i+1,2)))]-=j*cfg["x_fields"][(i+1)%2]
    # Alternating parameters can break this current through on-site terms even at zero longitudinal field.
    uniform=dict(cfg,x_fields=[1,1],zz_bonds=[1,1])
    ref,_,rb,_,_=material(uniform,n,True)
    current=np.zeros(len(rb))
    for i in range(n):
        current[rb.index(site(n,(i,2),(i+1,3)))]+=1
        current[rb.index(site(n,(i,3),(i+1,2)))]-=1
    assert np.max(abs(ref@current))==0
    star=branching_witness(5,[(0,1),(0,2),(0,3),(3,4)],cfg)
    cube=branching_witness(8,[(i,i^bit) for i in range(8) for bit in (1,2,4) if i<(i^bit)],cfg)
    return {"size_tests":reports,"zero_z_branched_tree":star,"zero_z_cube":cube,
            "B_gain_reference_state_drift":val,
            "zero_z_alternating_nullity":int(sum(singular<1e-10)),
            "zero_z_alternating_candidate_current_defect":np.linalg.norm(free@expected_current),
            "zero_z_uniform_nullity":int(sum(np.linalg.svd(ref,compute_uv=False)<1e-10))}


def tidy(x):
    if isinstance(x,dict):return {k:tidy(v) for k,v in x.items()}
    return float(format(x,".8g")) if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    ans=tidy(compute(cfg))
    if parser.parse_args().check:
        assert ans==json.loads((HERE/"results.json").read_text(encoding="utf8"))
        print("3140 main OK")
    else:print(json.dumps(ans,indent=2))
