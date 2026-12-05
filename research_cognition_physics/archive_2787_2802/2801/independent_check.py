"""Evaluate intrinsic curvature, extrinsic curvature and covector flux by metric differences."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def run():
    cfg=read(HERE/"inputs.json")
    old=read(HERE.parent/"2797/inputs.json")
    spec=importlib.util.spec_from_file_location("previous_gr",HERE.parent/"2797/check.py")
    earlier=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(earlier)
    incoming=next(t for t in read(HERE/ "../../archive_2777_2786/2786/results.json")["trials"] if t["trial"]==old["input_trial"])
    cell=earlier.Cell(old,incoming,cfg["source_program_y"])
    rho0,_=cell.material(np.zeros(3))
    state=np.r_[np.zeros(3),np.full(3,math.sqrt(cell.k*rho0/3)),np.zeros(3)]
    for _ in range(320):
        state=cell.step(state,cfg["center_u"]/320)
    d=cfg["axis"]
    k=2*math.pi*cfg["waves_per_torus"]/old["torus_side_at_initial_cut"]
    delta=.001
    def metric(s):
        return np.diag(np.r_[-1.,np.exp(2*s[:3])])
    def gamma(grad, inverse):
        size=len(inverse)
        return np.array([[[sum(inverse[i,l]*(grad[j,k0,l]+grad[k0,j,l]-grad[l,j,k0])/2
                               for l in range(size)) for k0 in range(size)] for j in range(size)] for i in range(size)])
    checks=[]
    for slope,bend in cfg["slopes_and_bends"]:
        def offset(x):
            return slope*math.sin(k*x)/k+bend*(1-math.cos(k*x))/k**2
        def embedding(x):
            s=cell.step(state,offset(x))
            tangent=np.vstack([np.eye(3)[d]*(slope*math.cos(k*x)+bend*math.sin(k*x)/k),np.eye(3)])
            return metric(s),tangent,s
        def induced(x):
            g,t,_=embedding(x)
            return t.T@g@t
        def connection(x):
            derivatives=np.zeros((3,3,3))
            derivatives[d]=(induced(x+delta)-induced(x-delta))/(2*delta)
            return gamma(derivatives,np.linalg.inv(induced(x)))
        def shape(x):
            g,t,s=embedding(x)
            spatial=t[0]
            W=1/math.sqrt(1-spatial@np.linalg.inv(g[1:,1:])@spatial)
            normal=np.r_[-1.,spatial]*W
            dg=np.zeros((4,4,4))
            dg[0]=(metric(cell.step(s,delta))-metric(cell.step(s,-delta)))/(2*delta)
            ambient=gamma(dg,np.linalg.inv(g))
            deriv=np.zeros((4,3,3))
            deriv[:,d,:]=(embedding(x+delta)[1]-embedding(x-delta)[1])/(2*delta)
            second=np.einsum("a,aij->ij",normal,deriv + np.einsum("abc,bi,cj->aij",ambient,t,t))
            return np.linalg.solve(t.T@g@t,second)
        conn=connection(0)
        dc=np.zeros((3,3,3,3))
        dc[d]=(connection(delta)-connection(-delta))/(2*delta)
        ricci=np.array([[sum(dc[i,i,j,l]-dc[l,i,j,i] +
                    sum(conn[i,i,z]*conn[z,j,l]-conn[i,l,z]*conn[z,j,i] for z in range(3))
                    for i in range(3)) for l in range(3)] for j in range(3)])
        scalar=np.trace(np.linalg.solve(induced(0),ricci))
        K=shape(0)
        dK=(shape(delta)-shape(-delta))/(2*delta)
        momentum=dK[d,d]-np.trace(dK)+sum(conn[i,i,t]*K[t,d]-conn[t,i,d]*K[i,t]
                                       for i in range(3) for t in range(3))
        a=np.exp(state[:3])
        V=np.prod(a)
        v=slope/a[d]
        W=1/math.sqrt(1-v*v)
        # E(n) and j from four separate streams (+/- for each mass) and rest stores.
        en=(W**2)*old["extra_comoving_rest_energy_density_at_initial_cut"]/V
        jx=-W*slope*old["extra_comoving_rest_energy_density_at_initial_cut"]/V
        for r2 in cell.rest_sq:
            for sign in (-1,1):
                p=sign*cell.q/a[d]
                e=math.sqrt(r2+p*p)
                ep=W*(e-v*p)
                en+=ep**2/(2*e*V)
                jx+=ep*(-slope*e+a[d]*p)/(2*e*V)
        invariant=np.trace(K)**2-np.trace(K@K)
        assert abs(scalar+invariant-2*cell.k*en)<2e-8
        assert abs(momentum-cell.k*jx)<1e-8
        checks.append([float(scalar),float(invariant),float(momentum),float(en)])
    return checks

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    actual=run()
    rows=read(HERE/"results.json")["rows"]
    target=[[r[key] for key in ("intrinsic","extrinsic","momentum_geometry","normal_density")] for r in rows]
    np.testing.assert_allclose(actual,target,atol=2e-8,rtol=1e-8)
    path=HERE/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps({"christoffel_reconstruction":actual},indent=2)+"\n",encoding="utf8")
    else:np.testing.assert_allclose(actual,read(path)["christoffel_reconstruction"],atol=2e-8,rtol=1e-8)
    print("2801: spatial Christoffels, embedded normal and particle-by-particle normal source")
