import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def directions():
    phi=(1+np.sqrt(5))/2
    pts=[]
    for a in (-1,1):
        for b in (-phi,phi):
            pts.extend([(0,a,b),(a,b,0),(b,0,a)])
    return np.array(pts)/np.sqrt(1+phi**2)


def stress(pressure=0.):
    return np.diag([1.,pressure,pressure,0.])


def beam(u):
    return np.outer(np.r_[1.,u],np.r_[1.,u])


def compute(cfg):
    n=directions()
    metric=np.diag([-1.,1.,1.,1.])
    dust=stress()
    ray=beam([1,0,0])
    shear=np.diag([0.,1.,-1.,0.])/np.sqrt(2)
    def gr(a,b):
        return 2*np.trace(metric@a@metric@b)-np.trace(metric@a)*np.trace(metric@b)
    L=cfg["ring_size"]
    eye=np.eye(L)
    lap=2*eye-np.roll(eye,1,axis=0)-np.roll(eye,-1,axis=0)
    inv=np.linalg.pinv(lap,rcond=1e-12)
    results=[]
    for x in cfg["pitch_squared"]:
        omega=cfg["omega"]
        k=omega*np.sqrt(x)
        w=np.column_stack([omega*np.ones(len(n)),k*n])
        r=cfg["radius"]
        clock=np.sqrt(1+len(n)*(r*omega)**2)
        rod=np.sqrt(1-len(n)*(r*k)**2/3)
        gram=np.diag([-clock*clock,rod*rod,rod*rod,rod*rod])+r*r*w.T@w
        np.testing.assert_allclose(gram,metric,atol=1e-14)
        def j(a):
            return r*np.einsum("ia,ab,ib->i",w,a,w)
        denom=j(dust)@j(dust)
        def res(a,b):
            return (j(a)@j(b))/denom
        beams=[]
        for c in cfg["beam_cosines"]:
            other=beam([c,np.sqrt(1-c*c),0.])
            got=res(ray,other)
            law=1+2*x/3+4*x*c/3+x*x*(1+2*c*c)/15
            np.testing.assert_allclose(got,law)
            beams.append(dict(cosine=c,normal=got,einstein=gr(ray,other)))
        walls=[]
        for p in cfg["wall_pressures"]:
            a=stress(p)
            walls.append(dict(p=p,normal=res(a,a),einstein=gr(a,a)))
        grid=[]
        # Solve the actual cyclic elastic equilibrium for every source arm.
        # The probe reads back only the in-phase Fourier force on its own amplitude.
        for h in cfg["harmonics"]:
            q=2*np.pi*h/L
            wave=np.cos(q*np.arange(L))
            loading=wave[:,None]*j(dust)[None,:]
            eta=inv@loading/cfg["stiffness"]
            residual=np.linalg.norm(cfg["stiffness"]*lap@eta-loading)
            signal=(wave@(eta@j(ray)))/(wave@wave)
            spatial=4*np.sin(q/2)**2
            predicted=denom*(1+x/3)/(spatial*cfg["stiffness"])
            np.testing.assert_allclose(signal,predicted,rtol=1e-12)
            grid.append(dict(q=q,response=signal,predicted=predicted,force_residual=residual,
                             free_mode_frequency=np.sqrt(spatial*cfg["stiffness"]/cfg["clock_inertia"])))
        result=dict(pitch_squared=x,background_clock=clock,background_rod=rod,
                    free_embedding_trace=k*k-omega*omega,dust_light=res(dust,ray),
                    shear_self=res(shear,shear),gr_shear=gr(shear,shear),
                    beams=beams,walls=walls,grid=grid)
        results.append(result)
    return dict(samples=results)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
