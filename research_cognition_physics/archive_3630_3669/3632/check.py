import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def assemble(cfg,lam):
    nx,ny=cfg["cells"]
    vertices=np.array([(i,j) for j in range(ny+1) for i in range(nx+1)],float)
    total=len(vertices)
    size=2*total
    k=np.zeros((size,size))
    mass=np.zeros(size)
    tensor=np.diag(cfg["axis_stiffness"]*2)
    # Gradient order dx u, dy u, dx v, dy v.
    tensor[0,3]=tensor[3,0]=lam
    tensor[1,2]=tensor[2,1]=-lam
    for j in range(ny):
        for i in range(nx):
            a=j*(nx+1)+i
            b,c,d=a+1,a+nx+1,a+nx+2
            for tri in ((a,b,d),(a,d,c)) if (i+j)%2==0 else ((a,b,c),(b,d,c)):
                ids=np.array(tri)
                design=np.column_stack([np.ones(3),vertices[ids]])
                grad=np.linalg.inv(design)[1:]
                area=abs(np.linalg.det(design))/2
                g=np.zeros((4,size))
                g[:2,ids]=grad
                g[2:,ids+total]=grad
                k+=area*g.T@tensor@g
                mass[np.r_[ids,ids+total]]+=area*cfg["density"]/3
    inner=np.flatnonzero((vertices[:,0]>0)&(vertices[:,0]<nx)&(vertices[:,1]>0)&(vertices[:,1]<ny))
    boundary=np.setdiff1d(np.arange(total),inner)
    coords=np.r_[inner,inner+total]
    lift=np.zeros((size,2+len(coords)))
    lift[boundary,0]=vertices[boundary,1]-ny/2
    lift[boundary+total,1]=vertices[boundary,0]-nx/2
    lift[coords,np.arange(len(coords))+2]=1
    out_k=lift.T@k@lift
    out_m=lift.T@(mass[:,None]*lift)
    out_k[:2,:2]+=np.diag(cfg["rail_springs"])
    out_m[:2,:2]+=np.diag(cfg["rail_masses"])
    return k,out_k,out_m,vertices,inner

def terminal(k,m,w):
    z=k-w**2*m
    return z[:2,:2]-z[:2,2:]@np.linalg.solve(z[2:,2:],z[2:,:2])

def compute(cfg):
    nx,ny=cfg["cells"]
    area=nx*ny
    raw0,k0,m0,coords,inside=assemble(cfg,0.)
    rows=[]
    for lam in cfg["area_coefficients"]:
        assert abs(lam)<np.sqrt(np.prod(cfg["axis_stiffness"]))
        raw,k,m,_,_=assemble(cfg,lam)
        jumps=k-k0
        expected=np.zeros_like(jumps)
        expected[0,1]=expected[1,0]=-lam*area
        ids=np.r_[inside, inside+len(coords)]
        np.testing.assert_allclose((raw-raw0)[ids,:],0,atol=1e-12)
        np.testing.assert_allclose(jumps,expected,atol=1e-12)
        np.testing.assert_allclose(m,m0)
        # Infer the single coefficient from one static cross-force, hold out all frequencies.
        calibrated=-terminal(k,m,0.)[1,0]/area
        probes=[]
        for w in cfg["test_frequencies"]:
            baseline=terminal(k0,m,w)
            actual=terminal(k,m,w)
            ratio=calibrated*area/baseline[1,1]
            np.testing.assert_allclose([actual[1,0],-actual[1,0]/actual[1,1]],
                                       [-area*calibrated,ratio],atol=1e-12)
            probes.append(dict(omega=w,clamped_cross_force=-actual[1,0],free_rail_ratio=ratio))
        # All boundary masses and interior displacements evolve freely after release.
        root=np.sqrt(np.diag(m))
        val,mode=np.linalg.eigh(k/root[:,None]/root[None,:])
        assert val.min()>0
        initial=np.zeros(len(k));initial[0]=cfg["initial_shear"]
        initial[2:]=-np.linalg.solve(k[2:,2:],k[2:,:2]@initial[:2])
        coeff=mode.T@(root*initial)
        omega=np.sqrt(val)
        t=cfg["readout_time"]
        q=(mode@(coeff*np.cos(omega*t)))/root
        v=(mode@(-coeff*omega*np.sin(omega*t)))/root
        eng0=initial@k@initial/2
        kinetic=v@m@v/2
        elastic=q@k@q/2
        np.testing.assert_allclose(eng0,kinetic+elastic,atol=1e-12)
        rows.append(dict(calibrated=calibrated,probes=probes,released_B_position=q[1],
                         released_B_momentum=(m@v)[1],initial_energy=eng0,kinetic=kinetic,elastic=elastic))
    return dict(samples=rows)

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
