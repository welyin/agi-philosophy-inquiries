"""Finite transverse magnetic links and a determinant-line pump of the full negative sea."""
import argparse
import json
import os
from math import cos, pi, sin
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

sx=np.array([[0,1],[1,0]],complex)
sy=np.array([[0,-1j],[1j,0]],complex)
sz=np.diag([1.,-1.])
eye=np.eye(2)
ax,ay,az=[np.kron(sx,s) for s in (sx,sy,sz)]
g4=-np.kron(sy,eye)
beta=np.kron(sz,eye)
m=2*sin(pi/16)
reg=.65


def shifts(size,flux):
    dim=size**2
    U=[np.zeros((dim,dim),complex) for _ in range(2)]
    theta=2*pi*flux/dim
    for y in range(size):
        for x in range(size):
            a=y*size+x
            U[0][a,y*size+(x+1)%size]=np.exp(-1j*theta*size*y) if x==size-1 else 1.
            U[1][a,((y+1)%size)*size+x]=np.exp(1j*theta*x)
    loop=U[0]@U[1]@U[0].conj().T@U[1].conj().T
    assert np.allclose(loop,np.exp(1j*theta)*np.eye(dim))
    return U


def finite_box(size,flux,amplitude,mesh,mesh_expected=None):
    dx,dy=shifts(size,flux)
    ns=size*size
    ids=np.eye(ns)
    def sine(u):
        return (u-u.conj().T)/(2j)
    def cosine(u):
        return (u+u.conj().T)/2
    transverse=(np.kron(sine(dx),ax)+np.kron(sine(dy),ay)+
                reg*np.kron(2*ids-cosine(dx)-cosine(dy),beta))
    mz=np.kron(ids,beta)
    kinetic=np.kron(ids,az)
    piston=np.kron(ids,g4)
    vals,vecs=np.linalg.eigh(-1j*az@g4)
    upper=np.kron(ids,vecs[:,vals>0])
    lower=kinetic@upper
    assert np.allclose(lower.conj().T@piston@upper,1j*np.eye(2*ns))
    h0=upper.conj().T@transverse@upper
    bh=upper.conj().T@mz@upper
    def mass(k,phi):
        return m-amplitude+amplitude*cos(phi)+reg*(1-cos(k))
    def h(k,phi):
        return transverse+mass(k,phi)*mz+sin(k)*kinetic+amplitude*sin(phi)*piston
    corners=[]
    index=0
    for k in (0.,pi):
        for phi in (0.,pi):
            mat=h0+mass(k,phi)*bh
            ev,basis=np.linalg.eigh(mat)
            residual=np.linalg.norm(mat-basis@np.diag(ev)@basis.conj().T,ord=np.inf)
            assert residual<1e-11 and np.linalg.norm(basis.conj().T@basis-np.eye(2*ns),ord=np.inf)<1e-11
            gap=float(min(abs(ev)))
            assert gap>1e-7
            signature=int(np.sum(np.sign(ev)))
            corners.append({"k_phi_in_pi":[round(k/pi),round(phi/pi)],"signature":signature,"half_gap":gap})
            index-=round(cos(k)*cos(phi))*signature//2
    corner_min=min(row["half_gap"] for row in corners)-1e-9
    delta=min(pi/2,corner_min/(2*(1+amplitude)))
    result={"corner_index":index,"corners":corners,
            "uniform_half_gap_lower":min(corner_min/2,min(1.,amplitude)*sin(delta))}
    if mesh:
        frames=[]
        for i in range(mesh):
            row=[]
            for j in range(mesh):
                ev,basis=np.linalg.eigh(h(2*pi*i/mesh,2*pi*j/mesh))
                assert sum(ev<0)==2*ns
                row.append(basis[:,:2*ns])
            frames.append(row)
        links=np.empty((mesh,mesh,2),complex)
        for i in range(mesh):
            for j in range(mesh):
                for d,(ip,jp) in enumerate([((i+1)%mesh,j),(i,(j+1)%mesh)]):
                    overlap=frames[i][j].conj().T@frames[ip][jp]
                    phase,log_abs=np.linalg.slogdet(overlap)
                    assert np.isfinite(log_abs)
                    links[i,j,d]=phase
        phases=np.angle(links[:,:,0]*np.roll(links[:,:,1],-1,axis=0)
                        *np.conj(np.roll(links[:,:,0],-1,axis=1))*np.conj(links[:,:,1]))
        numerical=float(np.sum(phases)/(2*pi))
        expected=index if mesh_expected is None else mesh_expected
        assert abs(numerical-expected)<1e-9 and np.max(abs(phases))<pi-.05, (size,flux,mesh,numerical,index,float(np.max(abs(phases))))
        result["full_sea_link_measurement"]={"mesh":mesh,"summed_chern":round(numerical),
                                              "largest_plaquette_phase":float(np.max(abs(phases)))}
    return result


def calculate():
    out={}
    for size,flux in [(2,0),(2,1),(3,-1),(3,0),(3,1),(3,2),(4,-1),(4,0),(4,1),(4,2),(5,1)]:
        out[f"L{size}_flux{flux}"]=finite_box(size,flux,m,12 if size<5 else 0)
    out["L2_flux1_coarse_incorrect"]=finite_box(2,1,m,9,mesh_expected=0)
    # A small mass loop with identical starting spectrum. It is topologically trivial.
    out["L4_flux1_small_loop"]=finite_box(4,1,.1,9)
    return {"orientation":"plaquette product +2pi*flux/L^2; overlap order kz,phi",
            "mass_radius":m,"wilson_r":reg,"samples":out}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(x) for x in value]
    if isinstance(value,(float,np.floating)):
        return 0. if abs(value)<1e-13 else float(f"{value:.11g}")
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=clean(calculate())
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data==json.loads(target.read_text(encoding="utf-8"))
        print("3269 independent check passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")

