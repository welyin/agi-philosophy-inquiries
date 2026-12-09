"""Single attached Wilson quartet: gauge-covariant reflections, counted magnetic lines and ports."""
import argparse
import json
import math
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])
BETA=np.kron(Z,I)
ALPHA=[np.kron(X,op) for op in (X,Y,Z)]


def reflection():
    n=7
    row=np.arange(n)
    phases=np.sin(.83*row)
    t=np.zeros((n,n),complex)
    t[row,(row+1)%n]=np.exp(1j*phases)
    beta=np.kron(np.eye(n),BETA)
    residual=0.
    for a in ALPHA:
        q=1j*BETA@a
        p=(np.eye(4)+q)/2
        shift=np.kron(t,p)+np.kron(t.conj().T,np.eye(4)-p)
        act=beta@shift
        residual=max(residual,np.linalg.norm(act-act.conj().T),np.linalg.norm(act@act-np.eye(4*n)))
        assert residual<1e-12
    return residual


def inertia(diag,links,J,e):
    # LDL elimination on a scalar periodic tridiagonal matrix, carrying its last-site border.
    vals=(diag-e).tolist()
    near=links.tolist()
    p=vals[0]
    border=-J
    last=vals[-1]
    neg=0
    for k in range(len(vals)-2):
        if abs(p)<1e-15:
            raise ArithmeticError("near-zero pivot at chosen counting energy")
        neg+=int(p<0)
        last-=border*border/p
        border=-near[k]*border/p
        if k==len(vals)-3:
            border+=near[-1]
        p=vals[k+1]-near[k]*near[k]/p
    neg+=int(p<0)+int(last-border*border/p<0)
    return neg


def cyclic(m,J,flux,x,sector):
    # Basis ordering d_x,u_x,d_(x+1),u_(x+1); sine sign follows pi_y=k_y-Bx.
    angle=flux*x
    b=-sector*J*np.sin(angle)
    a=m+2*J-J*np.cos(angle)
    diag=np.column_stack([-b,b]).ravel()
    links=np.column_stack([a,-J*np.ones_like(a)]).ravel()[:-1]
    return diag,links


def apply_h(v,d,b):
    result=d[:,None]*v
    result[1:]+=b[:,None]*v[:-1]
    result[:-1]+=b[:,None]*v[1:]
    return result


def magnetic(m,J,Q,nosc,full_test=False):
    B=2*math.pi/Q
    # The trial vectors are sampled on the real magnetic cell. The Hamiltonian
    # acts before projection, including both norm residuals on the adjacent sites.
    edge=min(Q//2-2,math.ceil(13/math.sqrt(B)))
    x=np.arange(-edge,edge+1)
    y=x*math.sqrt(B)
    cols=[np.exp(-y*y/2)]
    cols.append(math.sqrt(2)*y*cols[0])
    for n in range(1,nosc-1):
        cols.append(math.sqrt(2/(n+1))*y*cols[-1]-math.sqrt(n/(n+1))*cols[-2])
    basis=np.kron(np.linalg.qr(np.column_stack(cols))[0],I)
    full_x=np.arange(Q)-Q//2
    states={}
    roots={}
    meta=[]
    sea_sum=0.
    for sector,levels in [(1,2),(-1,1)]:
        d,b=cyclic(m,J,B,x,sector)
        hbase=apply_h(basis,d,b)
        eig,vec=np.linalg.eigh(basis.T@hbase)
        df,bf=cyclic(m,J,B,full_x,sector)
        if full_test:
            h=np.diag(df)+np.diag(bf,1)+np.diag(bf,-1)
            h[0,-1]=h[-1,0]=-J
            exact=np.linalg.eigvalsh(h)
            assert np.count_nonzero(exact<0)==Q
            sea_sum+=exact[:Q].sum()
            dr,br=cyclic(m,J,-B,full_x,-sector)
            assert np.allclose(df,dr) and np.allclose(bf,br)
        for level in range(levels):
            pos=np.flatnonzero(eig>0)[level]
            e=eig[pos]
            v=basis@vec[:,pos]
            resid=np.linalg.norm(hbase@vec[:,pos]-e*v)
            resid=math.sqrt(resid**2+J**2*(v[0]**2+v[-1]**2))
            assert resid<1e-5
            margin=max(2e-10,4*resid)
            counts=[inertia(df,bf,J,e+sgn*margin) for sgn in (-1,1)]
            assert counts==[Q+level,Q+level+1]
            if full_test:
                assert abs(e-exact[Q+level])<=resid+2e-12
            a=v.reshape(-1,2)
            states[sector,level]=a
            roots[sector,level]=e
            # In this fixed sector the actual sigma_z equals sector times the rotated beta=X.
            meta.append(dict(sector=sector,n=level,energy=e,whole_cell_residual=resid,
                             spin_z=2*sector*np.sum(a[:,0]*a[:,1])))
    ground=states[1,0]
    spin_brightness=np.vdot(states[-1,0],ground)**2
    # Physical x-link phase modulation, opposite signs in the two hop directions.
    current=np.zeros_like(ground,dtype=complex)
    current[:-1,1]=-1j*J*ground[1:,0]
    current[1:,0]=1j*J*ground[:-1,1]
    orbital_brightness=abs(np.vdot(states[1,1],current))**2
    zline=roots[-1,0]-roots[1,0]
    cline=roots[1,1]-roots[1,0]
    result=dict(Q=Q,B=B,states=meta,spin_gap=zline,cyclotron_gap=cline,ratio=zline/cline,
                relative_to_weak_limit=zline/cline*(J+m)/J-1,
                spin_probe_matrix_square=spin_brightness,hop_current_matrix_square=orbital_brightness)
    if full_test:
        k=2*math.pi*np.arange(Q)/Q
        wx=1-np.cos(k[:,None])
        wy=1-np.cos(k[None,:])
        sea_zero=-2*np.mean(np.sqrt(m*m+2*J*(m+J)*(wx+wy)+2*J**2*wx*wy))
        result["sea_kz0_finite_torus"]=dict(occupied=2*Q**2,zero_per_site=sea_zero,
            field_per_site=sea_sum/Q,total_energy_difference=(sea_sum/Q-sea_zero)*Q**2)
    return result


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    J=cfg["J"]
    ratios=[]
    for m in cfg["rest_masses"]:
        dk=cfg["momentum_increment"]
        e=math.hypot(m+J*(1-math.cos(dk)),J*math.sin(dk))
        curvature=2*(e-m)/dk**2
        assert abs(curvature-(J+J*J/m))<5e-6
        values=[magnetic(m,J,Q,cfg["oscillator_basis_size"]) for Q in cfg["flux_denominators"]]
        ratios.append(dict(m=m,low_valleys=1,corner_rest_energies=[m+2*J*n for n in range(4)],
                           corner_multiplicities=[1,3,3,1],inverse_inertial_mass=J+J*J/m,
                           measured_dispersion_curvature=curvature,weak_spin_over_B=J*J/m,
                           weak_tree_g_over_2=J/(J+m),finite_flux=values))
    return dict(nonuniform_link_involution_residual=reflection(),materials=ratios,
                dense_crosscheck=magnetic(.25,J,cfg["full_matrix_test_denominator"],
                                          cfg["oscillator_basis_size"],full_test=True),
                smallest_corner_to_electron_for_tree_tolerance=[
                    dict(tolerance=t,ratio_must_exceed=2/t-1) for t in cfg["hypothetical_tree_error_targets"]])


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5e-8,abs_tol=2e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=run()
    path=HERE/"results.json"
    if args.check:
        if not close(data,json.loads(path.read_bytes())):
            raise SystemExit("3493 results mismatch")
        print("3493 check passed")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
