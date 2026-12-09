"""Directional tensor exchange, finite-volume window and quadrupole-source recoil."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
old=json.loads((HERE/C["original_material"]).read_text(encoding="utf-8"))
D=np.array(old["gaps"],float)
u=np.array(old["material_weights"],float)
kappa=old["exchange_gradient"]
lam=C["divergence_exchange_lambda"]
b=np.sqrt(2*D)*u
jc=1/(2*np.sum(u**2/D))
inertia=np.sum(u**2/D**3)/(2*np.sum(u**2/D)**2)
sectors=[("TT",0.,2),("one_parallel",.5,2),("uniaxial",2/3,1)]


def tensor_basis():
    basis=[np.diag([1.,-1.,0.])/math.sqrt(2),np.diag([-1.,-1.,2.])/math.sqrt(6)]
    for i,j in ((0,1),(0,2),(1,2)):
        e=np.zeros((3,3))
        e[i,j]=e[j,i]=1/math.sqrt(2)
        basis.append(e)
    return np.array(basis)


def lines(a):
    mat=np.diag(D**2)-(jc-a)*np.outer(b,b)
    val,v=np.linalg.eigh(mat)
    omega=np.sqrt(val)
    z=(b@v)**2
    assert abs(z.sum()-np.dot(b,b))<1e-12
    assert abs(np.sum(z/val)*a-1)<2e-9
    return omega,z


def frame():
    tensor=tensor_basis()
    planes=[]
    for n in np.eye(3):
        div=np.einsum("aij,j->ia",tensor,n)
        ev,vec=np.linalg.eigh(div.T@div)
        planes.append(vec[:,ev<1e-10]@vec[:,ev<1e-10].T)
    total=np.linalg.eigvalsh(sum(planes))
    corner=np.array([0,0,1.,1.,1.])/math.sqrt(3)
    matrix=3*np.outer(corner,corner)
    axis_values=[float(np.linalg.eigvalsh(p@matrix@p)[-1]) for p in planes]
    assert np.allclose(total,[1,1,1,1.5,1.5]) and np.allclose(axis_values,1)
    return dict(sum_of_TT_projectors_eigenvalues=total.tolist(),
                saturating_full_norm=3,axis_plane_maxima=axis_values)


def direction(k):
    d=np.sin(k)
    lap=float(4*np.sum(np.sin(k/2)**2))
    div=np.einsum("aij,j->ia",tensor_basis(),d)
    assert np.allclose(np.linalg.eigvalsh(div.T@div),
                       np.array([0,0,.5,.5,2/3])*np.dot(d,d))
    data={}
    for label,w,count in sectors:
        a=kappa*lap+lam*w*np.dot(d,d)
        freq,z=lines(a)
        data[label]=dict(omega_low=float(freq[0]),omega_high=float(freq[1]),
                         low_residue=float(z[0]),high_residue=float(z[1]),
                         static_Q=float(1/a))
    return data


def calculate():
    lo=C["frequency_cutoff"]
    bubble=np.sum(2*D*u**2/(D**2-lo**2))
    threshold=jc-1/bubble
    box_thresholds={}
    for length in C["boxes"]:
        k=2*np.pi/length
        required=max(0.,(threshold-4*kappa*np.sin(k/2)**2)/(.5*np.sin(k)**2))
        j=np.arange(1+length//2)*k
        a=4*kappa*np.sin(j/2)**2
        d=.5*np.sin(j)**2
        grid=a[:,None,None]+a[None,:,None]+a[None,None,:]
        div=d[:,None,None]+d[None,:,None]+d[None,None,:]
        valid=(grid>0)&(grid<threshold)
        actual=float(np.max((threshold-grid[valid])/div[valid],initial=0.))
        assert abs(actual-required)<1e-10
        box_thresholds[str(length)]=required
    L=C["spectroscopy_box"]
    q=2*np.pi*C["source_z_momentum_transfer_index"]/L
    p=2*np.pi*C["source_initial_z_momentum_index"]/L
    axis=direction(np.array([0.,0.,q]))
    energy=axis["uniaxial"]["omega_low"]
    hopping=energy/(2*(np.cos(p-q)-np.cos(p)))
    gamma=C["interaction"]
    time=C["interaction_window"]
    rates={}
    for orientation,weights in (("spin_z",(0,0,1)),("spin_x",(.75,0,.25))):
        low=high=0.
        for (label,w,count),weight in zip(sectors,weights):
            for band in ("low","high"):
                omega=axis[label]["omega_"+band]
                residue=axis[label][band+"_residue"]
                line=(weight*residue/(2*omega)
                      *np.sinc((energy-omega)*time/(2*np.pi))**2)
                if band=="low":
                    low+=line
                else:
                    high+=line
        rates[orientation]=dict(probability_leading_order=float(gamma**2*time**2/L**3*(low+high)),
                                low_line_scaled=float(low),high_line_scaled=float(high))
    speeds={label:math.sqrt((kappa+lam*w)/inertia) for label,w,count in sectors}
    Cv_ratio=sum(count/speeds[label]**3 for label,w,count in sectors)/(2/speeds["TT"]**3)
    physical_pair={label:4*np.sin(q/2)**2*axis[label]["low_residue"]/(2*axis[label]["omega_low"])
                   for label,w,count in sectors}
    proj_dark=np.eye(2)-np.outer(b,b)/np.dot(b,b)
    pols={str(idx):direction(np.array(idx)*2*np.pi/L) for idx in C["direction_checks"]}
    return dict(susceptibility_inertia=inertia,velocities=speeds,finite_q_axis=axis,
                three_axis_proof=frame(),minimum_lambda_for_no_nonTT_below_cutoff=box_thresholds,
                tuned_test_hopping=hopping,real_source_kinetic_loss=energy,emission=rates,
                two_low_quanta_matrix_per_unit_axial_gradient_change=physical_pair,
                low_temperature_heat_capacity_over_TT_only=Cv_ratio,
                hard_nonTT_remaining_gap=math.sqrt(np.trace(proj_dark@np.diag(D**2))),
                hard_nonTT_remaining_species1_residue=2*D[0]*proj_dark[0,0],
                equal_magnitude_direction_checks=pols)


def normalized(x):
    if isinstance(x,dict):
        return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,list):
        return [normalized(v) for v in x]
    return float(f"{x:.11g}") if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    result=normalized(calculate())
    path=HERE/"results.json"
    if "--check" in sys.argv:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3653 results mismatch")
        print("3653 verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
