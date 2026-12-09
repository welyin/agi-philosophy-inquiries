"""Mechanical and coil work, filled staggered sea in a sinusoidal transverse flux."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE=Path(__file__).resolve().parent
REFERENCE=json.loads((HERE.parent/"../archive_3387_3421/3417"/"results.json").read_bytes())[-1]["root"]
A,B=2*math.cos(REFERENCE["angle"]),-2*math.sin(REFERENCE["angle"])
MASSES=np.array(REFERENCE["masses"])


def hopping(u,gamma):
    return np.array([bare*np.exp(-g*np.expm1(u)) for bare,g in zip((A,B),gamma)])


def dispersion(k,ab):
    return ab[0]*np.sin(k)+ab[1]*np.sin(3*k)


def column_energy(length, index, b, u, gamma):
    """Energy per original site, source A_x(z), real z and all x,y momenta."""
    z=np.arange(length)
    phase=2*np.pi*index*z/length
    az=math.sqrt(2)*b*np.cos(phase)/(2*math.sin(math.pi*index/length))
    k=2*np.pi*z/length
    shift=np.roll(np.eye(length),-1,axis=1)
    dz=(A*(shift-shift.T)+B*(np.linalg.matrix_power(shift,3)-np.linalg.matrix_power(shift.T,3)))/(2j)
    driven=dispersion(k[:,None]+az[None,:],hopping(u,gamma))*(-1.)**z
    matrices=np.broadcast_to(dz,(length,length,length)).copy()
    matrices[:,z,z]+=driven
    roots=np.linalg.eigvalsh(matrices)
    spectator=dispersion(k,hopping(-u,gamma))
    return -sum(np.sqrt(roots[:,:,None]**2+spectator**2+m**2).mean() for m in MASSES)


def direct(length,index,bx,by,u,gamma):
    """All physical links, both coils at once; fill all four signed flavour sectors."""
    nodes=list(itertools.product(range(length),repeat=3))
    phase=np.sqrt(2)*np.cos(2*np.pi*index*np.arange(length)/length)/(2*np.sin(np.pi*index/length))
    h=np.zeros((len(nodes),len(nodes)),complex)
    for idx,site in enumerate(nodes):
        for axis,(strain,b) in enumerate(zip((u,-u,0),(bx,by,0))):
            eta=(-1)**sum(site[:axis])
            for step,amp in zip((1,3),hopping(strain,gamma)):
                target=list(site)
                target[axis]=(target[axis]+step)%length
                j=nodes.index(tuple(target))
                val=eta*amp*np.exp(1j*step*b*phase[site[2]])/(2j)
                h[idx,j]+=val
                h[j,idx]+=val.conjugate()
    parity=np.diag([(-1)**sum(site) for site in nodes])
    energy=0.
    for sign in (-1,1):
        for mass in MASSES:
            levels=np.linalg.eigvalsh(h+sign*mass*parity)
            energy+=levels[levels<0].sum()
    return energy/len(nodes)


def records(gamma):
    b=.04
    rows=[]
    for length,index in [(24,1),(32,1),(32,4),(32,8)]:
        def work(bval,strain):
            return column_energy(length,index,bval,strain,gamma)-column_energy(length,index,0,strain,gamma)
        w=work(b,0)
        def observables(d):
            f_const_flux=-(work(b,d)-work(b,-d))/(2*d)
            coil_derivative=(work(b+d,0)-work(b-d,0))/(2*d)
            f_const_lab=-(work(b*math.exp(d),d)-work(b*math.exp(-d),-d))/(2*d)
            return np.array([f_const_flux,coil_derivative,f_const_lab])
        mid=observables(.0002)
        fine=observables(.0001)
        force_flux,coil,force_lab=(4*fine-mid)/3
        err=abs(force_flux-b*coil-force_lab)
        assert err<4e-10
        rows.append(dict(size=length, index=index, q=2*np.pi*index/length, rms_flux=b, source_work=w,
                         coefficient=2*w/b**2, material_force_fixed_flux=force_flux,
                         coil_load=-coil, force_fixed_lab_field=force_lab, source_transfer=b*coil,
                         two_steps_difference=np.max(abs(mid-fine)), chain_residual=err,
                         work_at_fixed_flux_plus_minus_001=[work(b,.01),work(b,-.01)]))
    u=.013
    def small(bx,by,stretch):
        return direct(4,1,bx,by,stretch,gamma)
    tiny=1e-4
    tests={}
    for name,bx,by in [("zx",.08,0),("zy",0,.08),("bisector",.08/math.sqrt(2),.08/math.sqrt(2))]:
        base=small(bx,by,0)
        fp=-(small(bx,by,tiny)-small(bx,by,-tiny))/(2*tiny)
        tests[name]=dict(full_sea=base, work=base-small(0,0,0), material_force=fp)
    assert abs(tests["zx"]["material_force"]+tests["zy"]["material_force"])<8e-11
    assert abs(tests["bisector"]["material_force"])<8e-11
    direct_residual=abs(small(b,0,u)-column_energy(4,1,b,u,gamma))
    assert direct_residual<2e-13
    return dict(gamma=list(gamma),columns=rows,small_real_graph=tests,direct_residual=direct_residual)


def solve():
    gamma1=(A+3*B)/(A+9*B)
    second=np.linalg.solve([[A,3*B],[A,27*B]],[A+3*B,3*(A+27*B)])
    third=(1+3*B/A*(1-.25),.25)
    third_record=records(third)["columns"][1]
    assert third_record["material_force_fixed_flux"]>0>third_record["force_fixed_lab_field"]
    return dict(two_positive_masses=MASSES.tolist(),
                schemes=[records((gamma1,3*gamma1)),records(second)],
                other_soft_matched_monotone=dict(gamma=list(third), readout=third_record))


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-7,abs_tol=5e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=solve()
    path=HERE/"independent_results.json"
    if args.check:
        assert close(data,json.loads(path.read_bytes()))
        print("3488 independent OK: fixed flux, fixed lab field and loaded springs in two coil orientations")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
