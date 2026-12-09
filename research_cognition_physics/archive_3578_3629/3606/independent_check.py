"""Two oppositely charged rotors and a quantized common axial flux."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
HOOP=3.2
CAP=1.4
STIFFNESS=2.5
R=0
IMPULSE=.55


def apparatus(cfg,sector,bias,amax,nmax,full=False):
    I,J=cfg["charge_inertia"],cfg["frame_inertia"]
    n=nmax+1
    az=np.arange(-amax,amax+1)
    mid=np.eye(n)
    # Basis centre is the actual spring setpoint. The two diagonalisations
    # therefore do not share a trivially translated truncated basis.
    omega=np.sqrt((STIFFNESS+1/I+1/HOOP)/CAP)
    lower=np.diag(np.sqrt(np.arange(1,n)),1)
    x=(lower+lower.T)/np.sqrt(2*CAP*omega)
    # P_N X² P_N and P_N p² P_N include the edge matrix element via |nmax+1>.
    x2=x@x
    x2[-1,-1]+=n/(2*CAP*omega)
    p2=2*CAP*omega*np.diag(np.arange(n)+.5)-(CAP*omega)**2*x2
    flux=bias*mid+x
    flux2=bias**2*mid+2*bias*x+x2
    off=np.zeros((len(az),len(az)))
    for order,strength in zip(cfg["orders"],cfg["well_depths"]):
        row=np.arange(len(az)-order)
        off[row+order,row]=off[row,row+order]=-strength/2
    source=p2/(2*CAP)+STIFFNESS*x2/2
    hoop=(R**2*mid+2*R*flux+flux2)/(2*HOOP)
    h=np.kron(off,mid)
    for j,l in enumerate(az):
        sl=slice(j*n,(j+1)*n)
        h[sl,sl]+=(l*l*mid-2*l*flux+flux2)/(2*I)+(sector-l)**2*mid/(2*J)+hoop+source
    if not full:
        return np.linalg.eigvalsh(h)[:4]
    e,v=np.linalg.eigh(h)
    xval,xvec=np.linalg.eigh(x)
    kick=(xvec*np.exp(1j*IMPULSE*xval))@xvec.T
    g=v[:,0].reshape(len(az),n)
    psi0=(g@kick.T).ravel()
    amplitudes=v.T@psi0
    assert abs((abs(amplitudes)**2)@e-e[0]-IMPULSE**2/(2*CAP))<2e-9
    def read(psi):
        a=psi.reshape(len(az),n)
        pop=np.sum(abs(a)**2,axis=1)
        def obs(mat):
            return np.vdot(a,a@mat.T).real
        f=obs(flux)
        l=pop@az
        lf=np.vdot(a,az[:,None]*(a@flux.T)).real
        f2=obs(flux2)
        en=np.array([(pop@(az**2)-2*lf+f2)/(2*I),pop@((sector-az)**2)/(2*J),
                     obs(hoop),obs(p2)/(2*CAP),STIFFNESS*obs(x2)/2,np.vdot(a,off@a).real])
        angular=np.array([l-f,sector-l,R+f])
        assert abs(sum(angular)-(sector+R))<3e-12
        return f,angular,en
    init=read(psi0)
    rec=[]
    for t in cfg["times"]:
        state=v@(np.exp(-1j*t*e)*amplitudes)
        f,ang,en=read(state)
        system_energy=sum(en)
        assert abs(system_energy-e[0]-IMPULSE**2/(2*CAP))<2e-9
        rec.append({"time":t,"mean_flux":f,"angular_changes_ring_frame_hoop":ang-init[1],
                    "energy_changes_ring_frame_hoop_flux_kinetic_spring_pin":en-init[2]})
    f,angular,en=read(g.ravel())
    bias_drive=(-STIFFNESS*g@flux.T).ravel()
    return {"lowest":e[:4],"ground_flux":f,"ground_angular_ring_frame_hoop":angular,
            "three_flux_electrode_line_weights":abs(v[:,1:4].T@bias_drive)**2,
            "delivered_energy":sum(init[2])-e[0],"after_coil_impulse":rec}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),10)+0.
    return x


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    I,J,M,b=cfg["charge_inertia"],cfg["frame_inertia"],cfg["total_sector"],cfg["flux"]
    t=M/J
    d=I*t
    extra=t+d/HOOP
    mapped=b+d+extra/STIFFNESS
    offset=M*M/(2*J)-I*t*t/2-d*R/HOOP-d*d/(2*HOOP)-extra*b-extra**2/(2*STIFFNESS)
    lo=apparatus(cfg,M,b,13,19,True)
    hi=apparatus(cfg,M,b,16,23,True)
    reference=apparatus(cfg,0,mapped,16,23)
    rigid=apparatus(cfg,0,b+d,16,23)
    np.testing.assert_allclose(hi["lowest"],reference+offset,atol=1e-10,rtol=0)
    # Check every dynamical observable at two independently truncated cutoffs.
    differences=[]
    def walk(a,b):
        if isinstance(a,dict):
            for k in a:
                walk(a[k],b[k])
        elif isinstance(a,list):
            for x,y in zip(a,b):
                walk(x,y)
        else:
            differences.append(np.max(abs(np.asarray(a)-np.asarray(b))))
    walk(lo,hi)
    max_difference=max(differences)
    assert max_difference<2e-7
    return {"hoop_inertia":HOOP,"hoop_sector":R,"source_capacitance":CAP,"source_stiffness":STIFFNESS,
            "coil_impulse":IMPULSE,"mapped_spring_center":mapped,"energy_offset":offset,
            "ring_frame_sector_zero_gaps_correct":np.diff(reference),
            "ring_frame_sector_zero_gaps_rigid_shift":np.diff(rigid),
            "largest_cutoff_change":max_difference,"free_apparatus":hi}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return abs(a-b)<3e-9


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=clean(run())
    path=HERE/"independent_results.json"
    if args.check:
        assert equal(data,json.loads(path.read_text(encoding="utf8")))
        print("3606 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
