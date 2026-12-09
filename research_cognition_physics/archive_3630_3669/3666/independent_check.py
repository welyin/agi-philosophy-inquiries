"""Closed impedance cycle of two already-joined two-site LC blocks."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
S=math.sqrt(3/7)
KAPPA=1.5


def sample(t,s,lam):
    # Coordinates ordered [common displacement, dark displacement, their momenta].
    # Complete the kinetic square before propagating the two normal oscillators.
    trans=np.eye(4)
    trans[0,1]=s
    trans[3,2]=-s
    masses=np.array([1.,1-s*s])
    freq=np.sqrt([lam,lam+2*KAPPA/(1-s*s)])
    angle=freq*t
    diag=np.diag(np.cos(angle))
    rot=np.block([[diag,np.diag(np.sin(angle)/(masses*freq))],
                  [-np.diag(np.sin(angle)*masses*freq),diag]])
    return np.linalg.solve(trans,rot@trans)


def full(s,lam,ramp,steps):
    out=np.eye(4)
    if ramp:
        for j in range(steps):
            gain=s*(1-np.cos(np.pi*(j+.5)/steps))/2
            out=sample(ramp/steps,gain,lam)@out
    out=sample(2*np.pi,s,lam)@out
    if ramp:
        for j in range(steps):
            gain=s*(1+np.cos(np.pi*(j+.5)/steps))/2
            out=sample(ramp/steps,gain,lam)@out
    return out


def read(s,ramp,steps):
    work=[0.,0.]
    low_rows=[]
    signed=0.
    for lam in (1,3):
        m=full(s,lam,ramp,steps)
        sym=np.block([[np.zeros((2,2)),np.eye(2)],[-np.eye(2),np.zeros((2,2))]])
        assert np.max(abs(m@sym@m.T-sym))<3e-12
        freq=np.sqrt([lam,lam+2*KAPPA])
        for pol in (0,1):
            tagged=(lam==1 and pol==0)
            for n in (0,1):
                occ=np.array([0.,float(n if tagged else 0)])
                before=np.diag(np.r_[(occ+.5)/freq,(occ+.5)*freq])
                after=m@before@m.T
                final=(freq*np.diag(after)[:2]+np.diag(after)[2:]/freq)/2-.5
                work[n]=work[n]+float((final-occ)@freq)
                if tagged:
                    low_rows.append(float(final[0]))
                    signed=float(m[0,1]/np.sqrt(2*freq[1]))
    return dict(common_final_number_tag0_tag1=low_rows,
                original_reference_X_times_common_flux=signed,
                total_restored_work_tags=work,total_mean_work=sum(work)/2)


def calc():
    data={}
    for ramp in (0.,.12,.35):
        higher=read(S,ramp,960)
        lower=read(S,ramp,240)
        neg=read(-S,ramp,960)
        assert abs(higher["original_reference_X_times_common_flux"]+
                   neg["original_reference_X_times_common_flux"])<1e-12
        for key in ("common_final_number_tag0_tag1","total_restored_work_tags"):
            assert np.max(abs(np.array(higher[key])-lower[key]))<1e-5
            assert np.max(abs(np.array(higher[key])-neg[key]))<2e-12
        if not ramp:
            assert np.allclose(higher["common_final_number_tag0_tag1"],[3/14,9/14])
            assert abs(higher["original_reference_X_times_common_flux"]-S)<1e-13
        data[str(ramp)]=higher
    return dict(blocks=2,axis_modes=2,polarizations=2,cross_inductor=KAPPA,
                signed_fractional_gain=S,plateau_width=2*np.pi,positive_gain_rows=data)


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(f"{x:.9g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    path=HERE/"independent_results.json"
    data=stable(calc())
    if opts.check:
        if data!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3666 independent mismatch")
        print("3666 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")

