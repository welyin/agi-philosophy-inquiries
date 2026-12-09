"""Number-conserving finite Peierls pulse and all four finite-duration rail swaps."""
import os
for flag in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[flag]="1"
import json
import math
from pathlib import Path
import sys
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=json.loads((BASE.parent/"../archive_3387_3421/3417"/"results.json").read_text(encoding="utf8"))[-1]["root"]


def operators(shape,amplitude,q):
    xyz=np.indices(shape).reshape(3,-1).T
    size=len(xyz)
    h=np.zeros((size,size),complex)
    jc,js=np.zeros_like(h),np.zeros_like(h)
    par=(-1.)**xyz.sum(axis=1)
    c,s=np.cos(q*xyz[:,0]),np.sin(q*xyz[:,0])
    for axis in range(3):
        eta=(-1.)**xyz[:,:axis].sum(axis=1)
        for step,amp in ((1,np.cos(ROOT["angle"])),(3,-np.sin(ROOT["angle"]))):
            dst=xyz.copy()
            dst[:,axis]=(dst[:,axis]+step)%shape[axis]
            ids=np.ravel_multi_index(dst.T,shape)
            phase=np.exp(1j*step*amplitude*c) if axis==1 else 1.
            v=-1j*amp*eta*phase
            h[np.arange(size),ids]+=v
            if axis==1:
                jc[np.arange(size),ids]+=1j*step*c*v
                js[np.arange(size),ids]+=1j*step*s*v
    return tuple(v+v.conj().T for v in (h,jc,js))+(par,)


def phase_pair(a):
    return [float(a.real),float(a.imag)]


def run():
    shape=(16,4,4)
    vol=math.prod(shape)
    q=2*np.pi/shape[0]
    h,jc,js,p=operators(shape,0.,q)
    h_on,_,_,_=operators(shape,.06,q)
    cfg=json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    dwell,dt=cfg["dwell"],cfg["gate_duration"]
    preshake=.7
    read=jc-1j*js
    spatial=np.arange(vol).reshape(shape)
    total=np.zeros((3,3),complex)
    populations=np.zeros((5,2))
    work=0.
    for m in ROOT["masses"]:
        for sign in (1,-1):
            onsite=np.diag(sign*m*p)
            e,b=np.linalg.eigh(h+onsite)
            ep,bp=np.linalg.eigh(h_on+onsite)
            occupied=b[:,e<0]
            prepared=bp@(np.exp(-1j*ep*preshake)[:,None]*(bp.conj().T@occupied))
            work+=(np.sum(e[:,None]*np.abs(b.conj().T@prepared)**2)-np.sum(e[e<0]))/vol
            vstep=(b*np.exp(-1j*e*dwell))@b.conj().T
            rest=prepared.copy()
            # Propagate two distinguishable initial occupied subspaces at once.
            # Columns 0:last are initially A, last:2*last initially B.
            empty=np.zeros_like(prepared)
            ua=np.concatenate((prepared,empty),axis=1)
            ub=np.concatenate((empty,prepared),axis=1)
            last=prepared.shape[1]
            for j in range(3):
                if j:
                    rest=vstep@rest
                    ua=vstep@ua
                    ub=vstep@ub
                    for layer,offset in enumerate((0,1,0,1)):
                        bsites=spatial.ravel()
                        asites=np.roll(spatial,-offset,axis=0).ravel()
                        # Two half exchange gates rotate through the real intermediate state.
                        for half in range(2):
                            au=ua[asites].copy()
                            bu=ub[bsites].copy()
                            ua[asites]=(au-1j*bu)/np.sqrt(2)
                            ub[bsites]=(bu-1j*au)/np.sqrt(2)
                            if j==1 and half==0:
                                populations[layer,0]+=np.sum(abs(ua[:,:last])**2)/vol
                                populations[layer,1]+=np.sum(abs(ub[:,:last])**2)/vol
                if j==1:
                    populations[-1,0]+=np.sum(abs(ua[:,:last])**2)/vol
                    populations[-1,1]+=np.sum(abs(ub[:,:last])**2)/vol
                # Common transverse gauge current, for each choice of initially occupied rail.
                total[j,0]+=(rest.conj()*(read@rest)).sum()/vol
                a=(ua.conj()*(read@ua))+(ub.conj()*(read@ub))
                total[j,1]+=a[:,:last].sum()/vol
                total[j,2]+=a[:,last:].sum()/vol
    rows=[]
    for j,(rest,from_a,from_b) in enumerate(total):
        assert abs(from_a-np.exp(-1j*2*j*q)*rest)<4.e-13
        assert abs(from_b-np.exp(+1j*2*j*q)*rest)<4.e-13
        rows.append({"period_count":j,"lab_time_after_end_of_pulse":j*(dwell+4*dt),
                     "rest_same_elapsed_dwell_only":phase_pair(rest),
                     "A_initial_sea_B_empty_total":phase_pair(from_a),
                     "B_initial_sea_A_empty_total":phase_pair(from_b),
                     "both_seas_common_port":phase_pair(from_a+from_b),
                     "both_seas_rail_difference":phase_pair(from_a-from_b)})
    assert abs(total[2,1]+total[2,2])<2.e-13 and abs(total[2,1])>.0001
    assert np.max(abs(populations[:4]-1))<3.e-12
    assert np.max(abs(populations[-1]-[2.,0.]))<3.e-12
    return {"shape":shape,"q":q,"source_cosine_y_phase":.06,"pulse_duration":preshake,
            "dwell":dwell,"gate_duration":dt,"single_rail_pulse_work_per_site":work,
            "two_rail_pulse_work_per_site":2*work,"after_preparation":rows,
            "empty_partner_A_B_charge_per_original_site_midgates_then_endpoint":populations.tolist()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2.e-7,abs_tol=2.e-11),(a,b)


if __name__=="__main__":
    data=run()
    path=BASE/"independent_results.json"
    if "--check" in sys.argv:
        compare(data,json.loads(path.read_text(encoding="utf8")))
        print("3429 both-rail charge response, physical source work and finite midgate inventory verified.")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
