"""Wilson tree-level transfer poles in a static real magnetic texture."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"inputs.json").read_text("utf8"))


def free(m,p):
    w=1+m+2*np.sum(np.sin(np.array(p)/2)**2)
    s=np.sum(np.sin(p)**2)
    return 2*math.asinh(math.sqrt(((w-1)**2+s)/(4*w)))


def inverse_masses(m,c):
    odd=2/(m*(2+m))
    return odd+1/(1+m),odd+c/(1+m)


def background(width,field):
    x=np.arange(width)-(width-1)//2
    return np.cos(field*x),-np.sin(field*x)


def pencil_parameters(width,m,c,field,spin):
    cy,py=background(width,field)
    a0=1+m+2-cy
    shift=-spin*c*np.sin(field)/2
    diagonal=np.empty(2*width)
    diagonal[0::2]=shift-spin*py
    diagonal[1::2]=shift+spin*py
    return diagonal,a0


def negative_count(diag0,a0,E,periodic):
    """Cyclic scalar LDL inertia; keep the last site as a border for the seam."""
    diag=(diag0-math.sinh(E)).tolist()
    sub=np.ones(len(diag)-1)
    sub[::2]=math.cosh(E)-a0
    sub=sub.tolist()
    pivot=diag[0]
    last=diag[-1]
    edge=float(periodic)
    count=0
    for i in range(len(diag)-2):
        if abs(pivot)<1e-22:
            pivot=-1e-22
        count+=pivot<0
        last-=edge*edge/pivot
        edge=-edge*sub[i]/pivot
        pivot=diag[i+1]-sub[i]*sub[i]/pivot
    if abs(pivot)<1e-22:
        pivot=-1e-22
    count+=pivot<0
    last-=(edge+sub[-1])**2/pivot
    return count+int(last<0)


def pole(width,m,c,field,spin,periodic=True):
    diag,a0=pencil_parameters(width,m,c,field,spin)
    lo,hi=0.,math.log1p(m)+1.2
    assert negative_count(diag,a0,lo,periodic)==width
    assert negative_count(diag,a0,hi,periodic)>width
    for _ in range(40):
        mid=(lo+hi)/2
        if negative_count(diag,a0,mid,periodic)>width:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def dense_pole(width,m,c,field,spin):
    """Positive transfer form for static backgrounds, independent of scalar LDL."""
    cy,py=background(width,field)
    shift=np.roll(np.eye(width),-1,axis=0)
    a=np.diag(1+m+2-cy)-(shift+shift.T)/2
    part=spin*c*math.sin(field)/2*np.eye(width)
    bu,bl=a-part,a+part
    assert np.linalg.eigvalsh(bu)[0]>0 and np.linalg.eigvalsh(bl)[0]>0
    o=(shift-shift.T)/2-spin*np.diag(py)
    i0=np.linalg.inv(bl)
    tr=np.block([[bu+o.T@i0@o,-o.T@i0],[-i0@o,i0]])
    ev=np.linalg.eigvalsh(tr)
    assert ev[0]>0 and np.sum(ev<1)==width
    return math.log(ev[width]),float(ev[0])


def measure(width,m,c,field,periodic=True):
    plus,minus=(pole(width,m,c,field,s,periodic) for s in (1,-1))
    e0=math.log1p(m)
    return dict(aligned=plus,anti_aligned=minus,spin_gap=minus-plus,
                inverse_magnetic=(minus-plus)/field,
                inverse_kinetic_from_center=(plus+minus-2*e0)/field)


def actuator(m,c):
    pars=P["actuator"]
    b,g,step=(pars[k] for k in ("B_at_zero","dB_du","field_step"))
    width=pars["strip_width"]
    values=[measure(width,m,c,b+h,False) for h in (-step,0,step)]
    force=-g*(values[2]["spin_gap"]-values[0]["spin_gap"])/(2*step)
    forces=[-g*(values[2][name]-values[0][name])/(2*step) for name in ("aligned","anti_aligned")]
    other=measure(pars["recheck_width"],m,c,b,False)
    error=max(abs(other[k]-values[1][k]) for k in ("aligned","anti_aligned"))
    assert abs(forces[1]-forces[0]-force)<1e-13 and error<1e-8
    return dict(spin_flip_energy=values[1]["spin_gap"], forces_at_zero=forces, force_change=force,
                weak_field_force_change=-g*inverse_masses(m,c)[1], width_change=error,
                clamped_difference_work_for_upward_field_step=values[2]["spin_gap"]-values[1]["spin_gap"])


def run():
    report={}
    for m in P["masses"]:
        e0=free(m,[0.,0.,0.])
        kappa=1/(2*(4+m))
        i2,_=inverse_masses(m,0)
        finite=[2*(free(m,[q,0,0])-e0)/q**2 for q in P["momentum_steps"]]
        rich=(4*finite[1]-finite[0])/3
        assert abs(e0-math.log1p(m))<4e-16 and abs(rich-i2)<2e-6
        samples={}
        for c in P["clover_coefficients"]:
            i2,ib=inverse_masses(m,c)
            width=P["dense_reference_period"]
            b=2*np.pi/width
            errors=[]
            for s in (1,-1):
                exact_ev,min_eig=dense_pole(width,m,c,b,s)
                calc=pole(width,m,c,b,s)
                errors.append(abs(calc-exact_ev))
                assert abs(calc-pole(width,m,c,-b,-s))<3e-10
            assert max(errors)<4e-11
            vals=[measure(n,m,c,2*np.pi/n) for n in P["magnetic_periods"]]
            fields=2*np.pi/np.array(P["magnetic_periods"][-3:],float)
            # Unfitted small-field limit after removing O(B), O(B²) terms.
            weights=[np.prod([-bk/(bj-bk) for k,bk in enumerate(fields) if k!=j])
                     for j,bj in enumerate(fields)]
            ext=[float(np.dot(weights,[r[key] for r in vals[-3:]]))
                 for key in ("inverse_magnetic","inverse_kinetic_from_center")]
            assert abs(ext[0]-ib)<.0015 and abs(ext[1]-i2)<.0015
            samples[str(c)]=dict(magnetic_mass=1/ib, tree_g=2*ib/i2, finite_fields=vals,
                                 extrapolated_inverse_masses=ext,
                                 dense_vs_pencil_max_error=max(errors), source=actuator(m,c))
        report[str(m)]=dict(rest_mass=e0,kinetic_mass=1/i2,soft_speed_squared=e0*i2,
                            hopping_parameter=kappa,spatial_B_uniform_lower_bound=1-6*kappa,
                            zero_field_recoil=finite,extrapolated_inverse_kinetic=rich,routings=samples)
    calibration=P["calibration_mass"]
    fits={}
    for c in P["clover_coefficients"]:
        magnetic=report[str(calibration)]["routings"][str(c)]["extrapolated_inverse_masses"][0]
        measured=(1+calibration)*(magnetic-2/(calibration*(2+calibration)))
        predictions={}
        for m in P["masses"]:
            if m==calibration:
                continue
            predicted=inverse_masses(m,measured)[1]
            holdout=report[str(m)]["routings"][str(c)]["extrapolated_inverse_masses"][0]
            predictions[str(m)]=dict(predicted_inverse_magnetic=predicted,
                                     finite_flux_extrapolation=holdout, residual=holdout-predicted)
        fits[str(c)]=dict(fitted_coefficient=measured, other_masses=predictions)
    return dict(samples=report,calibration_at_single_mass=fits)


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=3e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=run()
    path=ROOT/"results.json"
    if args.check:
        assert close(results,json.loads(path.read_text("utf8"))),"3512 mismatch"
        print("3512 real magnetic Wilson transfer spectrum checked")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
