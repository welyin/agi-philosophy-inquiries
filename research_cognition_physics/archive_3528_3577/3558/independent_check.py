"""Single standing mode, coherent two-setting reference, and a finite work ladder."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ELL=math.log(3)/2
T=math.pi*math.sqrt(3)/2


def sectors(sigma,cut):
    b=np.diag(np.sqrt(np.arange(1,cut)),1)
    number=np.arange(cut)
    ident=np.eye(cut)
    q2=np.diag(number+.5)+(b@b+(b@b).T)/2
    outputs=[]
    states=[]
    for lam in (-ELL,ELL):
        rate,z=math.exp(lam),sigma*lam
        h=rate*(math.cosh(z)*np.diag(number+.5)-math.sinh(z)*(b@b+(b@b).T)/2)
        eig,base=np.linalg.eigh(h)
        psi=base@(np.exp(-1j*eig*T)*base[0].conj())
        p=abs(psi)**2
        w_on=h[0,0]-.5
        w_net=float(p@number)
        w_off=float(p@(number+.5)-np.vdot(psi,h@psi).real)
        assert abs(w_off+w_on-w_net)<1e-11
        varq=float(np.vdot(psi,q2@psi).real)
        assert abs(varq-math.exp(2*z)/2)<2e-10
        outputs.append(dict(lam=lam,clock_rate=rate,clock_phase=rate*T,
                            q_variance=varq,p_variance=2*(w_net+.5)-varq,
                            W_on=w_on,W_off=w_off,W_net=w_net,
                            vacuum_return=float(p[0])))
        states.append(psi)
    overlap=np.vdot(states[0],states[1])
    assert abs(abs(overlap)-1/math.sqrt(math.cosh(2*sigma*ELL)))<2e-13
    return outputs,states,overlap


def calculate():
    result=[]
    for sigma in (0.,1.):
        arms,states,overlap=sectors(sigma,100)
        other,_,check=sectors(sigma,72)
        assert abs(check-overlap)<2e-12
        for a,b in zip(arms,other):
            assert max(abs(a[k]-b[k]) for k in a)<2e-10
        cap_rows=[]
        r=sigma*ELL
        for cap in (0,2,4,8,12):
            n=np.arange(cap//2+1)
            ideal=np.array([math.comb(2*int(j),int(j))*(math.tanh(r)**2/4)**int(j)/math.cosh(r)
                            for j in n])
            retained=float(sum(ideal))
            contrast=float(np.dot((-1.)**n,ideal)/retained)
            ED=np.vdot(states[0][:cap+1],states[1][:cap+1])
            assert abs(abs(ED)/retained-abs(contrast))<2e-12
            cap_rows.append(dict(available_work=cap,excluded_probability=max(0.,1-retained),
                                 capped_visibility=abs(contrast),
                                 capped_mean_work=float(np.dot(2*n,ideal)/retained)))
        result.append(dict(sigma=sigma,arms=arms,reference_visibility=abs(overlap),
                           reference_phase=float(np.angle(overlap)),budget=cap_rows))
    return dict(a=1.,scale_half_separation=ELL,total_time=T,oscillator_frequency0=1.,
                finite_clock_example=dict(P_interval=[-8.,8.],calibrated_energy=.8,
                                          fractional_rate_error=.05,latest_duration=16./(.8*.95)),
                cases=result)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=5e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3558 phase-matched standing-mode reference, work statistics and finite budget verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
