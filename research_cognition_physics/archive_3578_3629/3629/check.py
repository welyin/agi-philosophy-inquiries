import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def scatter(w,zs,times,lead):
    m=np.eye(2,dtype=complex)
    for z,t in zip(zs,times):
        u=z/lead
        m=(np.eye(2)*np.cos(w*t)+1j*np.sin(w*t)*np.array([[0,1/u],[u,0]]))@m
    h=np.array([[1,1],[1,-1]])/np.sqrt(2)
    transfer=h@m@h
    return 1/transfer[1,1],-transfer[1,0]/transfer[1,1],transfer

def pulses(zs,times,lead,length):
    z=np.r_[lead,zs,lead]
    # Each boundary sees arrivals from the left and right at the same physical tick.
    left=np.zeros((length+max(times)+1,len(z)-1))
    right=np.zeros_like(left)
    left[0,0]=1.
    reflected,transmitted=np.zeros(length),np.zeros(length)
    for n in range(length):
        for i,(zl,zr) in enumerate(zip(z[:-1],z[1:])):
            r=(zl-zr)/(zl+zr)
            t=2*np.sqrt(zl*zr)/(zl+zr)
            to_left=r*left[n,i]+t*right[n,i]
            to_right=t*left[n,i]-r*right[n,i]
            if i==0:
                reflected[n]=to_left
            else:
                right[n+times[i-1],i-1]+=to_left
            if i==len(z)-2:
                transmitted[n]=to_right
            else:
                left[n+times[i],i+1]+=to_right
    return transmitted,reflected

def compute(cfg):
    times=np.array(cfg["passage_ticks"])
    T=times.sum()
    out=[]
    for name,zvalues in cfg["profiles"].items():
        for lead in cfg["lead_impedances"]:
            zs=np.array(zvalues)
            u=np.log(zs/lead)
            tau=times@np.cosh(u)
            r1=times@np.sinh(u)
            excess=(tau**2-r1**2)/T**2-1
            var=times@((u-times@u/T)**2)/T
            assert var<excess+2e-13
            L=times@np.exp(abs(u))
            w=cfg["low_frequency"]
            t,r,m=scatter(w,zs,times,lead)
            est_tau=-(1/t).imag/w
            est_r=(r/t).imag/w
            error=(np.sinh(w*L)-w*L)/w
            assert max(abs(est_tau-tau),abs(est_r-r1))<=error+1e-13
            independent_L=(T+cfg["independent_T_error"])*cfg["known_max_impedance_ratio"]*max(lead,1/lead)
            tolerance=(np.sinh(w*independent_L)-w*independent_L+cfg["instrument_transfer_entry_error"])/w
            denominator_error=cfg["independent_T_error"]
            low=(max(0,abs(est_tau)-tolerance)**2-(abs(est_r)+tolerance)**2)/(T+denominator_error)**2-1
            high=((abs(est_tau)+tolerance)**2-max(0,abs(est_r)-tolerance)**2)/(T-denominator_error)**2-1
            assert low<=excess+1e-12 and high>=excess-1e-12
            signal,echo=pulses(zs,times,lead,cfg["time_limit"])
            ticks=np.arange(len(signal))
            np.testing.assert_allclose([signal.sum(),echo.sum(),ticks@signal,ticks@echo],[1,0,tau,r1],atol=1e-10)
            assert np.flatnonzero(abs(signal)>1e-12)[0]==T
            np.testing.assert_allclose(signal@signal+echo@echo,1,atol=1e-12)
            test=cfg["blind_frequency"]
            rt,rr,_=scatter(test,zs,times,lead)
            np.testing.assert_allclose([np.exp(1j*ticks*test)@signal,np.exp(1j*ticks*test)@echo],[rt,rr],atol=1e-11)
            out.append(dict(profile_id=cfg["profile_ids"][name],lead=lead,front=int(T),
                            zero_frequency_phase_delay=tau,reflection_slope=r1,normalized_variation_bound=excess,
                            log_variance=var,finite_nonuniformity_interval=[low,high],finite_tau=est_tau,finite_reflection=est_r,error_bound=error,
                            prompt_energy=signal[T]**2,all_transmitted_energy=signal@signal,
                            blind_transmission=abs(rt)**2,blind_reflection=abs(rr)**2))
    return dict(samples=out)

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
