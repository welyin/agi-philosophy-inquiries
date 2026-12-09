"""Two loaded color clocks, closed return of the physical rail, and reversed schedules."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
I=np.eye(2)
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1.,-1.])
OCC=(I-Z)/2
D=CFG["exchange"]
E=3*CFG["epsilon"]*OCC
P=D*(Z+math.sqrt(8)*X)/3
T=CFG["shutter_cycle"]
PEAK=math.sqrt(CFG["shutter_rabi_frequency_squared"])
INITIAL=np.ones(2)/math.sqrt(2)


def unitary(h,time):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*e*time))@v.conj().T


def pulse(amp,delta,count):
    step=T/count
    a,b=1+0j,0j
    dwell=0.
    for j in range(count):
        g=amp*math.sin(math.pi*(j+.5)/count)**2
        r=math.hypot(g,delta/2)
        c=math.cos(r*step)
        s=-1j*math.sin(r*step)/r
        an=(c-s*delta/2)*a+s*g*b
        bn=(c+s*delta/2)*b+s*g*a
        dwell+=(abs(b)**2+abs(bn)**2)*step/2
        a,b=an,bn
    phase=np.exp(-1j*delta*T/2)
    return a*phase,b*phase,dwell


def read_gates(ue,up):
    out={}
    products=[up@ue,ue@up]
    for name,matrix in zip(("E_then_P","P_then_E"),products):
        state=matrix@INITIAL
        energy=float(np.vdot(state,(P+E)@state).real)
        out[name]={"eight":abs(state[1])**2,
                   "diagnostic_latch_work":energy-float(np.vdot(INITIAL,(P+E)@INITIAL).real),
                   "blind_direct_mesons_eight":abs(matrix[1,0])**2}
    effect=products[0].conj().T@OCC@products[0]-products[1].conj().T@OCC@products[1]
    overlap=abs(np.trace(products[0].conj().T@products[1]))/2
    out["flux_optimal_difference"]=float(np.linalg.norm(effect,2))
    out["Bell_input_overlap"]=overlap
    out["half_diamond_distance"]=math.sqrt(1-overlap**2)
    return out


def rail_operator(op,phase):
    mean=np.trace(op).real/2
    minus= (I-(op-mean*I)/D)/2
    plus=I-minus
    return plus*phase+minus*np.conj(phase)


def smooth(count):
    left,right=CFG["smooth_amplitude_bracket"]
    def residual(amp):
        off=pulse(amp,D,count)[1]*np.exp(1j*D*T/2)
        assert abs(off.real)<1e-12
        return off.imag
    bracket_res=[residual(left),residual(right)]
    bound=right*math.pi*T/(4*count)
    assert bracket_res[0]<-bound and bracket_res[1]>bound
    for _ in range(42):
        mid=(left+right)/2
        if residual(mid)<0: left=mid
        else: right=mid
    peak=(left+right)/2
    a,b,dwell=pulse(peak,D,count)
    a2,b2,dwell2=pulse(peak,-D,count)
    assert max(abs(b),abs(b2),abs(a2-a.conjugate()),abs(dwell2-dwell))<3e-12
    return {"peak":peak,"interval":T,"dwell":dwell,"bracket_signed_residuals":bracket_res,
            "midpoint_norm_bound":bound,"gate_phase_plus":float(np.angle(a)),
            "schedules":read_gates(rail_operator(E,a),rail_operator(P,a))}


def complete_square(time):
    kron=np.kron
    rail_e=kron(kron(OCC,I),E-D*I)
    rail_p=kron(kron(I,OCC),P)
    base=rail_e+rail_p
    e_drive=PEAK*kron(kron(X,I),I)
    p_drive=PEAK*kron(kron(I,X),I)
    start=np.kron(np.array([1.,0.,0.,0.]),INITIAL)
    out={}
    for title,drives in (("E_then_P",(e_drive,p_drive)),("P_then_E",(p_drive,e_drive))):
        psi=start.copy()
        work=0.
        for drive in drives:
            work+=np.vdot(psi,drive@psi).real
            psi=unitary(base+drive,time)@psi
            work-=np.vdot(psi,drive@psi).real
        assert abs(work-np.vdot(psi,base@psi).real)<2e-12
        out[title]={"eight":float(sum(abs(psi.reshape(4,2)[:,1])**2)),
                    "rail_leakage":float(sum(abs(psi[2:])**2)),"external_switch_work":float(work)}
    return out


def run():
    ideal=read_gates(unitary(E,T/2),unitary(P,T/2))
    full=complete_square(T)
    for title in ("E_then_P","P_then_E"):
        assert abs(ideal[title]["eight"]-full[title]["eight"])<1e-12
        assert full[title]["rail_leakage"]<1e-24
    coarse,fine=[smooth(n) for n in CFG["smooth_steps"]]
    assert abs(coarse["schedules"]["E_then_P"]["eight"]-fine["schedules"]["E_then_P"]["eight"])<1e-6
    dt=CFG["duration_error"]
    mistimed=complete_square(T+dt)
    return {"rectangular":{"pulse_duration":T,"both_clocks_dwell_per_active_pulse":15*T/32,
                           "peak_occupancy":15/16,"per_input_dwell_operator_eigenvalues":
                           [T*(1-.25)/2,T*(1+.25)/2],"schedules":ideal,"full_rails":full},
            "smooth":fine,"smooth_doubled_grid_change":abs(coarse["peak"]-fine["peak"]),
            "duration_error":dt,"mistimed_two_active_stages":mistimed}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=run()
    file=HERE/"results.json"
    if p.parse_args().check:
        assert close(data,json.loads(file.read_text(encoding="utf-8")))
        print("3480 OK: exact rail cycles, shared local dwell, flux order and finite switching")
    else:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
