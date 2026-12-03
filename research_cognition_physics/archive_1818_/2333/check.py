"""Kandel geometry, two real dwell locations and the same spin-4 partner."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1,-1])
ONE=np.eye(2)


def num(a):
    a=round(float(np.real(a)),9)
    return a if a else 0.


def verify(x,y):
    np.testing.assert_allclose(x,y,atol=1e-11,rtol=0.)


def tensor(a,b,c):
    return np.kron(np.kron(a,b),c)


def unit(h,t):
    e,u=np.linalg.eigh(h)
    return (u*np.exp(-2j*np.pi*t*e))@u.conj().T


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    b=np.array(cfg["author_fitted_H_over_h_site_sigma_z_MHz_dots_2_3_4"])
    j=cfg["author_simulation_J23_MHz"]
    free=b[0]*tensor(Z,ONE,ONE)+b[1]*tensor(ONE,Z,ONE)+b[2]*tensor(ONE,ONE,Z)
    exchange=j*sum(tensor(s,s,ONE) for s in (X,Y,Z))/4
    f34,f24,f23=2*np.array([b[1]-b[2],b[0]-b[2],b[0]-b[1]])
    verify(2*f34*f24,f34*f34+f24*f24-f23*f23)
    tau_b=cfg["second_dwell_cycles"]/abs(f24)
    cycles=cfg["first_dwell_cycles_positive_negative"]
    tau=np.array([0,*cycles])/abs(f34)
    vac=np.array([1.,0.])
    singlet=np.array([0,1,-1,0])/np.sqrt(2)
    state=np.kron(vac,singlet)
    effect=np.kron(ONE,np.outer(singlet,singlet))
    swap=np.eye(8).reshape(2,2,2,8).swapaxes(0,1).reshape(8,8)
    def test(u):
        vals=[]
        for t in tau:
            out=u@unit(free,tau_b)@u@unit(free,t)@state
            vals.append(np.vdot(out,effect@out).real)
        p0,plus,minus=vals
        m=plus+minus
        residual=2*m-1-(2*p0-m)**2-(minus-plus)**2
        verify(residual,0.)
        return {"P0_Ppositive_Pnegative":list(map(num,vals)),
                "signed_visible_difference":num(plus-minus),"pure_return_residual":num(residual)}
    ideal=test(swap)
    verify(ideal["P0_Ppositive_Pnegative"],[.5,1.,0.])
    # Published model inputs, two explicitly declared timing conventions.
    frequency=np.sqrt(j*j+f23*f23)
    windows=[cfg["author_simulation_rotation_odd_pi"]/(2*f) for f in (frequency,j)]
    samples=[test(unit(free+exchange,t)) for t in windows]
    # An ensemble flips the remote gradient relative to the local one with prob. 1/2.
    locked=np.array([.5,1.,0.])
    reversed_gradient=np.array([.5,0.,1.])
    mixed=(locked+reversed_gradient)/2
    p0,plus,minus=mixed
    m=plus+minus
    return {"round":2333,"signed_free_frequencies_MHz_34_24_23":list(map(num,[f34,f24,f23])),
            "new_front_dwell_ns_zero_positive_negative":list(map(num,1000*tau)),
            "remote_dwell_ns":num(1000*tau_b),
            "ideal_gates_and_fitted_field_example":ideal,
            "single_rectangular_pulse_maximum_antiparallel_exchange_in_fitted_model":
                num(j*j/(j*j+f23*f23)),
            "finite_constant_pulse_examples":{"effective_3pi_time_ns":num(1000*windows[0]),
                "effective_3pi":samples[0],"bare_3pi_time_ns":num(1000*windows[1]),"bare_3pi":samples[1]},
            "two_sign_ensemble_ideal_gates":{"same_single_hold_probability_at_all_t":True,
                "new_three_probabilities":list(map(num,mixed)),
                "which_path_or_ensemble_gap":num(2*m-1-(2*p0-m)**2-(minus-plus)**2)},
            "reported_data_reanalysed":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode("utf-8")
    path=HERE/"results.json"
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("2333 replay mismatch")
    else:
        with path.open("xb") as handle:
            handle.write(data)
    print("2333",hashlib.sha256(data).hexdigest()[:12])
