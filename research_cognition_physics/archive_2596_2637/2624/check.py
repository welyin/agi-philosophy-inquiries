"""Finite contractions and a trace-preserving exchange for a recursively cut quantum relation."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from route import verify as sparse_route


def contraction(d):
    # Columns of the antisymmetric projector, reshaped as two kets and two bras.
    swap = np.eye(d*d).reshape(d,d,d,d).swapaxes(0,1).reshape(d*d,d*d)
    anti = (np.eye(d*d)-swap)/2
    n = d*(d-1)//2
    normalized = anti.reshape(d,d,d,d)/np.sqrt(n)
    one = np.eye(d)/np.sqrt(d)
    val = np.einsum("ijab,ia,jb",normalized,one,one)
    assert abs(val**2 - n/d**2) < 1e-13
    return F(n,d**2)


def simulate(spec):
    t,s,delta=[F(spec[k]) for k in ("t","s","gap")]
    assert t>s>0 and 3*t+2*s==1 and delta>0
    # One normalized selected singular channel between the two extreme shells.
    wa,wb = 3*t,2*s
    p_link = wa*wb
    route_squared = contraction(3) * p_link**3 * contraction(2)
    assert route_squared == p_link**3/12
    assert (t**4*s**2)/(t**3*s**2) == t
    assert (t**3*s**3)/(t**3*s**2) == s
    state0=[float(t)]*3+[float(s)]*2
    beta0=math.log(float(t/s))/float(delta)
    betan=-beta0/5
    eig=np.exp(-betan*np.array([5*float(delta)]*3+[0.,0.]))
    assert np.allclose(eig/eig.sum(),state0)
    # Track positive and negative ports from the compensated preparation.
    codes=[("A",t,[-1,-1,0]),("B",s,[1,1,1])]
    for name,_,charges in codes:
        actual=sum((1-q)*delta for q in charges)
        paired=sum((1+q)*delta for q in charges)
        assert actual==(5*delta if name=="A" else 0) and actual+paired==6*delta
    # Exact old Gibbs probabilities per microstate on each singlet channel.
    forward,back=t**6,s**6
    net_full=5*delta*(forward-back)
    # Coherent physical clock control: exact output at a given swap angle.
    output=[]
    for angle in spec["heat_rabi_angles_in_pi"]:
        rad=math.pi*float(F(angle))
        u=np.array([[math.cos(rad),-1j*math.sin(rad)],[-1j*math.sin(rad),math.cos(rad)]])
        rho=np.diag([float(forward),float(back)])
        post=u@rho@u.conj().T
        change=5*float(delta)*(post[1,1].real-rho[1,1])
        assert abs(change-float(net_full)*math.sin(rad)**2)<1e-13
        assert abs(np.trace(post)-np.trace(rho))<1e-13
        output.append([angle,round(change,13)])
    # All energy-conserving probes share these marginalized contrasts.
    passive_energy=5*delta*(t+2*s)
    erg=5*delta*3*t-passive_energy
    assert erg==10*delta*(t-s)
    return {"direct_eleven_port_contraction":sparse_route(t,s),
            "raw_invariant_route_probability_squared":str(route_squared),
            "color_two_copy_projection":str(contraction(3)),
            "weak_two_copy_projection":str(contraction(2)),
            "beta_original_times_gap":round(beta0*float(delta),12),
            "beta_recursion_times_gap":round(betan*float(delta),12),
            "unconditioned_heat_to_five_ancestor_receivers_per_prepared_input":str(net_full),
            "mean_heat_at_registered_pi_times":output,
            "directional_odds_for_single_completed_swap":str(forward/back),
            "single_business_ergotropy_units":str(erg),
            "business_and_compensator_energies_in_gap_units":[[5,1],[0,6]],
            "original_pairs_per_preparation_attempt":6,
            "original_resource_to_new_joint_success_probability":str(t**3*s**2)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    data=simulate(json.loads((root/"inputs.json").read_text(encoding="utf-8")))
    fn=root/"results.json"
    if args.check:
        assert data==json.loads(fn.read_text(encoding="utf-8"))
    else:
        fn.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
