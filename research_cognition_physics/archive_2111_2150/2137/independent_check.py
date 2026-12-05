"""Independent 16-state check. Keep both physical address identities through the last read."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def op(x,y=None):
    return np.outer(x, (x if y is None else y).conj())


def traceprob(matrix):
    t=np.trace(matrix)
    if abs(t.imag)>2e-12:
        raise ValueError("Nonreal probability")
    return t.real


def joint_law(rho,pulse,bands):
    return np.array([[traceprob(q@pulse@p@rho@p@pulse.conj().T@q)
                      for q in bands] for p in bands])


def results():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    source=json.loads((HERE/inp["star"]).read_text(encoding="utf-8"))
    thermal=json.loads((HERE/inp["thermal"]).read_text(encoding="utf-8"))
    delta=source["hub_detuning_over_K"]
    coupling=math.sqrt(source["squared_real_hopping_over_K_squared"])
    temp=thermal["k_B_T_over_link_stiffness"]
    omega=math.hypot(delta,math.sqrt(12)*coupling)
    mu=(omega-delta)/2
    z=mu/omega
    hub=np.array([0.,0,0,1])
    bright=np.array([1.,1,1,0])/math.sqrt(3)
    low=math.sqrt(1-z)*bright+math.sqrt(z)*hub  # actual negative hoppings
    upper=math.sqrt(1-z)*hub-math.sqrt(z)*bright
    dark_c=np.array([2.,-1,-1,0])/math.sqrt(6)
    dark_s=np.array([0.,1,-1,0])/math.sqrt(2)
    ten=np.kron
    single=np.stack([low,dark_c,dark_s,upper],axis=1)
    energies=[0,mu,mu,omega]
    h=single@np.diag(energies)@single.T
    site_h=np.diag([mu,mu,mu,delta+mu])
    site_h[:3,3]=site_h[3,:3]=-coupling
    assert np.allclose(h,site_h)
    p=np.exp(-np.array(energies)/temp)
    p/=p.sum()
    gibbs=ten(single@np.diag(p)@single.T,single@np.diag(p)@single.T)
    by_energy={}
    for i in range(4):
        for j in range(4):
            index=int(round(2*(energies[i]+energies[j])))
            assert abs(index/2-energies[i]-energies[j])<1e-12
            by_energy[index]=by_energy.get(index,0)+op(ten(single[:,i],single[:,j]))
    bands=[by_energy[key] for key in sorted(by_energy)]
    shell=by_energy[int(round(2*mu))]
    w=p[0]*p[1]
    eta=w/2
    x=np.zeros((16,16),complex)
    for v,sign in [(dark_c,1),(dark_s,-1)]:
        a,b=ten(low,v),ten(v,low)
        x+=sign*1j*(op(a,b)-op(b,a))
    alternative=gibbs+eta*x
    assert np.allclose(alternative,alternative.conj().T)
    assert np.linalg.eigvalsh(alternative).min()>0
    assert np.allclose(shell@x@shell,x)
    fraction=eta/w
    entropy_loss=2*w*((1+fraction)*math.log1p(fraction)+(1-fraction)*math.log1p(-fraction))
    block=x.reshape(4,4,4,4)
    assert np.allclose(np.trace(block,axis1=0,axis2=2),0)
    assert np.allclose(np.trace(block,axis1=1,axis2=3),0)
    shift=np.eye(4)[:,[1,2,0,3]]
    rotate=ten(shift,shift)
    assert np.allclose(x+rotate@x@rotate.T+rotate.T@x@rotate,0)
    swapped=ten(np.eye(4),np.eye(4)).reshape(4,4,16).transpose(1,0,2).reshape(16,16)
    assert np.allclose(swapped@x@swapped.T,-x)
    leaf_pair=np.diag([1.]+[0.]*15)
    # Full two-time law, per page, on a complex relative menu; the two Kraus
    # amplitudes are a real orthonormal page basis with a common site phase.
    for r in [0,1]:
        diag=[]
        for a in range(4):
            for b in range(4):
                d=3 if max(a,b)==3 else (a-b)%3
                amp=(math.cos,math.sin)[r]([0.,math.pi/2,math.pi/4,math.pi/4][d])
                diag.append(amp*np.exp(1j*[.32,-.81,.25,.71][d]))
        pulse=np.diag(diag)
        assert np.allclose(joint_law(gibbs,pulse,bands),joint_law(alternative,pulse,bands))
    for loc in range(16):
        click=np.zeros((16,16));click[loc,loc]=1
        assert np.allclose(joint_law(gibbs,click,bands),joint_law(alternative,click,bands))
    pa=ten(op(dark_c)+op(dark_s),op(low))
    pb=ten(op(low),op(dark_c)+op(dark_s))
    shell_weight=traceprob(shell@gibbs)
    assert abs(shell_weight-4*w)<1e-12
    actual=[]
    for sign in [1,-1]:
        pulse=np.eye(16)+(np.exp(-1j*sign*math.pi/2)-1)*leaf_pair
        assert np.allclose(joint_law(gibbs,pulse,bands),joint_law(alternative,pulse,bands))
        row={}
        for name,state in [("gibbs",gibbs),("stationary_competitor",alternative)]:
            if abs(traceprob(shell@state)-shell_weight)>1e-12:
                raise ValueError("initial shell weights differ")
            post=pulse@shell@state@shell@pulse.conj().T
            pa_pb=[float(traceprob(ob@post)) for ob in [pa,pb]]
            signed=pa_pb[0]-pa_pb[1]
            if name=="stationary_competitor":
                assert abs(signed-sign*4*eta*2*(1-z)/9)<1e-12
            else:
                assert abs(signed)<1e-12
            pregate=pulse@state@pulse.conj().T
            assert abs(traceprob((pa-pb)@pregate)-signed)<1e-12
            row[name]={"initial_shell_and_final_A_dark_B_low":round(pa_pb[0],12),
                       "initial_shell_and_final_A_low_B_dark":round(pa_pb[1],12),
                       "signed_difference_per_initial_shell":round(signed/shell_weight,12),
                       "signed_difference_per_all_loaded":round(signed,12)}
        actual.append(row)
    return {"units":"K; initial-shell selection if used is a degenerate total-energy measurement",
            "initial_shell_energy_above_pair_ground":round(mu,12),"kBT":temp,
            "weight_per_initial_shell_basis_state":round(w,12),"coherence_strength_eta":round(eta,12),
            "initial_shell_probability":round(shell_weight,12),
            "entropy_decrease_in_nats":round(entropy_loss,12),
            "equilibrium_free_energy_cost_over_K":round(temp*entropy_loss,12),
            "challenged_phase_plus_minus_pi_over_two":actual,
            "one_sign_all_trials_TV_error_for_separated_models_strictly_less_than":
            round((4*eta*2*(1-z)/9)/4,12)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=json.dumps(results(),ensure_ascii=False,indent=2)+"\n"
    dst=HERE/"independent_results.json"
    if args.check:
        if json.loads(raw)!=json.loads(dst.read_text(encoding="utf-8")):
            raise SystemExit("independent results differ")
    else:
        dst.write_text(raw,encoding="utf-8")
    print("2137 independent",hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
