"""A charged leaf attached to the pre-existing four-corner Z12 face."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
D=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def batch(r,leaf):
    phase=2*math.pi*D["weak_charge"]*r/12
    p=np.exp(1j*phase)
    def rectangular(lam):
        return np.array([[1,1,lam],[1,p,0]],dtype=complex)
    def hamiltonian(lam):
        matrix=rectangular(lam)
        return np.block([[np.zeros((3,3)),matrix.conj().T],[matrix,np.zeros((2,2))]])
    def evolution(h,t):
        e,v=np.linalg.eigh(h)
        return (v*np.exp(-1j*t*e))@v.conj().T
    def bond(i,j):
        h=np.zeros((5,5))
        h[i,j]=1
        h[j,i]=1
        return h
    def read(state,theta):
        moved=evolution(bond(0,3),math.pi/2)@state
        moved[3]*=np.exp(1j*theta)
        out=evolution(bond(1,3),math.pi/4)@moved
        return abs(out[3])**2

    matrix=rectangular(leaf)
    zero=np.array([-leaf*p,leaf,p-1],dtype=complex)
    zero/=np.linalg.norm(zero)
    assert np.linalg.norm(matrix@zero)<1e-12
    z5=np.r_[zero,0,0]
    vals,vecs=np.linalg.eigh(hamiltonian(leaf))
    assert abs(np.vdot(z5,vecs[:,2]))>1-1e-12
    assert np.allclose(vals,-vals[::-1]) and abs(vals[2])<1e-12
    prob=abs(zero)**2
    upper=read(z5,math.pi/2)
    lower=read(z5,-math.pi/2)
    assert abs(upper-lower-(1-prob[2])*math.sin(phase))<1e-12
    assert abs(vals[3]-math.sqrt((4+leaf**2-math.sqrt(leaf**4+8))/2))<1e-12
    # The same occupation predicts the inertial Dirac gap after supplying an opposite chirality.
    mass=D["added_partner_ratio"]
    def partner_gap(y):
        complete=np.vstack([matrix,[0,0,y]])
        return np.linalg.svd(complete,compute_uv=False)[-1]
    assert abs(partner_gap(.0001)/.0001-math.sqrt(prob[2]))<1e-8
    assert abs(prob[2]+abs(upper-lower)-1)<1e-12
    # Gauge dressing leaves all physical probabilities invariant.
    g=np.exp(1j*2*math.pi*D["weak_charge"]*np.array([1,0,3,2,9])/12)
    transformed=np.diag(g[3:])@matrix@np.diag(g[:3].conj())
    assert np.linalg.norm(transformed@(g[:3]*zero))<1e-12
    # Fully specified finite, closed transport, with all old tags acted on by identity.
    steps=D["preparation"]["steps"]
    time=D["preparation"]["duration_hbar_per_J"]
    state=np.array([0,0,1,0,0],dtype=complex)
    for i in range(steps):
        applied=leaf*(i+.5)/steps
        state=evolution(hamiltonian(applied),time/steps)@state
    assert abs(np.linalg.norm(state)-1)<1e-12
    z=abs(np.vdot(z5,state))**2
    assert z>.98
    recorded={"closed_face_phase_cos":math.cos(phase),"closed_face_phase_sin":math.sin(phase),
              "uniform_charge_divided_by_g":D["weak_charge"]*sum(prob),
              "leaf_fraction":prob[2],"gap_to_heavy_states_J":vals[3],
              "P_read_plus":upper,"P_read_minus":lower,"difference_plus_minus":upper-lower,
              "partner_light_mass_slope":math.sqrt(prob[2]),"partner_light_mass_at_u_equal_0.2J":partner_gap(mass),
              "squared_mass_slope_plus_absolute_signed_contrast":prob[2]+abs(upper-lower),
              "ramp_loaded_zero_probability":z,"ramp_P_plus":read(state,math.pi/2),
              "ramp_P_minus":read(state,-math.pi/2)}
    return {k:round(float(v),9) for k,v in recorded.items()}


def run():
    rep=D["anomaly_free_candidate"]
    linear=sum(q*n for q,n in rep)
    cubic=sum(q**3*n for q,n in rep)
    assert linear==cubic==0
    return {"round":3185,
            "cases":{f"r{r}_leaf{leaf}":batch(r,leaf) for r in D["angles_mod12"]
                     for leaf in D["added_leaf_ratios"]},
            "ramp_minimum_gap_J":round(math.sqrt(2-math.sqrt(2)),9),
            "single_surviving_left_weak_mode_linear_and_cubic_anomalies":[3,27],
            "two_component_left_weak_doublet_linear_and_cubic_U1_anomalies":[6,54],
            "example_external_four_dimensional_U1_completion_anomalies":[linear,cubic]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==result
        print("3185 OK: same ring flux, exact dark mode, sampled loading, signed read and partner mass")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

