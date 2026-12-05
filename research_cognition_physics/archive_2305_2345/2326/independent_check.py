"""How much side information and motional return follow from Webb et al.'s Bell fidelity?"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def small(x):
    return np.round(np.asarray(x), 10).tolist()


def guess_bound(fidelity, even=1.):
    visibility = max(0., 2*fidelity/even-1)
    return (1+np.sqrt(1-visibility**2))/2


def residue_prob(q):
    powers=q**np.arange(3)
    return powers/sum(powers)


def audit():
    # Explicitly printed in the final paper (Fig.4 and adjacent paragraph);
    # the normalized fidelities in Figs.2 and 3 are different quantities.
    mean, width=53.,4.
    hot_two=(.85,.01)
    hot_one=(.50,.05)
    f, df=hot_two
    mu=2*f-1
    e0=np.array([1.,0.])
    e1=np.array([mu,np.sqrt(1-mu**2)])
    rho0,rho1=np.outer(e0,e0)/2,np.outer(e1,e1)/2
    guess=(1+sum(abs(np.linalg.eigvalsh(rho0-rho1))))/2
    assert abs(guess-guess_bound(f))<1e-12
    total=(np.kron([1,0,0,0],e0)+np.kron([0,0,0,1],e1))/np.sqrt(2)
    spin=total.reshape(4,2) @ total.reshape(4,2).T
    bell=np.array([1.,0,0,1])/np.sqrt(2)
    assert abs(bell @ spin @ bell-f)<1e-12
    q=mean/(mean+1)
    w0,w1,w2=w=residue_prob(q)
    cos=(w2*w2-w0*w0-w1*w1)/(2*w0*w1)
    theta=np.arccos(cos)
    phases=np.array([1.,np.exp(1j*theta),0.],complex)
    phases[2]=-(w[0]+w[1]*phases[1])/w[2]
    np.testing.assert_allclose(abs(phases),1.,atol=1e-12)
    assert abs(w@phases)<1e-13
    occupation=np.arange(6000)
    pn=(1-q)*q**occupation
    half_turn=np.cos(np.pi*occupation)
    np.testing.assert_allclose([pn.sum(),pn@occupation],[1.,mean],atol=1e-10)
    assert abs(pn@phases[occupation%3])<1e-13
    assert abs((pn@half_turn)**2-(2*mean+1)**-2)<1e-12
    ripple=[abs(residue_prob(n/(1+n))@phases)**2 for n in (mean-width,mean,mean+width)]
    ramsey=(1+phases[1].real)/2
    # A prefix phase on an untested spin input preserves every |00> preparation.
    prefix=np.diag([1.,1.,-1.,-1.])
    assert np.trace(prefix)==0 and prefix[0,0]==1
    return {
        "round":2326, "source":"https://doi.org/10.1103/PhysRevLett.121.180501",
        "published_hot_mean_and_width":[mean,width],"published_hot_two_tone_fidelity_and_width":list(hot_two),
        "published_hot_one_tone_fidelity_and_width":list(hot_one),
        "even_spin_label_guess_upper_two_tone_central_and_one_width_lower_F":
            small([guess,guess_bound(f-df)]),
        "even_spin_label_guess_upper_one_tone_central":float(guess_bound(hot_one[0])),
        "hot_thermal_residue_probabilities_mod_3":small(w),
        "energy_preserving_phase_witness_angles_rad":small(np.angle(phases)),
        "purification_overlap_squared_mod3_at_n49_53_57":small(ripple),
        "common_half_turn_purification_overlap_squared_n53":small((2*mean+1)**-2),
        "ideal_motional_01_ramsey_return_for_identity_half_turn_mod3":small([1.,0.,ramsey]),
        "possible_hot_n0_herald_fraction_if_available":small(1/(1+mean)),
        "gate_start_spin_input_checked": "|0'0'>", "experimental_purification_or_Ramsey":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(audit(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=raw:
            raise SystemExit("2326 independent result mismatch")
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    print("2326 independent",hashlib.sha256(raw).hexdigest()[:12])
