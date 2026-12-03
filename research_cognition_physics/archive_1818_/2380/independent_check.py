"""Signed recoil polarimetry with antipodal acceptance and collinear preparation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAULI = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
ID = np.eye(2)


def check_signed_effects():
    # Arbitrary S/P relative phases and axes; no parent polarization input.
    for p in [0.31+0.2j,-0.48j,-0.55-0.18j]:
        intensity=1+abs(p)**2
        alpha=2*p.real/intensity
        for axis in [[1.,2.,3.],[-3.,8.,2.],[0.,0.,1.]]:
            n=np.einsum("i,ijk->jk",np.array(axis)/np.linalg.norm(axis),PAULI)
            for h in [-1,1]:
                effects=[]
                for path in [-1,1]:
                    m=(ID+p*path*n)/np.sqrt(intensity)
                    read=(ID+h*path*n)/2
                    effect=m.conj().T@read@m
                    assert np.allclose(effect,(1+h*alpha)*read)
                    effects.append(effect)
                assert np.allclose(sum(effects),(1+h*alpha)*ID)
                d=0.1
                assert np.allclose((1-d)*effects[0]+(1+d)*effects[1],
                                   (1+h*alpha)*(ID+h*d*n))


def data():
    check_signed_effects()
    measured,older_width=.62,.07
    current=.750
    current_width=np.hypot(.009,.004)
    mismatch=.1
    extrema=[(current+k*mismatch)/(1+k*current*mismatch) for k in [-1,1]]
    helicities=[(photon,initial,final) for photon in [-1,1] for initial in [-.5,.5]
                for final in [-.5,.5] if photon+initial==final]
    assert helicities==[(-1,.5,-.5),(1,-.5,.5)]
    return {
        "old_carbon_polarimeter_N_useful":1156,
        "old_signed_alpha_and_width":[measured,older_width],
        "old_inferred_matched_hemisphere_proton_positive_helicity_and_width":[.81,.035],
        "BESIII_2019_positive_branch_matched_positive_helicity":(1+current)/2,
        "BESIII_2019_other_branch_matched_positive_helicity":(1-current)/2,
        "BESIII_2019_width_for_matched_positive_helicity":round(current_width/2,9),
        "old_vs_BESIII_positive_central_difference_over_independent_width":round(
            (current-measured)/np.hypot(older_width,current_width),8),
        "hypothetical_signed_helicity_asymmetry_range_for_acceptance_imbalance_0p1":
            np.round(extrema,8).tolist(),
        "collinear_allowed_gamma_target_final_spin_z":helicities,
        "ideal_forward_proton_hemisphere_probabilities_with_photon_plus":
            [(1+current/2)/2,(1-current/2)/2],
        "finite_cone_conditional_min_asymmetry_for_wrong_spin_at_most_0p1":
            round(current*(1-2*.1)/2,8),
        "CLAS_2007_alpha_input":.642,
        "collinear_beam_hemisphere_prediction_was_directly_measured":False,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    saved=(json.dumps(data(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if opt.check:
        if path.read_bytes()!=saved:
            raise SystemExit("Stored results differ")
    else:
        with path.open("xb") as f:
            f.write(saved)
    print(hashlib.sha256(saved).hexdigest()[:12])
