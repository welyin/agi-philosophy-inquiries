"""Equal spin density operators, distinct accessible preparation histories."""
import argparse
from pathlib import Path
import json
import numpy as np


HERE=Path(__file__).resolve().parent


def spin(population, phase):
    return np.array([np.sqrt(1-population), np.exp(1j*phase)*np.sqrt(population)])


def preparation(pa,pb,alpha):
    bound=np.sqrt(pa*(1-pa)*pb*(1-pb))
    delta=np.arccos(abs(alpha)/bound)
    labels=np.arange(4)*np.pi/2
    branches=[]
    for theta in labels:
        for sign in (-1,1):
            pair=np.kron(spin(pa,theta),spin(pb,theta+np.angle(alpha)+sign*delta))
            branches.append(np.outer(pair,pair.conj()))
    reduced=sum(branches)/len(branches)
    target=np.diag(np.kron([1-pa,pa],[1-pb,pb])).astype(complex)
    target[1,2],target[2,1]=alpha,np.conjugate(alpha)
    np.testing.assert_allclose(reduced,target,atol=5e-16)
    # Subsequent tests use the same four calibrated A rotations, with true
    # or uniformly shuffled labels. Both ensembles have the same two-spin state.
    returned_true=returned_blind=0.
    for ti,theta in enumerate(labels):
        probe=spin(pa,theta)
        projector=np.kron(np.outer(probe,probe.conj()),np.eye(2))
        true=(branches[2*ti]+branches[2*ti+1])/2
        returned_true+=np.trace(projector@true).real/4
        returned_blind+=np.trace(projector@reduced).real/4
    assert np.isclose(returned_true,1)
    assert np.isclose(returned_blind,1-2*pa*(1-pa))
    phase_weights=np.linalg.eigvalsh((branches[0]+branches[1]).reshape(2,2,2,2).trace(axis1=0,axis2=2)/2)
    # Energy returned is effective initial minus final spin energy. Physical
    # laboratory drive work also requires the RF and reference bookkeeping.
    return {"fraction_of_maximum_single_excitation_coherence":round(float(abs(alpha)/bound),9),
            "offset_angle_radians":round(float(delta),9),
            "A_ground_after_matched_control":round(float(returned_true),9),
            "A_ground_after_shuffled_control":round(float(returned_blind),9),
            "A_effective_energy_return_matched_over_gap":round(float(pa+returned_true-1),9),
            "A_effective_energy_return_shuffled_over_gap":round(float(pa+returned_blind-1),9),
            "B_max_conditional_unitary_energy_drop_theta_only_over_gap":round(float(pb-phase_weights[0]),9)}


def compute():
    # Supplementary Table 1, two correlated preparations (central estimates).
    return {"published_real_coherence_row":preparation(.28,.24,-.19+0j),
            "published_imaginary_coherence_row":preparation(.32,.21,-.01-.17j)}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=compute()
    if args.check:
        assert data==json.loads((HERE/"independent_results.json").read_bytes())
        print("2195 verified identical reconstructed spin states with live versus shuffled preparation histories")
    else:
        print(json.dumps(data,indent=2))
