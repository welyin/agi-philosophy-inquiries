"""Two preparation signs, a real first exchange, and the old partner across shells."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent


def calculate():
    prep=json.loads((HERE.parent/"../archive_2151_2197/2197/results.json").read_bytes())
    old=json.loads((HERE.parent/"../archive_2151_2197/2195/inputs.json").read_bytes())
    pa,pb=old["printed_preparation_rows"]["correlated_pi"][:2]
    x=prep["correlated_pi"]["least_each_side_probability_x"]
    weights=np.array([(1-pa)*pb,pa*(1-pb)])
    columns={sign:np.zeros((4,2)) for sign in (1,-1)}
    quarter=np.array([[0.,1.],[-1.,0.]])
    for j,w in enumerate(weights):
        for sign in (1,-1):
            retained=np.sqrt(1-x/w)
            moved=np.sqrt(x/w)
            if j==0:
                u=np.array([retained,-sign*moved])
            else:
                u=np.array([-moved,sign*retained])
            columns[sign][2*j:2*j+2,j]=quarter@u
    overlaps=np.diag(columns[1].T@columns[-1])
    local_p=1-np.abs(overlaps)
    p=float(min(local_p))
    filters={}
    for sign in (1,-1):
        good=columns[sign]
        other=columns[-sign]
        reciprocal=(good-other*overlaps)/(1-overlaps**2)
        k=np.sqrt(p)*good@reciprocal.T
        np.testing.assert_allclose(k@good,np.sqrt(p)*good,atol=1e-13)
        np.testing.assert_allclose(k@other,0.,atol=1e-13)
        filters[sign]=k
    residual=np.eye(4)-sum(k.T@k for k in filters.values())
    assert np.linalg.eigvalsh(residual).min()>-1e-12
    kept=weights*local_p
    partner_fidelity=float(np.sum(np.sqrt(kept/kept.sum()*weights/weights.sum()))**2)
    assert np.isclose(kept.sum(),4*x)
    return {"sign_overlap_per_energy_shell":np.round(overlaps,9).tolist(),
            "predeclared_single_excitation_rate":round(float(weights.sum()),9),
            "optimal_success_on_that_input_preserving_old_partner":round(p,9),
            "joint_success_per_original_ready_trial_after_prior_selection":round(float(weights.sum()*p),9),
            "optimal_per_original_trial_if_shell_weights_can_change":round(float(kept.sum()),9),
            "old_purification_fidelity_if_shells_individually_optimized":round(partner_fidelity,9),
            "unfiltered_four_component_partner_exact_program_rate":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    opts=cli.parse_args()
    data=calculate()
    if opts.check:
        assert data==json.loads((HERE/"independent_results.json").read_bytes())
        print("2198 verified full-shell partner-preserving heralded sign transfer and strict spectator obstruction")
    else:
        print(json.dumps(data,indent=2))
