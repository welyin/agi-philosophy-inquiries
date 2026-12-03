"""Round 2414: physical momentum/angle records with identical scalar and angular margins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-13)


def one_cell(harmonics):
    energies=(.5,1.5)
    angle=np.arange(8)*math.pi/4
    dirs=np.array([[math.sqrt(2/3)*math.cos(a), math.sqrt(2/3)*math.sin(a), s/math.sqrt(3)]
                   for s in (-1,1) for a in angle])
    cos2=np.tile(np.round(np.cos(2*angle)),2)
    probs=[]
    stress=np.zeros((4,4))
    first=np.zeros(3)
    number_ang=np.zeros(len(dirs))
    aggregate_v=[]
    counts=[]
    weighted=[]
    entropy_flux=np.zeros(3)
    for E,v,g in zip(energies,harmonics,(1,3)):
        angular=(1+2*v*cos2)/16
        assert min(angular)>0
        close(np.dot(angular,cos2),v)
        number_ang += angular/2
        count=48000*angular
        np.testing.assert_allclose(count,np.rint(count),rtol=0,atol=1e-9)
        counts.append(np.rint(count).astype(int))
        # conditional probability 1/g for each unresolved equal-energy mode.
        for _ in range(g):
            probs.extend(angular/(2*g))
        entropy_flux += np.einsum("i,ij->j", -angular*np.log(angular/(2*g))/2, dirs)
        four=np.column_stack([np.ones(len(dirs)),dirs])
        stress+=E/2*np.einsum("i,ij,ik->jk", angular, four, four)
        first+=angular@dirs/2
        aggregate_v.append(v/2)
        weighted.append(E*v/2)
    close(sum(probs),1)
    close(first,0)
    close(stress[0,1:],0)
    close(entropy_flux,0)
    close(np.trace(stress[1:,1:]),stress[0,0])
    close(stress[1,1],(1+sum(weighted))/3)
    entropy=-float(np.dot(probs,np.log(probs)))
    diag_null=[stress[0,0]-2*stress[0,j]+stress[j,j] for j in (1,2,3)]
    return (number_ang, np.sum(counts,axis=0), entropy, sum(weighted), diag_null)


def run():
    # Models use equal shell populations; the two within-shell angular laws are interchanged.
    ar=one_cell((.007,.167))
    br=one_cell((.167,.007))
    close(ar[0],br[0])
    close(ar[1],br[1])
    close(ar[2],br[2])
    close(ar[4][0]-br[4][0],.08/3)
    v=.087
    return {
        "material": {"energies": [.5,1.5], "equal_energy_degeneracies": [1,3],
                     "counts_per_shell_for_paired_list":48000,
                     "matched_beta_for_isotropic_population":round(math.log(3),12),
                     "shell_v2_values_A": [.007,.167],"shell_v2_values_B":[.167,.007]},
        "fixed_charge_neutral_particles_or_equal_opposite_charges":True,
        "entropy_per_particle_same_nats":round(ar[2],12),
        "common_total_ang_counts_for_16_directions":ar[1].tolist(),
        "energy_weighted_v2_A_B":[round(ar[3],12),round(br[3],12)],
        "Tkk_over_energy_x_y_z_A_B":[[round(t,12) for t in ar[4]], [round(t,12) for t in br[4]]],
        "published_ALICE_40_50_percent_v2_four_and_stat_syst":[v,.002,.003],
        "corresponding_cumulant_central":round(-v**4,12),
        "separate_first_order_stat_and_syst_error_of_cumulant":[round(4*v**3*e,12) for e in (.002,.003)],
        "illustrative_iid_event_model_integrated_v2_four":v,
        "conditional_Pxx_and_Tkk_shift_in_units_energy":round(.08/3,12)
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=payload:
            raise SystemExit("independent results differ")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2414 independent",hashlib.sha256(payload).hexdigest()[:12])

