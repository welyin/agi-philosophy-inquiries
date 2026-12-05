from pathlib import Path
import argparse
import cmath
import json
import math

import numpy as np


base=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding="utf8"))


def calculate():
    cfg=read(base/"inputs.json")
    row=read(base/cfg["spectral_fit"])["same_two_tensor_mixed_type_I_and_II"][cfg["case"]]
    rank=read(base/cfg["rank_probe"])
    m=np.array(rank["light_neutral_masses_eV"])
    _,sin2_2t13,s12sq,_=row["low_ratio_A13_solar_atmospheric"]
    s13sq=(1-math.sqrt(1-sin2_2t13))/2
    delta=np.deg2rad(row["low"]["delta_deg"])
    ue=np.array([math.sqrt((1-s12sq)*(1-s13sq)),
                 math.sqrt(s12sq*(1-s13sq)),math.sqrt(s13sq)*cmath.exp(-1j*delta)])
    target=rank["abs_ee_anomalous_mass_eV"]
    maximum=np.dot(abs(ue)**2,m)
    ratio=target/maximum
    assert 0<ratio<1
    anomalous=ratio*m*np.exp(-2j*np.angle(ue))
    d=m*np.sqrt(1-ratio**2)
    for j in range(3):
        # Left-handed two-point anomalous numerator uses conjugate mass entries.
        M=np.array([[anomalous[j].conjugate(),d[j]],[d[j],-anomalous[j]]])
        np.testing.assert_allclose(M.conj().T@M,np.eye(2)*m[j]**2,atol=5e-18)
    mee=abs(np.dot(ue**2,anomalous))
    np.testing.assert_allclose(mee,target,atol=1e-16)
    floor=rank["rank_lower_all_packets"]
    tomographic_loss=floor-min(rank["dirac_full_rank_gap_after_two_tomography_errors"])
    restored=floor*(1-ratio**2)-tomographic_loss
    assert restored>0
    perturb=cfg["operator_norm_mass_perturbation_eV"]
    # For sqrt(p^2 + H), H >=0, the Sylvester equation yields
    # ||delta sqrt|| <= ||delta H||/(2p), including noncommuting changes.
    dm32=m[-1]**2-m[0]**2
    p=1e9
    t17=cfg["flight_order_in_atmospheric_half_periods"]*np.pi*(np.hypot(p,m[-1])+np.hypot(p,m[0]))/dm32
    bound=t17*(2*m.max()*perturb+perturb**2)/(2*p)
    return dict(fit_case=cfg["case"],common_ee_mass_eV=mee,max_possible_ee_mass_eV=float(maximum),
                minimum_worst_majorana_fraction=float(ratio),dirac_transfer_probability_fraction=float(1-ratio**2),
                active_to_sterile_mass_entries_eV=d.tolist(),rank_gap_after_original_errors=float(restored),
                free_propagation_17_window_uncertainty_at_registered_perturbation=float(bound))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    d=calculate()
    p=base/"results.json"
    if args.check:
        old=read(p)
        assert old["fit_case"]==d["fit_case"]
        for k in d.keys()-{"fit_case"}:np.testing.assert_allclose(d[k],old[k],rtol=3e-12,atol=1e-16)
    else:p.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2830: joint six-Weyl matrix, exact normal poles, active-right transfer and ee kernel")
