"""Density-to-thermometry transfer versus coherent dipole transport."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def beta_u(n,s):
    # n is total density, s is total probability for a singly occupied site.
    return math.log(s*s/((n-s)*(2-n-s)))


def singles(n,betaU):
    lo,hi=0.,min(n,2-n)
    for _ in range(70):
        mid=(lo+hi)/2
        if beta_u(n,mid) < betaU:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def run():
    # Published apparatus values in Guardado-Sanchez et al., Eqs. (1),(5), Fig. 5.
    wavelength,dl=7.69,.03
    force,df=3.4,.1
    bulk=.6
    transfer=(2*math.pi/wavelength)/(force*bulk*(1-bulk/2))
    partial_error=transfer*math.hypot(dl/wavelength,df/force)
    ratio=19.33/11.46
    calibration={}
    for b in (-.4,0,.4):
        s=singles(bulk,b)
        assert abs(beta_u(bulk,s)-b)<1.e-12
        calibration[str(b)]=s
    assert abs(calibration["0"]-bulk*(1-bulk/2))<1e-12
    return {"original_experiment":"https://doi.org/10.1103/PhysRevX.10.011042",
            "density_wavelength_a":wavelength, "potential_drop_per_cell_over_hopping":force,
            "phase_shift_a":wavelength/4,"phase_shift_a_from_wavelength_se":dl/4,
            "predicted_amplitude_beta_times_hopping_per_total_density_at_n_0p6":transfer,
            "partial_se_only_from_lambda_and_force_independent":partial_error,
            "mean_inverse_temperature_fit_published":[-.002,.008],
            "mean_offset_in_published_se":.002/.008,
            "tau_ratio_diffusion_19p33_over_11p46":ratio**2,
            "tau_ratio_subdiffusion_19p33_over_11p46":ratio**4,
            "finite_lattice_fourth_difference_ratio_same_wavelengths":
                (math.sin(math.pi/11.46)/math.sin(math.pi/19.33))**4,
            "synthetic_atomic_thermometer_singles_at_n_0p6_for_betaU":calibration,
            "peak_points_digitized":False,"raw_record_refitted":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    result=run()
    path=HERE/"independent_results.json"
    if verify:
        if result!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("Stored values differ.")
        print("3067 density and thermometry transfer verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
