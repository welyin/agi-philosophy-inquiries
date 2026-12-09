"""Audit published populations without reading or processing images."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def angular_audit(row, expected):
    y = np.array(row["initial"])
    partner = np.array(row["partner"])
    angles = np.deg2rad(row["first_angle_deg"]+row["step_deg"]*np.arange(len(y)))
    train = np.arange(len(y)) % 2 == 0
    tests = {}
    for winding in (1,2):
        design = np.column_stack((np.ones(len(y)),np.cos(winding*angles),np.sin(winding*angles)))
        fit = np.linalg.lstsq(design[train],y[train],rcond=None)[0]
        all_fit = np.linalg.lstsq(design,y,rcond=None)[0]
        tests[str(winding)] = {"training_intercept_cosine_sine":fit.tolist(),
                               "test_rms":rms(y[~train]-design[~train]@fit),
                               "all_angle_harmonic_amplitude":float(np.hypot(*all_fit[1:]))}
    assert tests[str(expected)]["test_rms"] < tests[str(3-expected)]["test_rms"]
    theta = angles[1]-angles[0]
    measured = (y[0]-y[len(y)//2], y[0]-y[len(y)//4])
    sem = row["initial_sem"]
    return {"angle_bins":len(y),"test_bins":int(sum(~train)), "models":tests,
            "partner_plus_initial_range":[float(min(y+partner)),float(max(y+partner))],
            "first_minus_opposite_and_quarter":list(measured),
            "one_sem_sums_for_these_contrasts":[sem[0]+sem[len(y)//2],sem[0]+sem[len(y)//4]],
            "discrete_phase_blindness_check":float(abs(math.cos(expected*theta)-math.cos(-expected*theta)))}


def bloch_gap(q,cut,recoil,depth):
    """Plane-wave Hamiltonian in kHz for a scalar honeycomb lattice."""
    grid = [(i,j) for i in range(-cut,cut+1) for j in range(-cut,cut+1)]
    index = {pair:n for n,pair in enumerate(grid)}
    h = np.zeros((len(grid),len(grid)))
    for n,(i,j) in enumerate(grid):
        kx = q[0]-math.sqrt(3)*i+math.sqrt(3)*j/2
        ky = q[1]+1.5*j
        h[n,n] = recoil*(kx*kx+ky*ky)
        for di,dj in [(1,0),(0,1),(1,1)]:
            other = index.get((i+di,j+dj))
            if other is not None:
                h[n,other] = h[other,n] = depth/9
    e = np.linalg.eigvalsh(h)
    return float(e[1]-e[0])


def phase_audit(row,frequency,training_parity=0):
    y = np.array(row["initial"])
    sem = np.array(row["sem"])
    times = row["step_us"]*np.arange(len(y))
    phase = 2*math.pi*frequency*times/1000
    train = np.arange(len(y))%2 == training_parity
    best = None
    for tau in range(50,2001):
        damping = np.exp(-times/tau)
        design = np.column_stack((np.ones(len(y)),damping*np.cos(phase),damping*np.sin(phase)))
        fitted = np.linalg.lstsq(design[train],y[train],rcond=None)[0]
        predictions = design@fitted
        loss = rms(y[train]-predictions[train])
        if best is None or loss < best[0]:
            best = loss,tau,fitted.tolist(),predictions
    _,tau,fitted,predictions = best
    indices = [0,6,12]
    return {"fixed_frequency_kHz":frequency,"training_decay_us":tau,"training_coefficients":fitted,
            "test_rms_damped_coherent":rms(y[~train]-predictions[~train]),
            "test_rms_incoherent_stationary":rms(y[~train]-y[train].mean()),
            "example_times_us":times[indices].tolist(),"example_populations":y[indices].tolist(),
            "rise_and_fall":[float(y[6]-y[0]),float(y[6]-y[12])],
            "one_sem_sums":[float(sem[6]+sem[0]),float(sem[6]+sem[12])]}


def compute(data):
    c = data["calibration"]
    mass = c["mass_u"]*c["u_kg"]
    wavelength = c["lambda_nm"]*1e-9
    recoil = c["h_Js"]/(2*mass*wavelength**2)/1000
    gaps = [bloch_gap(c["hold_Q_laser_k"],cut,recoil,c["ramsey_depth_kHz"]) for cut in (3,4,5,6)]
    assert abs(gaps[-1]-gaps[-2]) < 1e-8
    assert abs(gaps[-1]-c["authors_calculated_Q_gap_kHz"]) < 0.005
    assert bloch_gap([0,1],6,recoil,c["ramsey_depth_kHz"]) < 1e-8
    scores = {k:angular_audit(data["ordered_spectra"][k],w)
              for k,w in [("linear",1),("quadratic",2)]}
    hold = phase_audit(data["phase_hold"],gaps[-1])
    reverse = phase_audit(data["phase_hold"],gaps[-1],1)
    hold["reverse_split_test_rms_damped_and_stationary"] = [
        reverse["test_rms_damped_coherent"],reverse["test_rms_incoherent_stationary"]]
    critical = [math.degrees(math.asin(abs(1-r))) if abs(1-r)<1 else None
                for r in data["optical_comparison"]["ratios_V_E"]]
    return {"angular":scores,"phase_hold":hold,"plane_wave_gaps_kHz_cutoffs_3_to_6":gaps,
            "recoil_frequency_kHz":recoil,
            "calculated_minus_observed_frequency_kHz":gaps[-1]-c["authors_fitted_kHz"],
            "opposite_final_lattice_velocity_difference_mm_s":
                2*c["main_dirac_endpoint_radius_in_K"]*1000*c["h_Js"]/(mass*wavelength),
            "photonic_internal_propagation_cutoffs_deg":critical}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),9) or 0.0
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = clean(compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    path = HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("3370 results differ")
        print("3370 OK")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
