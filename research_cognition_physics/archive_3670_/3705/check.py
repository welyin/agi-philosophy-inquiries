"""Unit pair, Wilson line displacements and reversible charging of a finite network."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


P = read("inputs.json")
DEV = read(P["neutral_device"])
L = DEV["cells_per_axis"]
V = L**3
F0, H, KB = DEV["f0_Hz"],DEV["Planck_Js"],DEV["Boltzmann_J_per_K"]
LAM = DEV["lambda"]
TEMPS = [0.,*DEV["temperatures_K"]]


def neutral_fields():
    flux = np.zeros(len(TEMPS))
    transverse = 0.
    for m in itertools.product(range(L),repeat=3):
        if not any(m):
            continue
        d = 2*np.sin(np.pi*np.array(m)/L)
        curl = np.cross(d,np.eye(3)).T
        val,vec = np.linalg.eigh(curl.T @ np.diag(1+LAM*d*d) @ curl)
        transverse += np.sum(abs(vec[0,1:])**2)/V
        for j in (1,2):
            freq_ratio = math.sqrt(val[j])
            face_component = abs((curl @ vec[:,j])[2])**2
            thermal = np.array([1 if t==0 else
                1+2/math.expm1(H*F0*freq_ratio/(KB*t)) for t in TEMPS])
            flux += face_component*thermal/(2*V*freq_ratio)
    return flux,transverse


def path_components(r):
    rho = np.zeros((L,L,L))
    rho[0,0,0] = 1
    rho[r%L,0,0] = -1
    q = np.fft.fftn(rho)
    k = np.indices(rho.shape)
    lap = np.sum((2*np.sin(np.pi*k/L))**2,axis=0)
    used = lap > .001
    longitudinal = float(np.sum(abs(q[used])**2/lap[used])/V)
    harmonic = r*r/V
    charge_gradient = sum(np.sum((np.roll(rho,-1,axis)-rho)**2) for axis in range(3))/2
    return {"longitudinal_norm_squared":longitudinal, "harmonic_norm_squared":harmonic,
            "transverse_norm_squared":abs(r)-longitudinal-harmonic,
            "half_island_gradient_norm_squared":float(charge_gradient)}


def calculate():
    device_flux,w = neutral_fields()
    positive = P["separations_in_positive_x_links"]
    reverse = P["supplementary_path_to_endpoint_2"]
    paths = {str(r):path_components(r) for r in [*positive,reverse]}
    full = np.array([paths[str(r)]["longitudinal_norm_squared"]+
                     paths[str(r)]["harmonic_norm_squared"] for r in [*positive,reverse]])
    np.testing.assert_allclose(w,paths["1"]["transverse_norm_squared"],atol=1e-13)
    np.testing.assert_allclose(paths["1"]["longitudinal_norm_squared"],(V-1)/(3*V))
    np.testing.assert_allclose(full[2]-full[1],12/V,rtol=1e-13)
    kstar = math.sqrt(8*(1+4*LAM))
    rows = []
    calibration_index = TEMPS.index(P["calibration_temperature_K"])
    for z in P["z_examples"]:
        dz = P["variance_halfwidth_rad2"]/device_flux[calibration_index]
        capacitance = P["charge_quantum_C"]**2/(H*F0*z)
        inductance = 1/((2*math.pi*F0)**2*capacitance)
        charge_work = z*F0*full/2
        apart = (full[1]-full[0])*F0/2
        named_increment = z/(2*V*kstar)
        other_work = []
        for u,v in P["matter_contact_uv_examples"]:
            contact = np.array([u+v*paths[str(r)]["half_island_gradient_norm_squared"]
                                for r in [*positive,reverse]])
            complete = charge_work+F0*contact
            other_work.append({"u_v":[u,v], "W1_W2_Wminus4_over_h_MHz":(complete/1e6).tolist(),
                               "W2_minus_W1_over_h_MHz":(complete[1]-complete[0])/1e6})
        np.testing.assert_allclose(other_work[0]["W1_W2_Wminus4_over_h_MHz"][0],
                                   other_work[1]["W1_W2_Wminus4_over_h_MHz"][0])
        np.testing.assert_allclose(other_work[1]["W2_minus_W1_over_h_MHz"]
                                   - other_work[0]["W2_minus_W1_over_h_MHz"],-100)
        frac = 1/(2*V*kstar)
        fw = P["work_readout_halfwidth_Hz"]
        rw = P["single_mode_ratio_absolute_halfwidth"]
        rows.append({"z":z,"C_link_F":capacitance,"L_face_H":inductance,
                     "impedance_ohm":math.sqrt(inductance/capacitance),
                     "face_variance_at_0_cold_hot_rad2":(device_flux*z).tolist(),
                     "z_interval_from_cold_flux":[z-dz,z+dz],
                     "reversible_pure_gauge_W1_W2_Wminus4_over_h_MHz":(charge_work/1e6).tolist(),
                     "pure_gauge_W2_minus_W1_read_interval_MHz":
                         [((z-dz)*apart-fw)/1e6,((z+dz)*apart+fw)/1e6],
                     "Wminus4_minus_W2_over_h_MHz":(charge_work[2]-charge_work[1])/1e6,
                     "winding_net_read_interval_MHz":
                         [((z-dz)*F0/36-fw)/1e6,((z+dz)*F0/36+fw)/1e6],
                     "named_mode_single_hop_mean_increment_and_vacuum_ratio":named_increment,
                     "named_mode_ratio_read_interval":[(z-dz)*frac-rw,(z+dz)*frac+rw],
                     "sudden_one_link_extra_transverse_heat_to_bath_J":H*F0*z*w/2,
                     "sudden_one_link_total_field_work_J":H*F0*z/2,
                     "contact_models":other_work})
    for key in ("pure_gauge_W2_minus_W1_read_interval_MHz","winding_net_read_interval_MHz",
                "named_mode_ratio_read_interval"):
        assert rows[0][key][1] < rows[1][key][0]
    return {"hbar_Js":H/(2*math.pi),"temperatures_K":TEMPS,"nodes":V,
            "face_variance_per_z":device_flux.tolist(),"path_components":paths,"rows":rows}


def verify(actual,saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for k in actual:
            verify(actual[k],saved[k])
    elif isinstance(actual,list):
        assert len(actual)==len(saved)
        for x,y in zip(actual,saved):
            verify(x,y)
    else:
        np.testing.assert_allclose(actual,saved,rtol=1e-11,atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=calculate()
    if args.check:
        verify(data,read("results.json"))
        print("3705 absolute flux, static pair, toron, thermal impulse and contact freedom verified")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
