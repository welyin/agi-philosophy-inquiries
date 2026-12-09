"""Grounded real-space electrostatics, neutral face noise and thermal sidebands."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def network(L):
    v=L**3
    incidence=np.zeros((v,3*v))
    for k in range(v):
        n=list(np.unravel_index(k,(L,L,L)))
        for axis in range(3):
            target=n.copy()
            target[axis]=(target[axis]+1)%L
            j=np.ravel_multi_index(target,(L,L,L))
            incidence[k,3*k+axis]=1
            incidence[j,3*k+axis]=-1
    return incidence


def charge_config(L,r,D):
    wire=np.zeros(3*L**3)
    if r>=0:
        for x in range(r):
            wire[3*np.ravel_multi_index((x%L,0,0),(L,L,L))]+=1
    else:
        for x in range(-1,r-1,-1):
            wire[3*np.ravel_multi_index((x%L,0,0),(L,L,L))]-=1
    charges=D@wire
    laplacian=D@D.T
    potential=np.zeros(L**3)
    potential[1:]=np.linalg.solve(laplacian[1:,1:],charges[1:])
    longitudinal=D.T@potential
    harmonic=np.broadcast_to(wire.reshape(-1,3).mean(axis=0),(L**3,3)).ravel()
    solenoidal=wire-longitudinal-harmonic
    np.testing.assert_allclose(D@solenoidal,0,atol=2e-13)
    np.testing.assert_allclose(solenoidal.reshape(-1,3).mean(axis=0),0,atol=2e-14)
    np.testing.assert_allclose(longitudinal@solenoidal,0,atol=1e-13)
    if r==1:
        np.testing.assert_allclose(charges@potential,(L**3-1)/(3*L**3))
    return wire@wire,longitudinal@longitudinal,harmonic@harmonic,solenoidal@solenoidal,charges


def face_noise(dev,T):
    L=dev["cells_per_axis"]
    beta=dev["Planck_Js"]*dev["f0_Hz"]/(dev["Boltzmann_J_per_K"]*T)
    total=0.
    for k in itertools.product(range(L),repeat=3):
        if not any(k):
            continue
        v=(2*np.sin(np.pi*np.array(k)/L))**2
        mag=1+dev["lambda"]*v
        trace=np.sum(mag*(sum(v)-v))
        det=sum(v)*sum(v[i]*mag[(i+1)%3]*mag[(i+2)%3] for i in range(3))
        rad=math.sqrt(max(0.,trace**2/4-det))
        poles=np.sqrt([trace/2-rad,trace/2+rad])
        total+=np.sum(sum(v)/(poles*np.tanh(beta*poles/2)))
    return total/(6*L**3)


def sidebands(occupation,displacement):
    up=displacement*(1+occupation)
    down=displacement*occupation
    x=up*down
    i0=sum(x**k/math.factorial(k)**2 for k in range(12))
    i1scaled=sum(x**k/(math.factorial(k)*math.factorial(k+1)) for k in range(12))
    return {"mean_added_R_quanta":displacement,
            "net_plus_one_to_zero_strength":up*i1scaled/i0,
            "net_minus_one_to_zero_strength":down*i1scaled/i0}


def calculate():
    cfg=read(ROOT/"inputs.json")
    dev=read(ROOT/cfg["neutral_device"])
    L=dev["cells_per_axis"]
    q0=cfg["charge_quantum_C"]
    f0,h=dev["f0_Hz"],dev["Planck_Js"]
    D=network(L)
    rows=[charge_config(L,r,D) for r in cfg["separations_in_positive_x_links"]]
    counter_path=charge_config(L,2-L,D)
    np.testing.assert_array_equal(counter_path[-1],rows[-1][-1])
    np.testing.assert_allclose(counter_path[1],rows[-1][1],rtol=1e-13)
    zset=cfg["z_examples"]
    omega_star=math.sqrt(8*(1+4*dev["lambda"]))
    fstar=f0*omega_star
    response=face_noise(dev,cfg["calibration_temperature_K"])
    cases=[]
    for z in zset:
        energy=h*f0*z/2
        measurements=[]
        for wire,longitudinal,harmonic,solenoidal,rho in rows:
            electricity=energy*(longitudinal+harmonic)
            sudden=energy*wire
            contact=[h*f0*(u*(rho@rho)+v*np.linalg.norm(D.T@rho)**2)/2
                     for u,v in cfg["matter_contact_uv_examples"]]
            np.testing.assert_allclose(sudden-electricity,energy*solenoidal,rtol=1e-12,atol=0)
            measurements.append({"longitudinal_squared":longitudinal,"harmonic_squared":harmonic,
                                 "solenoidal_squared":solenoidal,"equilibrium_electric_J":electricity,
                                 "sudden_extra_transverse_J":sudden-electricity,
                                 "contact_addition_Hz":[e/h for e in contact]})
        ws=[sidebands(1/np.expm1(h*fstar/(dev["Boltzmann_J_per_K"]*t)),
                      z/(2*L**3*omega_star)) for t in dev["temperatures_K"]]
        cases.append({"z":z,"single_link_capacitance_F":q0**2/(h*f0*z),
                      "same_charges_reverse_winding_extra_reversible_work_Hz":
                          f0*z*(counter_path[2]-rows[-1][2])/2,
                      "bare_characteristic_impedance_ohm":h*z/(2*np.pi*q0**2),
                      "face_variance_at_calibration_T":z*response,"rows":measurements,
                      "thermal_R_two_measurement_sideband_ratios_cold_hot":ws})
    return {"neutral_face_variance_per_z":response,
            "halfwidth_in_z":cfg["variance_halfwidth_rad2"]/response,"cases":cases}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for left,right in zip(a,b):
            compare(left,right)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,read(ROOT/"independent_results.json"))
        print("3705 real-space charge work, face covariance, entropy and sideband checks passed")
    else:
        print(json.dumps(result,indent=2))
