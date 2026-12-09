"""Thermal force from oriented plaquette incidence and a finite free-energy difference."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"inputs.json").read_bytes())
N = C["cells_per_axis"]
F0 = C["f0_Hz"]
LAM = C["lambda"]
ELL = C["length_unit_m"]
STEP = C["symmetric_displacement_m"]/ELL
H = C["Planck_Js"]
KB = C["Boltzmann_J_per_K"]
TS = C["temperatures_K"]


def oriented_modes():
    # Each link/face is anchored at its starting cell, not its Fourier midpoint.
    modes = []
    for index in itertools.product(range(N),repeat=3):
        if not any(index):
            continue
        a,b,c = np.expm1(2j*np.pi*np.array(index)/N)
        curl = np.array([[0,-c,b],[c,0,-a],[-b,a,0]])
        v = abs(np.array([a,b,c]))**2
        assert np.linalg.norm(curl@np.array([a,b,c]))<1e-13
        modes.append((index,curl,v))
    return modes


def spectrum(curl,v,x,coeff):
    g = coeff[0]+coeff[1]*(v-1)+coeff[2]*(v-1)*(v-3)
    magnetic = 1+LAM*v*(1+x*g)**2
    values, vec = np.linalg.eigh(curl.conj().T@(magnetic[:,None]*curl))
    assert abs(values[0])<1e-12 and values[1]>.1
    freq = F0*np.sqrt(values[1:])
    return freq,vec[:,1:]


def thermal_trace(modes,x,coeff):
    energies = []
    for _,curl,v in modes:
        f,_ = spectrum(curl,v,x,coeff)
        energies.extend(H*f)
    energies = np.array(energies)
    free = [KB*T*np.sum(np.log(-np.expm1(-energies/(KB*T)))) for T in TS]
    heat = sum(energies*(1/np.expm1(energies/(KB*TS[1]))
                         -1/np.expm1(energies/(KB*TS[0]))))
    return free[1]-free[0],float(heat)


def stress(modes,coeff):
    total = 0.
    for _,curl,v in modes:
        f,vec = spectrum(curl,v,0.,coeff)
        flux = curl@vec
        g = coeff[0]+coeff[1]*(v-1)+coeff[2]*(v-1)*(v-3)
        stiffness_slope = (2*LAM*v*g)@(abs(flux)**2)
        n = 1/np.expm1(H*f/(KB*TS[1]))-1/np.expm1(H*f/(KB*TS[0]))
        total -= np.sum(H*n*F0**2*stiffness_slope/(2*f))/ELL
    return float(total)


def equal_time_force_variance(modes,coeff,temp):
    variance=0.
    for _,curl,v in modes:
        f,vec=spectrum(curl,v,0.,coeff)
        g=coeff[0]+coeff[1]*(v-1)+coeff[2]*(v-1)*(v-3)
        flux=curl@vec
        slope=flux.conj().T@((2*LAM*v*g)[:,None]*flux)
        covariance=F0/f*(1/np.expm1(H*f/(KB*temp))+.5)
        variance+=np.sum(abs(slope)**2*np.outer(covariance,covariance))
    return float(variance*(H*F0/ELL)**2/2)


def calibrate(modes,coeff):
    fdata, recovered, halfwidth = [],[],[]
    direction = np.array(C["face_electric_polarization"])
    for j in C["face_harmonics"]:
        index,curl,v = next(row for row in modes if row[0]==(j,j,0))
        measured = []
        for x in (-STEP,STEP):
            g = coeff[0]+coeff[1]*(v-1)+coeff[2]*(v-1)*(v-3)
            flux = curl@direction
            measured.append(F0*math.sqrt((1+LAM*v*(1+x*g)**2)@(abs(flux)**2)))
        fm,fp = measured
        denom = 4*STEP*F0**2*np.sum(v)*LAM*v[0]
        width = 2*C["frequency_halfwidth_Hz"]*(fp+fm)/denom
        recovered.append((fp-fm)*(fp+fm)/denom)
        halfwidth.append(width)
        fdata.append(measured)
    return np.array(recovered),np.array(halfwidth),fdata


def calculate():
    modes=oriented_modes()
    assert 2*len(modes)==2*(N**3-1)
    b = [stress(modes,np.eye(3)[j]) for j in range(3)]
    rows=[]
    for alpha,beta in C["candidate_alpha_beta"]:
        coeff=np.array([alpha,beta,0.])
        f,heat=thermal_trace(modes,0.,coeff)
        slopes=[]
        for d in (2.e-4,1.e-4):
            fm,_=thermal_trace(modes,-d,coeff)
            fp,_=thermal_trace(modes,d,coeff)
            slopes.append((fm-fp)/(2*d*ELL))
        extrap=(4*slopes[1]-slopes[0])/3
        true=stress(modes,coeff)
        assert abs(extrap-true)<2.e-24
        a, da, lines = calibrate(modes,coeff)
        reconstructed=(b[0]-b[1]/2)*a[0]+b[1]*a[1]/2
        width=abs(b[0]-b[1]/2)*da[0]+abs(b[1]/2)*da[1]
        assert abs(reconstructed-true)<1e-24
        _,_,other_lines=calibrate(modes,[alpha,beta,1.])
        assert np.allclose(other_lines,lines,rtol=0.,atol=5e-5)
        variances=[equal_time_force_variance(modes,coeff,temp) for temp in TS]
        sample_target=C["force_difference_halfwidth_N"]/2
        preparations=math.ceil(sum(variances)/(.05*sample_target**2))
        rows.append({"coefficients":coeff.tolist(),"force_from_free_energy_aN":extrap/1e-18,
                     "force_from_stress_aN":true/1e-18,"two_line_inferred_force_aN":reconstructed/1e-18,
                     "frequency_error_only_force_halfwidth_aN":width/1e-18,
                     "hot_minus_cold_fixed_position_energy_J":heat,
                     "frequencies_at_minus_plus_Hz":lines,
                     "rms_single_equal_time_force_cold_hot_aN":(np.sqrt(variances)/1e-18).tolist(),
                     "sufficient_independent_samples_per_temperature_for_0p5aN_95percent":preparations})
    assert abs(b[2])>5*C["force_difference_halfwidth_N"]
    return {"real_oscillators":2*len(modes),"basis_force_coefficients_aN":[v/1e-18 for v in b],
            "rows":rows,"added_positive_square_unit_gamma_force_shift_aN":b[2]/1e-18}


def compare(a,b,key=""):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k],k)
    elif isinstance(a,list) and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=5e-8 if key=="force_from_free_energy_aN" else 1e-10,
                                   atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,json.loads((HERE/"independent_results.json").read_bytes()))
        print("3692 thermal free energy, oriented curls and uncalibrated strain freedom verified")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
