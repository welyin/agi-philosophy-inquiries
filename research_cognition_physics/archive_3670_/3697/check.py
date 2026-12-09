"""Local electric and plaquette controls, independent loop spectrum and pulse counts."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


CFG = load("inputs.json")
DEV = load(CFG["device"])
OLD = load(CFG["channels"])
EDGES = CFG["edge_order"]
AXES = CFG["rail_axes_in_R_A_B_order"]


def curl(field, adjoint=False):
    out = np.zeros_like(field)
    for a in range(3):
        b, c = (a+1) % 3, (a+2) % 3
        if adjoint:
            out[...,c] += np.roll(field[...,a],1,b)-field[...,a]
            out[...,b] -= np.roll(field[...,a],1,c)-field[...,a]
        else:
            out[...,a] = (np.roll(field[...,c],-1,b)-field[...,c]
                          -np.roll(field[...,b],-1,c)+field[...,b])
    return out


def physical_link_check():
    size = DEV["cells_per_axis"]
    coords = np.indices((size, size, size))
    fields, signs = [], []
    for a in AXES:
        sign = (-1.)**(np.sum(coords,axis=0)-coords[a])
        field = np.zeros((size,size,size,3))
        field[...,a] = sign/size**1.5
        signs.append(sign)
        fields.append(field)
    largest = 0.
    for (i,j), s in itertools.product(EDGES,(-1,1)):
        a,b = AXES[i], AXES[j]
        c = 3-a-b
        pattern = s*signs[i]*signs[j]
        ideal = edge_matrix(i,j,s)
        for rail, field in enumerate(fields):
            electric = np.zeros_like(field)
            electric[...,a] = field[...,a]-pattern*field[...,b]
            electric[...,b] = field[...,b]-pattern*field[...,a]
            magnetic = np.zeros_like(field)
            magnetic[...,c] = (1+pattern)*curl(field)[...,c]/4
            target = np.einsum("i,i...->...",ideal[:,rail],fields)
            for actual in (electric,curl(magnetic,adjoint=True)):
                largest = max(largest, float(np.linalg.norm(actual-target)))
    assert largest < 3e-15
    return largest


def edge_matrix(i,j,s):
    diff = np.zeros(3)
    diff[i], diff[j] = 1.,-s
    return np.outer(diff,diff)


def unitary(matrix, angle):
    eig, vec = np.linalg.eigh(matrix)
    return (vec*np.exp(-1j*angle*eig)) @ vec.conj().T


def pulse(signs, angles):
    op = np.eye(3,dtype=complex)
    for (i,j),s,theta in zip(EDGES,signs,angles):
        op = unitary(edge_matrix(i,j,s),theta) @ op
    return op


def spectrum(matrix):
    eig, vec = np.linalg.eigh(matrix)
    peaks = np.unique(np.round(eig,10))
    return {str(int(e)):float(sum(abs(vec[0,np.isclose(eig,e)])**2)) for e in peaks}


def calculate():
    closure = physical_link_check()
    nu = CFG["link_frequency_Hz"]
    angles = np.pi*np.array(CFG["angles_pi_units"])
    durations = angles/(2*np.pi*nu)
    lifetime = OLD["common_population_lifetime_s"]
    stage_survival = np.exp(-durations/lifetime)
    survival = float(np.prod(stage_survival))
    counts, rings = [], []
    for signs in CFG["closed_loop_sign_examples"]:
        h = sum(edge_matrix(i,j,s) for (i,j),s in zip(EDGES,signs))
        rings.append(h)
        op = pulse(signs,angles)
        probabilities = abs(op[:,0])**2
        # Old thermal B is at A when the two receiving ports are counted.
        np.testing.assert_allclose(abs(op[:,2])**2,[0,1,0],atol=1e-14)
        chi = int(np.prod(signs))
        np.testing.assert_allclose(probabilities,[(1-chi)/2,0,(1+chi)/2],atol=1e-14)
        peaks = spectrum(h)
        counts.append({"chi":chi,
                       "R_peak_shift_MHz_and_residue":[[int(k)*nu/1e6,v] for k,v in peaks.items()],
                       "B_minus_R_all_starts": chi*survival})
    # The static return/transfer probabilities on the regular triangle are blind to chi.
    for t in (.18,.73,1.51,2.01):
        np.testing.assert_allclose(abs(unitary(rings[0],t))**2,
                                   abs(unitary(rings[1],t))**2,atol=1e-14)
    dynamic = [[1,1,1],[-1,-1,1],[1,1,1]]
    assert all(np.prod(s)==1 for s in dynamic)
    dynamic_op = pulse([s[j] for j,s in enumerate(dynamic)],angles)
    np.testing.assert_allclose(abs(dynamic_op[:,0])**2,[1,0,0],atol=1e-14)
    amplitudes = []
    for signs in ([1,1,1],[1,-1,-1]):
        amplitudes.append(pulse(signs,angles)[2,0].real)
    assert abs(sum(amplitudes))<1e-14 and abs(amplitudes[0])>0.999
    frequency = DEV["f0_Hz"]*math.sqrt(8*(1+4*DEV["lambda"]))
    hplanck = DEV["Planck_Js"]
    area = CFG["allowed_relative_pulse_area_error"]
    delta = float(sum(2*np.sin(area*angles)))
    errors = []
    for temp in DEV["temperatures_K"]:
        n = 1/math.expm1(hplanck*frequency/(DEV["Boltzmann_J_per_K"]*temp))
        error = 2*(1+n)*delta+CFG["all_start_readout_halfwidth"]
        lower = survival-error
        # Move common attenuation through the passive analyser. Number loss from
        # higher occupations can increase p11 relative to the preanalysis check.
        changed = (1+n)*(1-stage_survival[-1])
        sep = (2*math.sqrt(CFG["resolved_preanalysis_p11_upper"]+changed)
               +math.sin(2*area*angles[-1])+CFG["all_start_readout_halfwidth"])
        assert lower > sep
        errors.append({"T_K":temp, "mean_thermal_B":n, "total_signed_count_halfwidth":error,
                       "minimum_predicted_absolute_count":lower,
                       "separable_count_ceiling_with_analysis_and_read_errors":sep})
    p1,p2,p3 = stage_survival
    work = hplanck*nu*((1-p1)+p1*(1-p2)/2+p1*p2*(1-p3))
    return {"real_space_control_verified_for_3_rails_3_edges_2_signs":closure<3e-15,
            "common_carrier_Hz":frequency,"stage_duration_ns":(durations*1e9).tolist(),
            "survival_at_analysis":survival,"static_and_sequential":counts,
            "time_dependent_chi_plus_during_all_three_configurations":-survival,
            "same_loop_external_rail_transfer_real_amplitudes":amplitudes,
            "pulse_single_particle_norm_error_bound":delta,"thermal_error_bounds":errors,
            "net_control_work_signal_minus_blank_J":work,
            "cold_loss_gain_signal_minus_blank_J":(1-survival)*hplanck*frequency+work}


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
        np.testing.assert_allclose(actual,saved,atol=1e-14 if isinstance(actual,bool) else 0,rtol=1e-10)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = calculate()
    if args.check:
        verify(data,load("results.json"))
        print("3697 cell-local electric and magnetic gates, ring residues and all-start counts verified")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
