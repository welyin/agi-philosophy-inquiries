"""Actual local leaf measurements, energy transfer, and motional readout on one shell."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
EYE2 = np.eye(2)


def close(left, right):
    np.testing.assert_allclose(left, right, atol=2e-10, rtol=0)


def projector(v):
    return np.outer(v, v.conj())


def source_ports():
    code = runpy.run_path(str(STAGE/"2052/check.py"))["CODE"]
    p = (np.eye(4)[2] + np.eye(4)[1]) / math.sqrt(2)
    m = (np.eye(4)[2] - np.eye(4)[1]) / math.sqrt(2)
    xx = np.outer(p, m) + np.outer(m, p)
    yy = -1j*np.outer(p, m) + 1j*np.outer(m, p)
    charge = np.diag([0., 1., 1., 2.])
    close(xx@charge, charge@xx)
    close(yy@charge, charge@yy)
    operators = []
    calibration_signs = []
    for first, second, active in (([0, 1], [2, 3], 1), ([0, 2], [1, 3], 0)):
        arranged = code.reshape((2,)*4+(3,)).transpose(first+second+[4]).reshape(16, 3)
        left = arranged.conj().T@np.kron(xx, np.eye(4))@arranged
        right = arranged.conj().T@np.kron(np.eye(4), yy)@arranged
        close(left, 0)
        close(right, 0)
        joint = arranged.conj().T@np.kron(xx, yy)@arranged
        # Orient the named right head relative to the independently prepared two-leaf phase.
        expected = np.zeros((3,3), complex)
        expected[active,2] = -1j
        expected[2,active] = 1j
        sign = int(round(np.vdot(expected, joint).real/2))
        assert abs(sign) == 1
        close(sign*joint, expected)
        operators.append(sign*joint)
        calibration_signs.append(sign)
    return operators, calibration_signs


def receiver():
    contact = runpy.run_path(str(STAGE/"../archive_1818_1854/1823/check.py"))
    spin = runpy.run_path(str(STAGE/"../archive_1818_1854/1823"/contact["INPUTS"]["previous_boundary_code"]))
    pair = contact["embed_pairs"](spin)
    w = pair[1,4]
    nr = np.diag([0,0,1,1,1,1,1])
    swap = np.eye(5)-2*pair[1,3]@pair[1,3].conj().T
    geom = runpy.run_path(str(STAGE/"../archive_1818_1854/1853/check.py"))
    m2, _, _, _, _, dark, *_ = geom["physical_basis"]()
    bright = np.zeros((7, 7), complex)
    bright[2:,2:] = swap@(np.eye(5)-dark)@swap.conj().T
    transform = np.eye(7)
    transform[2:,2:] = swap.real
    close(transform[2:,2:], swap)
    rotate = np.kron(transform, EYE2)
    U = rotate@contact["contact"](w, math.pi/2)
    source = np.diag([.5,.5,0,0,0,0,0])
    cfg = runpy.run_path(str(STAGE/"2046/check.py"))
    xl, xr = cfg["CFG"]["meter_strains"]
    energy = lambda strain: 2*math.sqrt(m2+(1+strain)**-2)
    d0, dl, dr = map(energy, (0, xl, xr))
    drop = dl-dr
    omega = 2*drop/math.sqrt(3)
    flat = 4*math.sin(math.pi*math.sqrt(7)/4)**2/7
    right_rates = np.zeros((2,2))
    balance_residual = 0.0
    for e in range(2):
        material = U@np.kron(source,projector(EYE2[e]))@U.conj().T
        material = material.reshape(7,2,7,2)
        close(material[:,1,:,1],0)
        shell = np.trace(material,axis1=1,axis2=3)
        close(np.trace(shell@nr),e)
        close(np.trace(shell@bright),e)
        for wbit in range(2):
            tilt = drop*(1-wbit)
            hopping = -omega*np.kron(np.eye(7),cfg["X"])/2
            energy_axis = np.kron(tilt*np.eye(7)-drop*bright, cfg["RIGHT"])
            evolution = cfg["evolution"](hopping+energy_axis, math.pi/omega)
            final = evolution@np.kron(shell,projector(EYE2[e]))@evolution.conj().T
            right = np.trace(final@np.kron(np.eye(7),cfg["RIGHT"])).real
            close(np.trace(final@np.kron(nr,cfg["RIGHT"])), e*right)
            close(right, flat*(1-e)+(1-flat)*wbit)
            right_rates[e,wbit] = right
            # Clamp movement, tilt on, release/hopping off, then tilt removed.
            paid_work = e*(dr-d0)+tilt*e-np.trace(final@hopping).real-tilt*right
            shell_energy_change = e*(dl-d0-drop*right)
            balance_residual = max(balance_residual, abs(paid_work-shell_energy_change))
            close(paid_work, shell_energy_change)
    return flat, drop, right_rates, balance_residual


def observe(correlation, rates):
    result = np.zeros((2,2))
    for energy in range(2):
        for w in range(2):
            chance = (1+(2*energy-1)*(1-2*w)*correlation)/4
            right = rates[energy,w]
            result[energy,0] += chance*(1-right)
            result[energy,1] += chance*right
    close(result.sum(axis=0),[.5,.5])
    close(result.sum(axis=1),[.5,.5])
    return result


def clean(data):
    if isinstance(data, dict):
        return {key: clean(value) for key,value in data.items()}
    if isinstance(data, list):
        return [clean(value) for value in data]
    if isinstance(data,float):
        return round(data,10)
    return data


def calculate():
    ops, signs = source_ports()
    flat, drop, rates, residual = receiver()
    basis = np.eye(3)
    original = runpy.run_path(str(STAGE/"2052/check.py"))
    code = original["CODE"]
    def phase(i, sign):
        # Before dispatch, (24) takes A to C and (34) takes B to C.
        swap = original["swap_matrix"](i+1,3)
        actual = ((np.eye(16)+sign*1j*swap)/math.sqrt(2))@code[:,i]
        expected = (basis[i]+sign*1j*basis[2])/math.sqrt(2)
        close(actual, code@expected)
        return projector(expected)
    preparations = {f"training_{sign:+d}": (phase(0,sign)+phase(1,sign))/2 for sign in (-1,1)}
    preparations["blind_B_iC"] = phase(1,1)
    gap, vec = np.linalg.eigh(ops[0]-ops[1])
    close(gap, [-math.sqrt(2),0,math.sqrt(2)])
    preparations["extremal_all_input_if_preparable"] = projector(vec[:,-1])
    results = {}
    for name, state in preparations.items():
        correlations = [np.trace(state@op).real for op in ops]
        tables = [observe(v,rates) for v in correlations]
        full_click = [t[1,1] for t in tables]
        for t,v in zip(tables,correlations):
            close(t[1,1],(1-flat)*(1-v)/4)
        if name.startswith("training"):
            close(tables[0],tables[1])
        results[name] = {"two_cut_correlations": correlations, "energy_and_right_by_cut": full_click,
                         "first_minus_second": full_click[0]-full_click[1]}
    close(results["blind_B_iC"]["two_cut_correlations"],[1,0])
    difference = (1-flat)/4
    return clean({"anonymous_receiver_position_right":.5,"paid_fraction":.5,
                  "flat_position_rate":flat,"spectral_drop_E0":drop,"right_rates_energy_rows_w_columns":rates.tolist(),
                  "physical_Y_axis_signs_at_cut_12_then_13":signs,
                  "two_variable_calibration_and_holdout":results,"absolute_blind_difference":difference,
                  "maximum_over_density_operators":difference*math.sqrt(2),
                  "blind_difference_terminal_shell_energy_over_E0":drop*difference,
                  "max_energy_balance_residual":residual,"per_cut_error_strict_threshold":difference/2})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    payload = (json.dumps(calculate(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if ap.parse_args().check:
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    print("2054 independent verified",hashlib.sha256(payload).hexdigest()[:12])
