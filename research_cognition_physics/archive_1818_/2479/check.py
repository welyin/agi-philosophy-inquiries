"""Finite physical source and its paid energy-ladder extension. Units hbar=g=1."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
LEFT = np.diag([1., 0.])
Z = np.diag([1., -1.])
BASIS = np.array([[1., 1.], [1., -1.]]) / math.sqrt(2)


def unitary(h, time):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * time * e)) @ v.conj().T


def num(z):
    return float(z.real)


def pair(z):
    return [num(z), float(z.imag)]


def run_source(g, d, time, shift=0.):
    dark = unitary(g * X, time)
    bright = unitary(g * X + d * LEFT + shift * I, time)
    echo = dark.conj().T @ bright
    rows = []
    for j in range(2):
        z = I[:,j]
        dest = bright @ z
        response = np.vdot(dark @ z, dest)
        transition = abs(dest[1-j])**2
        source_energy = g * num(np.vdot(dest, X @ dest))
        work = d * (LEFT[j,j] - abs(dest[0])**2)
        assert abs(work - source_energy) < 1e-12
        rows.append({"source_initial": ["left","right"][j], "source_flip": transition,
                     "forced_bright_source_energy_gain": source_energy,
                     "balanced_root_mean_source_energy_gain": source_energy / 2,
                     "partner_echo": pair(response), "best_Bell": (1 + abs(response)) / 2})
    return dark, bright, echo, rows


def lift(unitary_energy_basis, size):
    # Energy = +g/-g for the source and 2gj for jth bank. Edge sectors are unused.
    gate = np.eye(2 * size, dtype=complex)
    for j in range(size - 1):
        sector = [j, size + j + 1]
        gate[np.ix_(sector,sector)] = unitary_energy_basis
    np.testing.assert_allclose(gate.conj().T @ gate, np.eye(2*size), atol=3e-14)
    return gate


def paid(g, d, time, support):
    dark, bright, echo, _ = run_source(g, d, time)
    size = support + 2
    bank = np.zeros(size)
    bank[1:support+1] = 1 / math.sqrt(support)
    ud, ub = [lift(BASIS.T @ gate @ BASIS, size) for gate in (dark, bright)]
    e_bank = 2 * g * np.arange(size)
    energy = np.r_[e_bank+g, e_bank-g]
    assert np.max(abs((energy[:,None]-energy[None,:])*ub)) < 1e-13
    c1 = max(0., 1 - 1/support)
    c2 = max(0., 1 - 2/support)
    rows = []
    for j,sign in enumerate([1.,-1.]):
        state = np.kron(BASIS.T @ I[:,j],bank)
        out = (ub @ state).reshape(2,size)
        response = np.vdot(ud @ state, out.ravel())
        reduced = out @ out.conj().T
        e = g*num(np.trace(reduced @ Z))
        backflow = num((abs(out)**2).sum(axis=0) @ e_bank) - num((bank**2) @ e_bank)
        np.testing.assert_allclose(e + backflow, 0, atol=7e-13)
        flip = num((BASIS @ reduced @ BASIS.T)[1-j,1-j])
        if abs(time*g-math.pi) < 1e-9:
            np.testing.assert_allclose(response, c1*echo[j,j], atol=3e-13)
            np.testing.assert_allclose(e/g, sign*4*math.sqrt(5)/9*c1, atol=4e-13)
            np.testing.assert_allclose(flip,(1+4/9-5*c2/9)/2,atol=4e-13)
            np.testing.assert_allclose(abs(e/g),4*abs(response)/3,atol=4e-13)
        else:
            np.testing.assert_allclose(response, echo[j,j], atol=3e-13)
            np.testing.assert_allclose(out.ravel(), bright[0,0]*state, atol=3e-13)
        rows.append({"source_flip":flip,"partner_echo":pair(response),
                     "source_energy_gain":e,"bank_energy_gain":backflow})
    return {"support":support,"nearest_overlap":c1,"next_overlap":c2,"L_R":rows}


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    prior = json.loads((HERE/cfg["archive_carrier"]).read_bytes())
    assert prior["carrier_charge"] == [-1,1,1]
    assert prior["carrier_energy_in_gap_units"] == [0,1,2]
    g = cfg["g_in_frequency_units"]
    d = g*math.sqrt(cfg["d_over_g_squared"])
    half, full = [v*math.pi/g for v in cfg["source_on_clock_gT_over_pi"]]
    arms = {}
    for name,t in (("half",half),("full",full)):
        _,_,echo,rows = run_source(g,d,t)
        _,_,offset,_ = run_source(g,d,t,g*cfg["illustrative_scalar_offset_over_g"])
        np.testing.assert_allclose(offset, np.exp(-1j*t*g*cfg["illustrative_scalar_offset_over_g"])*echo, atol=2e-13)
        _,_,empty,_ = run_source(g,0,t)
        np.testing.assert_allclose(empty,I,atol=2e-13)
        if name=="half":
            np.testing.assert_allclose(echo[0,0],-echo[1,1],atol=2e-13)
            np.testing.assert_allclose([v["source_flip"] for v in rows],4/9,atol=2e-13)
            np.testing.assert_allclose(abs(echo[0,0]),math.sqrt(5)/3,atol=2e-13)
        else:
            np.testing.assert_allclose(echo,-np.exp(-1j*math.pi*math.sqrt(5))*I,atol=2e-13)
        arms[name]={"g_times_t":g*t,"forced_bright_L_R":rows,
                    "relative_echo_left_over_right":pair(echo[0,0]/echo[1,1]),
                    "offset_echo_left":pair(offset[0,0]),
                    "work_registers":[paid(g,d,t,n) for n in cfg["ordered_sample_bank_support"]]}
    previous = runpy.run_path(str(HERE.parent / "2478/check.py"))
    marker = previous["CFG"]["exposure_phase_rad"]
    assert abs(np.exp(1j*marker) - 1) > 1e-6
    checked = 0
    for a in range(3):
        for b in range(3):
            for initial in range(2):
                # Only classify the original bright route; the material evolution uses g and d.
                tag = previous["physical_cycle"](a, b, initial, initial)
                assert (abs(tag - 1) > 1e-6) == (a == b)
                checked += 1
    freq0, freq1 = cfg["measured_tunnel_J_over_h_Hz"]
    sigma = cfg["measured_tunnel_standard_error_Hz"]
    d_hz = math.sqrt(5) * freq0
    _,_,_,off_point = run_source(2*math.pi*freq1,2*math.pi*d_hz,1/freq1)
    benchmark = {
        "first_half_ms_and_scale_error": [500/freq0, 500*sigma/freq0**2],
        "first_full_ms_and_scale_error": [1000/freq0, 1000*sigma/freq0**2],
        "required_contact_d_over_2pi_Hz":d_hz,
        "second_same_contact_full_ms":1000/freq1,
        "second_same_contact_predicted_source_flip":off_point[0]["source_flip"],
    }
    return {"round":2479,"omega_over_g":math.sqrt(1+(d/(2*g))**2),
            "real_tunnel_calibration_conditional_application":benchmark,
            "closed_carrier_work_flux_and_bright_masks_rechecked":checked,
            "receiver_paid_charge_and_energy":True,"arms":arms}


def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(item) for item in x]
    if isinstance(x,(float,np.floating)):
        r=round(float(x),11)
        return 0. if r==0. else r
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(run())
    payload=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if result!=json.loads(path.read_bytes()):
            raise SystemExit("Source and partner return differ from the archived result")
    else:
        path.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
