"""Independent closed four-site contact and phase-reference tests for 3640."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DONOR_ENERGY = 0.30
CAL_TIME = 0.73
PROBABILITY_ERROR = 0.002
PHASES = [0.0, np.pi/2, np.pi, 3*np.pi/2]


def evolution(h, t):
    energy, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j*t*energy)) @ vectors.conj().T


def static_sample():
    h = np.diag([-.35, .26, .83]).astype(complex)
    for a, b, v in [(0, 1, .91*np.exp(.91j)), (1, 2, .76), (2, 0, 1.08)]:
        h[a, b], h[b, a] = v, v.conjugate()
    return h


def phase_reference(href, htarget, a, b, c):
    ut = evolution(htarget, CAL_TIME)
    ur = evolution(href, CAL_TIME)
    fringes = []
    for phase in PHASES:
        initial = np.zeros(3, complex)
        initial[a], initial[b] = 1/np.sqrt(2), np.exp(1j*phase)/np.sqrt(2)
        fringes.append(abs((ut @ initial)[c])**2)
    extracted = ((fringes[0]-fringes[2])-1j*(fringes[1]-fringes[3]))/2
    reference = ur[c, a].conjugate()*ur[c, b]
    ratio = extracted/reference
    np.testing.assert_allclose(abs(ratio), 1, atol=2e-13)
    return ratio/abs(ratio), {
        "in_sites": [a, b], "out_site": c, "four_probabilities": fringes,
        "interference_abs": abs(reference), "relative_phase": np.angle(ratio),
        "max_phase_error_radians": np.arcsin(np.sqrt(2)*PROBABILITY_ERROR/abs(reference)),
    }


def contact(h, links):
    h0 = np.zeros((4, 4), complex)
    h0[:3, :3] = h
    h0[3, 3] = DONOR_ENERGY
    full = h0.copy()
    full[:3, 3] = links
    full[3, :3] = np.conjugate(links)
    return full, h0


def loaded(full, h0, t):
    final = evolution(full, t)[:, 3]
    p = abs(final)**2
    sample = np.vdot(final[:3], h0[:3, :3] @ final[:3]).real
    donor = DONOR_ENERGY*(p[3]-1)
    off = -np.vdot(final, (full-h0) @ final).real
    np.testing.assert_allclose(sample+donor, off, atol=2e-14)
    np.testing.assert_allclose(p.sum(), 1, atol=1e-14)
    return {"site_probabilities": p.tolist(), "sample_energy_change": sample,
            "donor_energy_change": donor, "switch_work": off}


def run():
    h = static_sample()
    phases = np.array([1, -1, np.exp(.63j)])
    d = np.diag(phases)
    ht = d @ h @ d.conj().T
    e1, u1 = np.linalg.eigh(h)
    e2, u2 = np.linalg.eigh(ht)
    np.testing.assert_allclose(e1, e2, atol=1e-14)
    np.testing.assert_allclose(abs(u1)**2, abs(u2)**2, atol=1e-14)
    currents = []
    for sample, u in [(h, u1), (ht, u2)]:
        currents.append(2*np.imag(u[0].conj()*sample[0, 1]*u[1]))
    np.testing.assert_allclose(*currents, atol=1e-14)
    refs = []
    reconstructed = np.ones(3, complex)
    for a, b, c in [(0, 1, 2), (1, 2, 0)]:
        ratio, row = phase_reference(h, ht, a, b, c)
        # Use a unique representative of the pi branch on both runtimes.
        if abs(abs(row["relative_phase"])-np.pi) < 1e-12:
            row["relative_phase"] = np.pi
        refs.append(row)
        reconstructed[b] = reconstructed[a]/ratio
    r = np.diag(reconstructed)
    hr = r @ h @ r.conj().T
    np.testing.assert_allclose(hr, ht, atol=3e-14)

    two_links = np.array([.3*.76, .3*1.08, 0], complex)
    two = {}
    for label, sample in [("original", h), ("rephased", ht)]:
        full, h0 = contact(sample, two_links)
        h2 = (full @ full)[2, 3]
        h3 = (full @ full @ full)[2, 3]
        leading_power = 4 if abs(h2)>1e-12 else 6
        coefficient = abs(h2/2)**2 if leading_power == 4 else abs(h3/6)**2
        tsmall = .003
        exact_ratio = loaded(full, h0, tsmall)["site_probabilities"][2]/tsmall**leading_power
        assert abs(exact_ratio/coefficient-1)<.01
        two[label] = {"leading_probability_power": leading_power,
                      "leading_coefficient": coefficient, "ratio_at_0.003": exact_ratio,
                      "finite_window": {str(t):loaded(full,h0,t) for t in [.55, .95, 1.7]}}
    assert two["original"]["leading_probability_power"]==4
    assert two["rephased"]["leading_probability_power"]==6

    three_links = two_links.copy()
    three_links[2] = .21*np.exp(.39j)
    one_ref = np.diag([1, -1, 1])
    hold = {}
    for label, sample in [("original",h), ("one_reference",one_ref@h@one_ref),
                          ("target",ht), ("two_references",hr)]:
        hold[label] = loaded(*contact(sample,three_links),2.4)
    np.testing.assert_allclose(hold["target"]["site_probabilities"],
                               hold["two_references"]["site_probabilities"],atol=2e-14)
    assert abs(hold["target"]["site_probabilities"][2]-
               hold["one_reference"]["site_probabilities"][2])>.002
    angle_bounds=np.cumsum([0.]+[row["max_phase_error_radians"] for row in refs])
    p_error=2.4*np.linalg.norm(2*abs(three_links)*np.sin(angle_bounds/2))
    assert abs(hold["target"]["site_probabilities"][3]-
               hold["one_reference"]["site_probabilities"][3])>4*p_error
    # Physical rephasing of every connected arm is unitary on the whole device.
    target_covariant = contact(ht, phases*three_links)
    cvr = loaded(*target_covariant, 2.4)
    np.testing.assert_allclose(cvr["site_probabilities"],
                               hold["original"]["site_probabilities"],atol=2e-14)
    return {
        "units": "hbar=1; source occupancy initially one, triangle empty",
        "matrices": "H00=-.35,H11=.26,H22=.83,H01=.91 exp(.91i),H12=.76,H20=1.08; D=(1,-1,exp(.63i))",
        "calibration_time": CAL_TIME, "phase_offsets": PHASES,
        "absolute_probability_error_assumed": PROBABILITY_ERROR,
        "energies": e1.tolist(), "current_1_to_0_by_band": currents[0].tolist(),
        "two_reference_calibrations": refs, "initial_donor_energy": DONOR_ENERGY,
        "two_real_contacts": two, "three_contact_holdout_t_2.4": hold,
        "holdout_any_site_max_probability_error_from_reference_counts": p_error,
    }


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,(float,int)):
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-10)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=HERE/"independent_results.json"
    results=run()
    if args.check:
        compare(results,json.loads(path.read_text(encoding="utf-8")))
        print("3640 independent check OK")
    else:
        path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
