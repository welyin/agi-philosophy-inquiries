"""Audit return of an actual public bit versus a phase-erasing reply, round 2307."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DIR = Path(__file__).resolve().parent
C = 0.5
S = np.sqrt(3)/2
U = 3/8


def near(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=0)


def marker(q):
    """Columns are the physical equatorial marker for shell paths N and J."""
    angle = 2*np.arcsin(2*q-1)
    return np.array([[1, 1], [1, np.exp(1j*angle)]])/np.sqrt(2)


def discrimination(q):
    m = marker(q)
    d = np.outer(m[:, 0], m[:, 0].conj())-np.outer(m[:, 1], m[:, 1].conj())
    _, vectors = np.linalg.eigh(d)
    amplitudes = vectors[:, ::-1].conj().T @ m
    near(abs(amplitudes)**2, [[q, 1-q], [1-q, q]])
    return amplitudes


def equal_heat_basis(k, u=U):
    """First measurement row gives the J decision for normalised input k N - i s J."""
    sin_phase = (1-2*u)*np.sqrt(1-k*k)/(2*k*np.sqrt(u*(1-u)))
    if abs(sin_phase)>1+1e-12:
        return None
    phase = np.arcsin(np.clip(sin_phase, -1, 1))
    first = np.array([np.sqrt(u), np.exp(-1j*phase)*np.sqrt(1-u)])
    second = np.array([-first[1].conj(), first[0].conj()])
    basis = np.vstack([first, second])
    near(basis @ basis.conj().T, np.eye(2))
    return basis


def public_feedback(q):
    reply = discrimination(q)
    overlap_total = 0.
    branch_rows = []
    raw_bell = 0.
    for y, amps in enumerate(reply):
        # Columns are the active and quiet roots. Measurement phases are calibrated.
        inputs = np.array([[C*amps[0], amps[0]], [-1j*S*amps[1], 0]])
        path_phase = np.angle(amps[0]/amps[1])
        inputs[1] *= np.exp(1j*path_phase)
        w, z = (abs(inputs)**2).sum(axis=0)
        k = C*np.sqrt(z/w)
        basis = equal_heat_basis(k)
        overlap_total += np.sqrt(w*z)
        row = dict(public_bit=y, active_probability=w, quiet_probability=z,
                   normalised_overlap=k, equal_u_interval=[(1-k)/2, (1+k)/2])
        if basis is not None:
            out = basis @ inputs
            near(abs(out[0])**2, U*np.array([w, z]))
            raw_bell += sum((abs(a)+abs(b))**2 for a,b in out)/4
        branch_rows.append(row)
    upper = (1+overlap_total)/2
    attained = all(row["equal_u_interval"][0] <= U+1e-14 for row in branch_rows)
    if attained:
        near(raw_bell, upper)
    # Only for the comparison that the original controller cannot see either reply.
    g = abs(np.vdot(marker(q)[:, 0], marker(q)[:, 1]))
    loss = S*S*(1-g*g)
    blind = .5*(1+np.sqrt(U*(U-(1-U)*loss))+np.sqrt((1-U)*(1-U-U*loss)))
    return dict(q=q, branches=branch_rows, upper=upper, attained_at_original_heat=attained,
                direct_bell_from_corrected_amplitudes=raw_bell if attained else None,
                same_public_copies_no_reply_F=blind)


def erase(q):
    m = marker(q)
    base = np.array([[C, 1], [-1j*S, 0]])
    rows = []
    probability = np.zeros(2)
    bell = 0.
    for left in (0,1):
        for right in (0,1):
            amplitudes = m[left] * m[right]
            reply = np.angle(amplitudes[1]/amplitudes[0])
            after = np.diag([1, np.exp(-1j*reply)]) @ np.diag(amplitudes) @ base
            near(after, amplitudes[0]*base)
            rows.append(dict(left=left, right=right, sum=left+right,
                             per_root_probability=(abs(after[:, 0])**2).sum()))
            out = equal_heat_basis(C) @ after
            probability += abs(out[0])**2
            bell += sum((abs(a)+abs(b))**2 for a,b in out)/4
    near(probability, [U, U])
    near(bell, 1.)
    return dict(energy_basis_replies=rows, final_heat_per_root=probability.tolist(),
                corrected_bell=bell)


def rounded(x):
    if isinstance(x, dict): return {k:rounded(v) for k,v in x.items()}
    if isinstance(x, list): return [rounded(v) for v in x]
    if isinstance(x, (float, np.floating)): return round(float(x), 11)+0.
    return x


def calculate():
    source = json.loads((DIR.parent/"../archive_2198_2240/2231"/"results.json").read_text(encoding="utf-8"))
    heat = source["active"]["heat"]
    np.testing.assert_allclose([heat["3"], heat["0"], heat["-3"]],
                               [125/504,315/504,64/504], atol=5e-11, rtol=0)
    ready = source["source_fraction_also_challenging_active_heat_levels"]
    checks = [public_feedback(q) for q in (.8, 5/6, .9)]
    assert [c["attained_at_original_heat"] for c in checks] == [True,True,False]
    return rounded(dict(theta_over_pi=1/3, challenged_heat_U=U,
                        feedback_certificates=checks, threshold=5/6,
                        q_one_by_truth_page_feedback_F=(1+C)/2,
                        coherent_eraser_at_q_08=erase(.8),
                        old_active_ready_fraction=ready,
                        q08_bell_times_old_active_fraction=ready*checks[0]["upper"],
                        q08_blind_bell_times_old_active_fraction=
                        ready*checks[0]["same_public_copies_no_reply_F"],
                        active_calibration_rate_J=S*S, quiet_calibration_rate_N=1.,
                        ideal_conditional_model=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(calculate(), sort_keys=True, indent=2)+"\n").encode()
    target = DIR/"independent_results.json"
    if args.check:
        if raw != target.read_bytes(): raise SystemExit("replay differs")
    else:
        target.write_bytes(raw)
    print("2307 independent", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
