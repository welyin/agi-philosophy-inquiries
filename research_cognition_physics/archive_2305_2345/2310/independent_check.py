"""One real R-to-H quantum, its return, and the phase invisible in each R+H shell."""
import argparse
import hashlib
import json
from math import atan, pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C, S = .5, sqrt(3)/2
U = 3/8
A = atan(C)
DELTA = pi + 2*A


def near(x, y, tol=4e-12):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


def reader(sign):
    phase = A if sign == 1 else pi-A
    return np.array([[sqrt(U), np.exp(-1j*phase)*sqrt(1-U)],
                     [-np.exp(1j*phase)*sqrt(1-U), sqrt(U)]])


def trip(h, angle):
    """Two calibrated resonant strokes in the fixed K=14+h block, with O(1) transfer."""
    swap = np.array([[0, -1j], [-1j, 0]])
    sector_phase = np.exp(1j*angle*(14+h))
    initial = np.array([1, 0])
    middle = swap @ initial
    returned = swap.conj().T @ (sector_phase*middle)
    near(abs(middle)**2, [0, 1])
    near(returned, sector_phase*initial)
    # A degenerate signed-difference register, sized to resolve -32 ... +32.
    intermediate_register = (-h + (h+1)) % 65
    return returned[0], intermediate_register


def output(h, angle):
    sign = 1 if h % 6 < 3 else -1
    hi = h+3*sign
    p0, reg0 = trip(h, angle)
    p1, reg1 = trip(hi, angle)
    assert reg0 == reg1 == 1
    fields = np.array([[C, 1.], [-1j*S, 0.]])
    if sign < 0:
        fields = fields[:, ::-1]
    matrix = reader(sign)
    near(matrix@matrix.conj().T, np.eye(2))
    return matrix @ np.diag([p0, p1]) @ fields


def root_phasor(rows):
    return rows[:, 0]*rows[:, 1].conj()/abs(rows[:, 0]*rows[:, 1].conj())


def bell(rows, correction):
    return sum(abs(row[0]*phase+row[1])**2 for row, phase in zip(rows,correction))/4


def round_values(x):
    if isinstance(x,dict): return {k:round_values(v) for k,v in x.items()}
    if isinstance(x,list): return [round_values(v) for v in x]
    if isinstance(x,(float,np.floating)): return round(float(x),11)+0.
    return x


def calculate():
    thermal = json.loads((HERE.parent/"../archive_2198_2240/2225"/"inputs.json").read_bytes())
    source = json.loads((HERE.parent/"../archive_2198_2240/2231"/"results.json").read_bytes())
    old_eligibility = json.loads((HERE.parent/"2308"/"independent_results.json").read_bytes())
    assert thermal["radiation_top"]==32
    assert {row[2] for group in source["active"]["ends"].values() for row in group}=={14}
    report = []
    final_heat = {v:0. for v in [-3,0,3]}
    ratio = thermal["gibbs_ratio_radiation"][0]/thermal["gibbs_ratio_radiation"][1]
    total = sum(ratio**h for h in range(30))
    for h in range(30):
        nominal = output(h, 0.)
        altered = output(h, DELTA/3)
        near(abs(nominal)**2, [[U,U],[1-U,1-U]])
        near(abs(altered)**2, abs(nominal)**2)
        z0,z1 = root_phasor(nominal),root_phasor(altered)
        rel = z1*z0.conj()
        near(rel, [-1, (7-24j)/25])
        midpoint = np.array([1j, (1+rel[1]).conjugate()/abs(1+rel[1])])
        robust = midpoint*z0.conj()
        near([bell(nominal,z0.conj()),bell(altered,z1.conj())], [1,1])
        near([bell(altered,z0.conj()),bell(nominal,robust),bell(altered,robust)],
             [.4,.75,.75])
        optimum = .5+.25*np.dot([U,1-U],abs(1+rel))
        near(optimum,.75)
        sign = 1 if h%6<3 else -1
        probe = np.array([1,1])/sqrt(2)
        plates = [trip(h,DELTA/3)[0],trip(h+3*sign,DELTA/3)[0]]
        fringe = abs(np.vdot(probe, plates*probe))**2
        near(fringe,.2)
        final_heat[3*sign] += ratio**h*U/total
        final_heat[0] += ratio**h*(1-U)/total
        report.append(bell(altered,z0.conj()))
    near([final_heat[-3],final_heat[0],final_heat[3]], [64/504,315/504,125/504])
    return round_values(dict(
        active_shells=len(report), source_received_levels=14,
        temporary_receiving_level=13, original_heat_max_between_strokes=30,
        temporary_heat_gain=1, final_change_of_R_H=[0,0], delta_low_rad=DELTA,
        offset_action_per_quantum=DELTA/3, last_signed_heat_per_root=final_heat,
        relative_root_phases_J_N=[[-1,0],[7/25,-24/25]], known_device_bell=[1,1],
        original_feedback_bell=[1.,min(report)], uniform_feedback_minimax=.75,
        resolved_signed_difference_counter_modulus=65, independent_half_pulse_return=[1.,.2],
        inherited_source_qualification=old_eligibility["ready_initial_receiving_bin_zero"],
        threshold_absolute_error_two_probe_boxes=.4, experimentally_implemented=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(calculate(),sort_keys=True,indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_bytes()!=raw: raise SystemExit("replay differs")
    else:
        target.write_bytes(raw)
    print("2310 independent",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
