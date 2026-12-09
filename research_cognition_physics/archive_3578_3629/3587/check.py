"""Independent dense Bloch matrix, zero-energy lifting, and finite-window checks."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
RADIUS = json.loads((HERE / CFG["length_source"]).read_text(encoding="utf-8"))["selected_spacing_in_s"]
DIRECTIONS = np.array([[1, 0], [.5, np.sqrt(3) / 2], [-.5, np.sqrt(3) / 2]])


def geometry(strain):
    edges = RADIUS * DIRECTIONS * np.exp([strain, -strain])
    lengths = np.linalg.norm(edges, axis=1)
    return edges, lengths * np.exp((1 - lengths**2) / 2)


def ports(phases):
    z1, z2 = np.exp(1j * np.asarray(phases))
    return np.array([z1-1, z2-1, z2/z1-1]), np.array([[1, -1, z1], [-z2, z1, -z1]])


def join(matrix, target, source, amplitude):
    matrix[target, source] += amplitude
    matrix[source, target] += amplitude.conjugate()


def device(weights, phases, gain):
    x = weights
    xi = CFG["speed_ratio"]
    lock = CFG["lock_to_relay_gain"] * gain
    drive = np.sqrt(np.sqrt(2) * xi * gain)
    q = np.roll(x, -1) * np.roll(x, -2)
    u = q / np.linalg.norm(q)
    h = drive**2 / gain * np.sum(q/x)
    b, orient = ports(phases)
    constraint = lock * np.array([[x[0], -x[1], 0], [0, x[1], -x[2]]])
    ideal = np.zeros((6, 6), complex)
    full = np.zeros((50, 50), complex)
    bare = np.zeros((50, 6), complex)
    bare[:4, :4] = np.eye(4)
    lift = bare.copy()
    for j in range(3):
        join(ideal, 1+j, 0, x[j]*b[j])
        join(full, 1+j, 0, x[j]*b[j])
    for face, signs in enumerate(orient):
        start = 4+23*face
        face_rows = slice(start, start+3)
        lock_rows = slice(start+3, start+5)
        bare[face_rows, 4+face] = u
        lift[face_rows, 4+face] = u
        full[lock_rows, face_rows] = constraint
        full[face_rows, lock_rows] = constraint.T
        lift[lock_rows, 1:4] = -np.linalg.solve(constraint@constraint.T, constraint) @ np.diag(h*signs)
        for j, sign in enumerate(signs):
            join(ideal, 4+face, 1+j, sign*h*u[j])
            for ell in range(3):
                m, n = (ell+1) % 3, (ell+2) % 3
                left = start+5+2*(3*j+ell)
                right = left+1
                join(full, left, 1+j, drive*x[m])
                join(full, right, left, gain*x[ell])
                join(full, start+j, right, -sign*drive*x[n])
                lift[left, 4+face] = sign.conjugate()*drive*x[n]*u[j]/(gain*x[ell])
                lift[right, 1+j] = -drive*x[m]/(gain*x[ell])
    assert np.linalg.norm(full@lift-bare@ideal) < 2e-10
    assert np.linalg.norm(ideal[4:,1:4]@ideal[1:4,0]) < 1e-12
    return full, ideal, lift, bare


def slopes(x, edges, angle, gain):
    unit = np.array([np.cos(angle), np.sin(angle)])
    phase = edges[:2]@unit
    c0 = np.linalg.norm(x * (edges@unit))
    full, ideal, lift, _ = device(x, [0, 0], gain)
    # Exact derivatives of the oriented links in the two independently built matrices.
    dfull=np.zeros_like(full)
    dideal=np.zeros_like(ideal)
    for j, phase_prime in enumerate([phase[0],phase[1],phase[1]-phase[0]]):
        join(dfull,j+1,0,1j*x[j]*phase_prime)
        join(dideal,j+1,0,1j*x[j]*phase_prime)
    drive=np.sqrt(np.sqrt(2)*CFG["speed_ratio"]*gain)
    for face, row in enumerate([[0,0,phase[0]],[-phase[1],phase[0],-phase[0]]]):
        for j, coeff in enumerate(row):
            coupling=np.sqrt(2)*CFG["speed_ratio"]*np.linalg.norm(np.roll(x,-1)*np.roll(x,-2))/x[j]
            join(dideal,4+face,1+j,1j*coeff*coupling)
            for ell in range(3):
                start=4+23*face
                right=start+6+2*(3*j+ell)
                join(dfull,start+j,right,-1j*coeff*drive*x[(ell+2)%3])
    ev, columns = np.linalg.eigh(full)
    assert sum(abs(ev) < 1e-9) == 4
    kernel = columns[:, abs(ev) < 1e-9]
    slopes_full = np.linalg.eigvalsh(kernel.conj().T@dfull@kernel)[-2:]
    ev, columns = np.linalg.eigh(ideal)
    null = columns[:, abs(ev) < 1e-9]
    metric = (lift@null).conj().T@(lift@null)
    val, vec = np.linalg.eigh(metric)
    inverse_root = (vec*val**(-.5))@vec.conj().T
    short = inverse_root@null.conj().T@dideal@null@inverse_root
    predicted = np.linalg.eigvalsh(short)[-2:]
    assert max(abs(predicted-slopes_full)) < 3e-9
    k_test = CFG["finite_wave_number"]
    eig = np.linalg.eigvalsh(device(x, k_test*phase, gain)[0])
    measured = eig[25:27]/k_test
    assert max(abs(measured-slopes_full)) < 2e-5
    return dict(ideal=c0, full=slopes_full, finite_k=measured, ratios=slopes_full/c0)


def one_sample(strain, gain):
    edges,x = geometry(strain)
    full, ideal, lift, bare = device(x, CFG["holdout_cell_phases"], gain)
    vals = np.linalg.eigvalsh(full)
    xi = CFG["speed_ratio"]
    pairs = np.roll(x,-1)*np.roll(x,-2)
    u = pairs/np.linalg.norm(pairs)
    h = np.sqrt(2)*xi*np.sum(pairs/x)
    defect = 6*np.sqrt(2)*xi/gain*(max(x)/min(x))**2 + 2*(h/(gain*CFG["lock_to_relay_gain"]*min(x)))**2
    dressing = np.linalg.eigvalsh(lift.conj().T@lift - np.eye(6))[-1]
    assert dressing <= defect+1e-10
    readings = [slopes(x,edges,np.deg2rad(angle),gain) for angle in CFG["angles_deg"]]
    assert min(min(r["ratios"]) for r in readings) >= 1/(1+defect)-3e-9
    return dict(strain=strain, gain=gain, gamma=x, lambda_on_carrier=h*u,
                symmetric_face_filter_success=np.sum(u)**2/3, exact_lift_error=np.linalg.norm(full@lift-bare@ideal),
                held_phase_positive_low=vals[25:28], held_phase_ideal=np.linalg.eigvalsh(ideal)[3:],
                excess_norm_max_at_held_phases=dressing, excess_norm_upper_bound=defect, directions=readings)


def calculate():
    rows = [one_sample(strain,gain) for strain in CFG["strain"] for gain in CFG["relay_gains"]]
    trials=[]
    for first in CFG["missing_edge_trials"]:
        x=np.array([first,*CFG["other_two_edges"]])
        pairs=np.roll(x,-1)*np.roll(x,-2)
        u=pairs/np.linalg.norm(pairs)
        lam=np.sqrt(2)*CFG["speed_ratio"]*np.linalg.norm(pairs)/x
        lock_unit=np.array([[x[0],-x[1],0],[0,x[1],-x[2]]])
        trials.append(dict(first=first,lambda_first=lam[0], seed_success=np.sum(u)**2/3,
                           minimum_dimer_gap_per_gain=min(x),lock_gap_per_gain=np.linalg.svd(lock_unit,compute_uv=False)[-1]))
    return dict(roles_per_cell=50, equilibrium=RADIUS, samples=rows, missing_edge_trials=trials)


def clean(value):
    if isinstance(value, dict):
        return {key:clean(item) for key,item in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):
        return [clean(item) for item in value]
    if isinstance(value,(np.floating,float)):
        return round(float(value),9)
    return value


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(i,j) for i,j in zip(a,b))
    return abs(a-b)<2e-8


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate())
    target=HERE/"results.json"
    if args.check:
        assert compare(result,json.loads(target.read_text(encoding="utf-8")))
        print("3587 check passed")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
