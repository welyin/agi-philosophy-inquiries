"""Joint local calorimetry and polarization/RF readout on the 1938 physical route."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(4)
NA = np.diag([0, 0, 1, 1])
NB = np.diag([0, 1, 0, 1])
ZP = np.array([1, 0], complex)
ZM = np.array([0, 1], complex)
XP = (ZP + ZM) / math.sqrt(2)
XM = (ZP - ZM) / math.sqrt(2)
YP = (ZP + 1j * ZM) / math.sqrt(2)
YM = (ZP - 1j * ZM) / math.sqrt(2)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def operator_row(effect):
    """Return coefficients on 1,pA,pB,c,Re rho[01,10],Im rho[01,10]."""
    np.testing.assert_allclose(effect, effect.conj().T, atol=3e-13)
    np.testing.assert_allclose(effect @ (NA + NB), (NA + NB) @ effect, atol=3e-13)
    a, b, c, d = np.diag(effect).real
    return np.array([a, c-a, b-a, d+a-b-c, 2*effect[1, 2].real, 2*effect[1, 2].imag])


def retained(U, incoming, outgoing, rf_out=0, rf_in=0):
    branch = U.reshape(2, 2, 4, 2, 2, 4)[:, rf_out, :, :, rf_in, :]
    return np.einsum("p,piqj,q->ij", outgoing.conj(), branch, incoming)


def record(U, incoming, outgoing, rf_out=0, rf_in=0):
    k = retained(U, incoming, outgoing, rf_out, rf_in)
    return k.conj().T @ k


def energy_rows(U, incoming):
    entry = np.kron(incoming[:, None], np.kron(ZP[:, None], I))
    final = U @ entry
    changes = [final.conj().T @ np.kron(I, n) @ final - n for n in (NA, NB)]
    rf = np.kron(np.eye(2), np.kron(np.diag([0, 1]), I))
    changes.append(final.conj().T @ rf @ final)
    np.testing.assert_allclose(sum(changes), 0, atol=3e-13)
    return np.array([operator_row(item) for item in changes])


def make_state(pa, pb, c, z=0, cross=0):
    state = np.diag([1-pa-pb+c, pb-c, pa-c, c]).astype(complex)
    state[1, 2], state[2, 1] = z, np.conj(z)
    state[0, 3], state[3, 0] = cross, np.conj(cross)
    assert min(np.linalg.eigvalsh(state)) >= -1e-14
    reduced = state.reshape(2,2,2,2)
    np.testing.assert_allclose(np.trace(reduced,axis1=1,axis2=3), np.diag([1-pa,pa]))
    np.testing.assert_allclose(np.trace(reduced,axis1=0,axis2=2), np.diag([1-pb,pb]))
    return state


def expectation(op, state):
    return float(np.trace(op @ state).real)


def tpm_histogram(U, incoming, weights, s):
    """Measure both bath energies before and after, keep all final polarization/RF."""
    totals = {}
    for rf in (0,1):
        for sink in (ZP,ZM):
            k = retained(U,incoming,sink,rf)
            for initial,p in enumerate(weights):
                for final in range(4):
                    probability=s*p*abs(k[final,initial])**2
                    if probability<1e-15:
                        continue
                    da, db = final//2-initial//2, final%2-initial%2
                    assert da+db+rf==0
                    key=(da,db,rf)
                    totals[key]=totals.get(key,0.)+probability
    assert math.isclose(sum(totals.values()),s,abs_tol=2e-14)
    return totals


def calculate(spec):
    old = runpy.run_path(str(HERE / spec["birth_and_local_gates"]))
    route = runpy.run_path(str(HERE / spec["routed_device"]))
    U, _ = route["routed_operation"](math.pi/3, math.pi/4, old)
    amp = old["old_transfer"]()
    s = abs(amp[0,0])**2
    np.testing.assert_allclose(amp, math.sqrt(s)*np.eye(2), atol=2e-13)
    prep = read(HERE / spec["thermal_marginals"])
    pa, pb = prep["probability_excited_A"], prep["probability_excited_B"]
    K = read(HERE / spec["routed_result"])["clock_K"]
    design = [record(U, XP, sink, rf) for rf in (0, 1) for sink in (ZP, ZM)]
    np.testing.assert_allclose(sum(design), I, atol=3e-13)
    rows = np.array([operator_row(op) for op in design])
    a = 3*(2-math.sqrt(2))/32
    b, d = (math.sqrt(6)+math.sqrt(3))/16, (math.sqrt(6)-math.sqrt(3))/16
    matrix = np.array([[a,-b,d],[-a,d,-b],[a,b,b],[-a,-d,-d]])
    np.testing.assert_allclose(rows[:,3:], matrix, atol=2e-13)
    det = np.linalg.det(matrix[:3])
    assert math.isclose(det,9*(math.sqrt(2)-1)/1024,abs_tol=1e-15)
    offset = rows[:,:3] @ np.array([1,pa,pb])
    inverse = np.linalg.inv(matrix[:3])
    dark = operator_row(record(U,YM,YP))
    bright = operator_row(record(U,ZP,YP))
    yy = operator_row(record(U,YP,YP))
    np.testing.assert_allclose(dark, [0,5/32,0,-1/8,0,0],atol=3e-13)
    np.testing.assert_allclose(yy[4:], bright[4:], atol=3e-13)
    np.testing.assert_allclose(yy-bright, [.5,-5/32,-.25,1/8,0,0],atol=3e-13)
    tpm = abs(retained(U,ZP,YP)[1,2])**2
    assert math.isclose(tpm,3/16,abs_tol=1e-14)
    direct = {key:energy_rows(U,vec) for key,vec in [("Z+",ZP),("X+",XP),("X-",XM)]}
    root3 = math.sqrt(3)
    np.testing.assert_allclose(direct["Z+"][1], [0,3/16,-.25,0,-root3/4,0],atol=3e-13)
    np.testing.assert_allclose(direct["X-"][1], [0,3/32,-.25,0,-root3/8,root3/8],atol=3e-13)
    np.testing.assert_allclose(direct["Z+"][1]-bright, [-.5,3/8,0,0,0,0],atol=3e-13)

    # All RF-resolved forward and actual inverse rates in the original Z/Y plane.
    plane = [record(v,src,sink,fo,fi) for v in (U,U.conj().T)
             for src in (ZP,ZM,YP,YM) for sink in (ZP,ZM,YP,YM)
             for fo in (0,1) for fi in (0,1)]
    plane_rows = np.array([operator_row(op) for op in plane])
    assert np.max(np.abs(plane_rows[:,5])) < 2e-13
    assert np.linalg.matrix_rank(plane_rows[:,3:],tol=1e-12)==2

    c = pa*pb
    mag = spec["coherence_witness_magnitude"]
    scenarios = {}
    eps = spec["raw_rate_absolute_error_example"]
    for label,z in [("dephased",0),("real_plus",mag),("real_minus",-mag),
                    ("imag_plus",1j*mag),("imag_minus",-1j*mag)]:
        rho = make_state(pa,pb,c,z)
        freq = np.array([s*expectation(op,rho) for op in design])
        est = inverse @ (freq[:3]/s-offset[:3])
        np.testing.assert_allclose(est,[c,np.real(z),np.imag(z)],atol=3e-13)
        args = np.array([1,pa,pb,*est])
        assert math.isclose(freq[3],s*(rows[3]@args),abs_tol=1e-14)
        tpm_prob=s*tpm*rho[2,2].real
        np.testing.assert_allclose(tpm_prob,s*tpm*(pa-c),atol=1e-14)
        scenarios[label]={"raw_X_to_Z_counts":freq,"reconstructed":est,
                          "raw_dark_count":s*float(dark@args),
                          "raw_TPM_forward_A_to_B_Z_to_Y_RF4":tpm_prob,
                          "net_quanta_per_attempt_A_B_RF":
                              {name:s*(coeff@args) for name,coeff in direct.items()}}
    archived=read(HERE/spec["diagonal_result"])["ancestor"]["joint_examples"][1]["actual_heat"]
    assert math.isclose(archived,scenarios["dephased"]["raw_TPM_forward_A_to_B_Z_to_Y_RF4"],abs_tol=1e-12)
    assert scenarios["real_plus"]["net_quanta_per_attempt_A_B_RF"]["Z+"][1] < 0
    assert scenarios["real_minus"]["net_quanta_per_attempt_A_B_RF"]["Z+"][1] > 0
    weights=np.diag(make_state(pa,pb,c)).real
    histogram=tpm_histogram(U,ZP,weights,s)
    measured_mean=sum(np.asarray(event)*prob for event,prob in histogram.items())
    np.testing.assert_allclose(measured_mean,scenarios["dephased"]["net_quanta_per_attempt_A_B_RF"]["Z+"],atol=3e-13)
    pos=make_state(pa,pb,c,1j*mag)
    neg=make_state(pa,pb,c,-1j*mag)
    for op in plane:
        assert abs(expectation(op,pos-neg))<1e-13
    null=make_state(pa,pb,c,0,.1)-make_state(pa,pb,c,0,-.1)
    for op in plane+design:
        assert abs(expectation(op,null))<1e-13
    return {"front_success":s,"thermal_marginals":[pa,pb],"clock_ratio":K,
            "B_proper_gap_per_A_gap":1/K,
            "row_order":["RF4 Z+","RF4 Z-","RF5 Z+","RF5 Z-"],
            "columns":["1","pA","pB","p11","Re(z)","Im(z)"],
            "per_front_success_design":rows,"offset_at_given_marginals":offset,
            "first_three_determinant":det,"original_ZY_forward_inverse_imag_blind_rank":2,
            "raw_dark_per_front_success":dark,"raw_Z_to_Y_per_front_success":bright,
            "net_rows_per_front_success_A_B_RF":direct,"verified_states":scenarios,
            "Zplus_TPM_all_final_polarizations_raw_frequencies_at_p11_product":{
                "front_failure":1-s,"front_pass_dA_dB_dRF":[
                    {"signed_quanta":list(event),"probability":prob} for event,prob in sorted(histogram.items())]},
            "error_bounds_with_fixed_calibrations":{
                "per_raw_rate":eps,
                "p11_Re_Im":abs(inverse).sum(axis=1)*eps/s,
                "TPM_per_attempt_from_dark_only":float(3/2*eps),
                "Zplus_net_B_per_attempt_from_bright_only":eps,
                "Xminus_net_B_per_attempt_from_X_to_Z_three":
                    abs(direct["X-"][1,3:]@inverse).sum()*eps}}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,(list,np.ndarray)):
        return [tidy(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return 0.0 if abs(x)<2e-13 else float(format(x,".11g"))
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=tidy(calculate(read(HERE/"inputs.json")))
    serial=json.dumps(data,ensure_ascii=False,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if read(path)!=data:
            raise SystemExit("Stored 1950 results differ from recomputed values")
    else:
        path.write_text(serial,encoding="utf-8")
    print(hashlib.sha256(serial.encode()).hexdigest()[:12])
