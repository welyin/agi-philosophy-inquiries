"""Use archived birth and thermal gates; keep the two material signs until the last step."""
import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
H = (X+Z)/math.sqrt(2)
K = np.kron


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


def api(name, cfg):
    path = HERE / cfg[name]
    return runpy.run_path(str(path.with_name("check.py"))), json.loads(path.read_bytes())


def extract_gate(src, angle):
    ids = [src["LABELS"].index((1-z, r, 1-r, 0)) for z,r in product(range(2), repeat=2)]
    full = src["gate"](src["Z"], 2, angle)
    ready = full[np.ix_(ids, ids)]
    close(ready.conj().T @ ready, np.eye(4))
    gates = {}
    for sign in (-1,1):
        emb = K(I, np.array([[1.], [sign]])/math.sqrt(2))
        gates[sign] = emb.conj().T @ ready @ emb
        close(ready @ emb, emb @ gates[sign])
    return gates, ready


def gate_with_page(s, t, d, r, cnot):
    # The page has basis equal=1, different=0, starts blank and is returned.
    compare = H @ r[t] @ r[s] @ H
    close(compare, X if s==t else I)
    page_in = K(np.array([[1.],[0.]]), np.eye(4))
    route = K(compare, np.eye(4))
    out = np.zeros((8,8), complex)
    for page in (0,1):
        times = 1 if page else 5
        b = np.linalg.matrix_power(d[t], times)
        block = cnot @ K(I,b@d[s]) @ cnot
        sl = slice(4*page,4*page+4)
        out[sl,sl] = block
    final = route @ out @ route @ page_in
    v = np.diag([1, np.exp(-2j*s*math.pi/3), np.exp(-2j*s*math.pi/3), 1])
    close(final, page_in @ v)
    close(v.conj().T @ v, np.eye(4))
    return page_in.conj().T @ final


def pass_block(v1, v2, cnot):
    # In each lab H maps |+>,|-> to labeled bits. Local CNOT moves XOR to slot 2.
    prep = K(H[:,0], H[:,0])
    first, second = (K(H,H) @ v @ prep for v in (v1,v2))
    both = K(first, second).reshape(2,2,2,2).transpose(0,2,1,3).reshape(16)
    local = (K(cnot,cnot) @ both).reshape(2,2,2,2)
    logical = local[:,1,:,1].reshape(4)
    p = float(np.vdot(logical,logical).real)
    return p, logical


def stats(rho):
    return [float(np.trace(rho @ K(o,o)).real) for o in (X,Z)]


def calc():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    orig, prior = api("material_pulse", cfg)
    load, birth = api("neutral_loader",cfg)
    cmp_api, cmp_setup = api("sign_comparison",cfg)
    boot = load["physical_birth_return"](birth)
    assert boot["verified_columns_including_nonblank_relation"] == 8
    # Third qubit is an idle spectator of this already registered neutral CNOT.
    cnot = load["controlled_x"](0,1)[::2,::2]
    theta = math.pi/3
    d, ready = extract_gate(orig, theta)
    r, _ = extract_gate(orig, math.pi/2)
    assert prior["angles_rad"]["A"]=="pi/3"
    for sign in (-1,1):
        close(r[sign], cmp_api["gates"](cmp_setup,math.pi/2)[sign])
    eff = abs(ready[3,2])**2
    close([abs(ready[1,0])**2,eff],[0.,.75])
    by_sign = {(s,t):gate_with_page(s,t,d,r,cnot) for s,t in product((-1,1),repeat=2)}
    v = {}
    for s in (-1,1):
        close(by_sign[s,-1],by_sign[s,1])
        v[s] = by_sign[s,-1]
    bell = np.array([1,0,0,1])/math.sqrt(2)
    singlerun = {}
    for tag,op in (("both",v[-1]),("one",cnot @ K(I,d[-1]) @ cnot),
                   ("opposed",cnot @ K(I,d[-1]@d[1]) @ cnot)):
        p, logical = pass_block(op,op,cnot)
        word = K(H,H) @ op @ K(H[:,0],H[:,0])
        bb = float(abs(word[-1])**2)
        singlerun[tag] = {"single_double_minus":bb, "two_parities_pass":p,
                          "physical_single_double_click":float(eff**2*bb)}
        if tag!="opposed":
            close(abs(np.vdot(bell,logical))**2,p)
    close([singlerun[k]["single_double_minus"] for k in ("both","one","opposed")],[.75,.25,0])
    close([singlerun[k]["two_parities_pass"] for k in ("both","one","opposed")],[.375,.375,0])
    alpha = {}
    unconditioned = np.zeros((4,4),complex)
    weights = {-1:1-prior["probability_excited_B"],1:prior["probability_excited_B"]}
    for s,t in product((-1,1),repeat=2):
        p, logical = pass_block(v[s],v[t],cnot)
        close(p,3/8)
        unconditioned += weights[s]*weights[t]*np.outer(logical,logical.conj()) / p
        if s==t:
            alpha[s] = np.vdot(bell,logical)/math.sqrt(p)
    overlap = alpha[1]/alpha[-1]
    close(overlap, np.exp(-1j*theta))
    ret = abs(sum(weights[s]*alpha[s] for s in weights))**2
    close(ret,13/16)
    close(abs(sum(weights[s]*alpha[s]*(np.exp(1j*theta) if s==1 else 1)
                  for s in weights))**2,1.)
    close(stats(unconditioned),[.25,1.])
    # A fully local competitor: classical controller applies I or Z to both data.
    classic = np.zeros((4,4),complex)
    p_classic = 0.
    for p1,o1 in ((.25,np.eye(4)),(.75,K(Z,Z))):
        for p2,o2 in ((.25,np.eye(4)),(.75,K(Z,Z))):
            prob, logical = pass_block(o1,o2,cnot)
            classic += p1*p2*np.outer(logical,logical.conj())
            p_classic += p1*p2*prob
    close(p_classic,3/8)
    close(stats(classic/p_classic),[0.,1.])
    herald = 3/8*eff**2
    return {
        "one_and_two_use_controls":singlerun,
        "held_pair": {"physical_herald_rate":herald, "logical_XX_ZZ":stats(np.outer(bell,bell)),
                      "all_ready_herald_and_XX_double_click":herald*eff**2/2},
        "renewed_independent_anchors":{"logical_XX_ZZ":stats(unconditioned),
                "all_ready_herald_and_XX_double_click":herald*eff**2*(1+stats(unconditioned)[0])/4},
        "classical_dephased":{"logical_XX_ZZ":stats(classic/p_classic),
                "all_ready_herald_and_XX_double_click":herald*eff**2/4},
        "calibration_meter_click_given_one":eff, "same_two_sign_prob_before_alignment":sum(p*p for p in weights.values()),
        "witness_source_partner_recovery_probability":{"uncorrected":ret,"with_phase_compensation":1.},
        "reference_relative_phase_high_over_low_rad":float(np.angle(overlap)),
        "loaded_operation_verified_columns":boot["verified_columns_including_nonblank_relation"],
    }


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    return round(float(x),12) if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    ar=argparse.ArgumentParser()
    ar.add_argument("--check",action="store_true")
    opt=ar.parse_args()
    output=json.dumps(tidy(calc()),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    dest=HERE/"results.json"
    if opt.check:
        assert output==dest.read_text(encoding="utf-8"),"numeric results changed"
    else:
        dest.write_text(output,encoding="utf-8")
    print(hashlib.sha256(output.encode()).hexdigest()[:12])
