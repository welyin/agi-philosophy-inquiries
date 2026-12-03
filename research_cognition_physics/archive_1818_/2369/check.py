"""Two weak-amplitude roots and a recoil-energy record for one three-body decay."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def branches(A):
    d = math.sqrt(1-A*(3*A+2))
    roots = [(-1-d)/(3*A+2), -A/(1+d)]
    result = []
    for lam in roots:
        a = (1-lam**2)/(1+3*lam**2)
        assert abs(A+2*lam*(lam+1)/(1+3*lam**2)) < 1e-12
        assert abs((2*A+1-a)**2-(1-a)*(1+3*a)) < 1e-12
        result.append((lam,a))
    return result


def recoil_design(masses, kinetic_keV, a_lo, a_hi, error_eV):
    E = masses["e"] + kinetic_keV/1000
    p = math.sqrt(E**2-masses["e"]**2)
    w = masses["n"]-masses["p"]-E
    h = masses["n"]-E
    beta = p/E

    def recoil(x):
        return (p*p+w*w+2*p*w*x)/(2*(h+p*x))

    def angle(T):
        return (2*h*T-p*p-w*w)/(2*p*(w-T))

    def upper_tail(x,a):
        x = max(-1,min(1,x))
        return (1-x)/2+a*beta*(1-x*x)/4

    for i in range(101):
        x=-1+i/50
        T=recoil(x)
        assert abs(x-angle(T)) < 2e-12
        assert abs(T*(T+2*masses["p"])-(p*p+(w-T)**2+2*p*(w-T)*x)) < 2e-12
    threshold=recoil(0)

    def separated(err):
        return upper_tail(angle(threshold+err),a_hi)-upper_tail(angle(threshold-err),a_lo)

    left,right=0., min(recoil(1)-threshold,threshold-recoil(-1))
    assert separated(left) > 0 and separated(right) < 0
    for _ in range(72):
        mid=(left+right)/2
        if separated(mid)>0:
            left=mid
        else:
            right=mid
    return {"electron_kinetic_keV":kinetic_keV, "proton_threshold_eV":threshold*1e6,
            "P_plus_lower_a":upper_tail(0,a_lo),"P_plus_higher_a":upper_tail(0,a_hi),
            "full_angular_TV":(a_hi-a_lo)*beta/4,
            "guaranteed_probability_separation_at_example_error":separated(error_eV/1e6),
            "critical_proton_error_eV":left*1e6}


def calculate():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    pol=data["perkeo_III"]
    A=pol["A0"]
    dA=math.hypot(pol["stat"],pol["sys"])
    neg,pos=branches(A)
    errors=[]
    # Differentiate A(lambda), a0(lambda) on the two actual roots.
    for lam,a in (neg,pos):
        da=-8*lam/(1+3*lam**2)**2
        dA_dlambda=(6*lam**2-4*lam-2)/(1+3*lam**2)**2
        errors.append(abs(da/dA_dlambda)*dA)
    checks={}
    for name,obs,err in (("aCORN",data["aCORN"]["a0"],data["aCORN"]["a0_error"]),
                         ("aSPECT",data["aSPECT"]["a0_b0"],data["aSPECT"]["error"])):
        checks[name]={"observed_minus_negative_root_prediction":obs-neg[1],
                      "offset_over_quadrature_printed_errors":(obs-neg[1])/math.hypot(err,errors[0])}
    return {"real_vector_axial_branches":[{"lambda":x,"a0":y,"a0_linear_error":e}
                for (x,y),e in zip((neg,pos),errors)],"holdouts":checks,
            "binary_recoil_test":[recoil_design(data["mass_MeV"],K,neg[1],pos[1],
                                 data["example_proton_error_eV"]) for K in data["electron_kinetic_keV"]]}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return round(x,10) if isinstance(x,float) else x


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    content=(json.dumps(rounded(calculate()),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=content:
            raise SystemExit("2369 result mismatch")
    else:
        with path.open("xb") as f:
            f.write(content)
    print("2369",hashlib.sha256(content).hexdigest()[:12])
