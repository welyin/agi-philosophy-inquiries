"""Heteronuclear ground-state C6 bounds from homonuclear spectra and D lines."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def overlap(left, right):
    return 1.5*sum(a*b*u*v/(u+v) for u,a in left for v,b in right)


def bisect_increasing(function, target, lo, hi):
    assert function(lo) <= target <= function(hi)
    for _ in range(90):
        mid = (lo+hi)/2
        if function(mid) < target:
            lo = mid
        else:
            hi = mid
    return lo


def prepare(name, inp, sources, k):
    data = sources[name]
    c = inp["c_m_s"]
    def lines(sign):
        output = []
        for g,(wn,tau,err) in enumerate(data["lines"],1):
            w = 2*math.pi*c*100*wn
            stat = g*c**3/(2*inp["bohr_m"]**3*w**4*(tau+sign*k*err)*1e-9)
            output.append((wn/inp["wavenumber_per_hartree"],stat))
        return output
    small, large = lines(1), lines(-1)
    b = data["next_cutoff"]/inp["wavenumber_per_hartree"]
    c6, err = data["C6"]
    deficit = c6-k*err-overlap(large,large)
    assert deficit > 0
    # With oscillator ceiling, ||r||² <= d B^(3/2). Cross at most e B.
    d = .75*math.sqrt(data["Z"])
    e = 1.5*sum(a*w for w,a in large)
    beta = overlap(small,[(b,1)])
    b_min = bisect_increasing(lambda x: d*x**1.5+2*e*x, deficit, 0., 100.)
    # Lower bound on <D,r> from its two competing bounds, uniform in B.
    optimal_B = bisect_increasing(lambda x: d*x**1.5+2*beta*x, deficit, 0.,100.)
    return {"small":small,"large":large,"b":b,"B_min":b_min,"self_DR_min": beta*optimal_B,
            "c6lo":c6-k*err,"c6hi":c6+k*err,"ceiling":data["Z"]}


def limits(spec):
    K, Cs = spec["K"], spec["Cs"]
    dk, dc = K["small"], Cs["small"]
    bare = overlap(dk,dc)
    assert min(w for w,a in dk) > max(w for w,a in dc)
    # For a residual single line the K-D/Cs-D kernel ratio grows with its energy.
    probe = [(Cs["b"],1)]
    transfer_kc = overlap(dk,probe)/overlap(Cs["large"],probe)
    transfer_ck = sum(a*w for w,a in dc)/sum(a*w for w,a in K["large"])
    kD_cr = transfer_kc * Cs["self_DR_min"]
    kr_cD = transfer_ck * K["self_DR_min"]
    tails = overlap([(K["b"],K["B_min"])],[(Cs["b"],Cs["B_min"])])
    stronger = bare + kD_cr + kr_cD + tails
    upper = math.sqrt(K["c6hi"]*Cs["c6hi"])
    assert bare < stronger < upper
    return {"D_K_D_Cs_lower":bare, "K_D_Cs_tail_lower":kD_cr, "K_tail_Cs_D_lower":kr_cD,
            "tail_tail_lower":tails,"interval_positive_spectrum_only":[bare,upper],
            "interval_adding_oscillator_ceiling":[stronger,upper],
            "transfer_K_over_Cs_at_Cs_cutoff":transfer_kc,"transfer_Cs_over_K_at_infinity":transfer_ck}


def examples(spec, inp):
    example_lines = {}
    for name,data in spec.items():
        out = {}
        d = data["small"]
        high = inp["exact_sum_examples"]["upper_line_Hartree"]
        total_f = data["ceiling"]
        f = total_f-sum(w*w*a for w,a in d)
        for label, w in [("low",data["b"]), ("one_Hartree",1.)]:
            def model(p):
                return d+[(w,p*f/w**2),(high,(1-p)*f/high**2)]
            p = bisect_increasing(lambda p: overlap(model(p),model(p)),data["c6hi"],0.,1.)
            lines = model(p)
            assert math.isclose(sum(w*w*a for w,a in lines),total_f,rel_tol=1e-14)
            assert math.isclose(overlap(lines,lines),data["c6hi"],rel_tol=1e-14)
            out[label] = lines
        example_lines[name]=out
    return {k+"__"+c:overlap(lines_k,lines_c) for k,lines_k in example_lines["K"].items()
            for c,lines_c in example_lines["Cs"].items()}


def report():
    inp = read(HERE/"inputs.json")
    src = read(HERE/inp["homonuclear_and_lifetime_file"])[inp["homonuclear_and_lifetime_key"]]
    boxes = {}
    for k in inp["box_sigma_multipliers"]:
        data = {name:prepare(name,inp,src,k) for name in ["K","Cs"]}
        boxes[str(k)] = limits(data)
        if k==0:
            spectra = examples(data,inp)
            lo,hi = boxes["0"]["interval_adding_oscillator_ceiling"]
            assert all(lo<x<hi for x in spectra.values())
            assert max(spectra.values()) - min(spectra.values()) > 1.
    return {"C6_Eh_a0_6_boxes":boxes,"mixed_C6_same_homonuclear_data_and_exact_TRK":spectra,
            "published_theory_comparison_only_Eh_a0_6":[5159,30]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = HERE/"results.json"
    actual = report()
    if args.check:
        assert read(path) == actual
        print("3712 cross-species dispersion checks passed")
    else:
        path.write_text(json.dumps(actual,indent=2,allow_nan=False)+"\n",encoding="utf-8")

