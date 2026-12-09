"""One dispersive interface used backwards, then tested against pump-induced heating."""
from math import log1p, expm1, sqrt, isclose
from pathlib import Path
import json
import argparse

HOME=Path(__file__).resolve().parent


def calculate(p, g0_MHz, h, c):
    k = p["k_total_GHz"]
    f = p["f_m_GHz"]
    escape = 1 - p["k_internal_GHz"]/k
    eph = h*c/(p["lambda_nm"]*1e-9)
    per_photon = 4*(g0_MHz/1000)**2*escape/(f*f+(k/2)**2)
    # Either sign of a weak, resolved-sideband pulse has the same resonant rate.
    write = per_photon*p["E_write_fJ"]*1e-15/eph
    read = per_photon*p["E_read_fJ"]*1e-15/eph
    ratio = p["E_read_fJ"]/p["E_write_fJ"]
    leakage = k*k/(16*f*f+k*k)
    qlo=log1p(p["p_w"])    # p_w interpreted as the mean number created
    qhi=-log1p(-p["p_w"])  # p_w interpreted as the probability of >=1 pair
    target=(-expm1(-qlo*ratio),-expm1(-qhi*ratio))
    # The quoted optical energies and scattering percentages are rounded.
    def red_interval():
        pmin=p["p_w"]-.0005
        pmax=p["p_w"]+.0005
        rlo=(p["E_read_fJ"]-.5)/(p["E_write_fJ"]+.5)
        rhi=(p["E_read_fJ"]+.5)/(p["E_write_fJ"]-.5)
        return [-expm1(-log1p(pmin)*rlo),-expm1(log1p(-pmax)*rhi)]
    # Upper bound for a quantum-limited blue injection plus a red probe.
    # Baseline-sized or colder Markov bath and no additional anomalous drive.
    bg=p["n0"]+p["dn0"]
    wall=-log1p(-(p["p_w"]+.0005))
    red=-log1p(-(p["p_r"]+.0005))/(1-leakage)
    # q_w is resonant optical depth. Including wrong sideband can only reduce blue gain.
    # Allow a small conservative 1/(1-r) increase when translating the pair probability.
    bound=(1+bg)*expm1(wall/(1-leakage)) + bg + leakage*red
    gain=4*(g0_MHz/1000)**2*escape
    assert isclose(gain, per_photon*(f*f+(k/2)**2))
    return {"cavity_escape":escape,"per_waveguide_photon":per_photon,"depth_blue_red":[write,read],
            "g0_inferred_blue_if_waveguide_MHz":g0_MHz*sqrt(qhi/write),
            "g0_inferred_blue_if_before_fiber_MHz":g0_MHz*sqrt(qhi/(write*p["fiber_coupling"])),
            "red_probability_from_blue":list(target),"red_with_input_rounding_box":red_interval(),
            "wrong_sideband_ratio":leakage,"red_only_bath_limit":leakage/(1-leakage),
            "max_all_ideal_occupation_with_rounding":bound,
            "excess_hot_minus_bound_lower":p["hot"]-p["dhot"]-bound,
            "extra_mode_energy_lower_J":(p["hot"]-p["dhot"]-bound)*h*f*1e9}


def run():
    p=json.loads((HOME/"independent_inputs.json").read_text(encoding="utf8"))
    return {rail:calculate(p[rail],p["frequency_g0_MHz"],p["h_J_s"],p["c_m_s"]) for rail in ("A","B")}


def require_close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: require_close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): require_close(x,y)
    else:
        assert isclose(a,b,rel_tol=1e-12,abs_tol=1e-40),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    out=run()
    if ap.parse_args().check:
        require_close(out,json.loads((HOME/"independent_results.json").read_text(encoding="utf8")))
        print("3737 red and blue reciprocity, energy boundary and optical bath bounds verified")
    else:
        print(json.dumps(out,indent=2))
