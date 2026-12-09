"""Reconstruct widths from both end reflections without using a held-out linewidth."""
import argparse
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
LENGTH = .028449
FI = 2.3430e9
WI = 2*math.pi*FI
VEL = 2*LENGTH*FI
ZLINE = 4.53e-7*VEL
RLOAD = 50.
QI = 2.3e5
# Goeppl et al., arXiv:0807.4094 Table II. C in fF, measured center in GHz.
TABLE = (("A",56.4,2.2678,370,10),("B",48.6,2.2763,490,10),
    ("C",42.9,2.2848,750,10),("D",35.4,2.2943,1100,100),
    ("E",26.4,2.3086,1700,100),("F",18.,2.3164,3900,100),
    ("G",11.3,2.3259,9800,100),("H",3.98,2.3343,75000,1000),
    ("I",.44,2.3430,200000,10000),("J",.38,2.3448,200000,10000),
    ("K",.32,2.3459,230000,10000),("L",.24,2.3464,230000,10000))


def phase(w,c,z):
    return math.atan(w*c*(RLOAD-z))-math.atan(w*c*(RLOAD+z))


def transit(z,length_add):
    return (math.pi + phase(WI,.44e-15,z))/WI + length_add/VEL


def root(f,lo,hi):
    flipped=f(lo)>0
    assert (f(hi)>0) != flipped
    for _ in range(56):
        mid=(lo+hi)/2
        if (f(mid)>0)==flipped: lo=mid
        else: hi=mid
    return (lo+hi)/2


def widths(cap_ff,z=ZLINE,length_add=0.,loss=True):
    c=cap_ff*1e-15
    tau=transit(z,length_add)
    alpha=math.pi/(2*QI) if loss else 0.
    w=root(lambda x:x*tau-phase(x,c,z)-math.pi,.7*WI,1.2*WI)
    a=c*(RLOAD-z)
    b=c*(RLOAD+z)
    dph=a/(1+(w*a)**2)-b/(1+(w*b)**2)
    loss_ext=2*(math.log1p((w*b)**2)-math.log1p((w*a)**2))
    group_time=2*(tau-dph)
    approx=w*group_time/(loss_ext+4*alpha)

    def power(u):
        escape=4*z*RLOAD*(u*c)**2/(1+(u*b)**2)
        ln_round=math.log1p(-escape)-2*alpha
        den=(-math.expm1(ln_round))**2+4*math.exp(ln_round)*math.sin(u*tau-phase(u,c,z))**2
        return escape*escape*math.exp(-2*alpha)/den

    # Peak and both half-power crossings checked on the full interference spectrum.
    seed_width=w/approx
    lo,hi=w-seed_width/4,w+seed_width/4
    for _ in range(64):
        x1=lo+(hi-lo)/3
        x2=hi-(hi-lo)/3
        if power(x1)<power(x2): lo=x1
        else: hi=x2
    peak=(lo+hi)/2
    half=power(peak)/2
    f=lambda u:power(u)-half
    left=root(f,peak-2*seed_width,peak)
    right=root(f,peak,peak+2*seed_width)
    exact=peak/(right-left)
    assert abs(exact/approx-1)<4e-5
    return {"phase_frequency_GHz":w/(2*math.pi*1e9),"center_peak_GHz":peak/(2*math.pi*1e9),
            "round_trip_group_ns":group_time*1e9, "Q_round_trip":approx,
            "Q_full_width":exact,"model_peak_transmitted_power_fraction":power(peak)}


def results():
    rows=[]
    for name,c,f,q,digit in TABLE:
        loaded=widths(c)
        ext=widths(c,loss=False)
        largest=max(widths(c,z,h,False)["Q_full_width"]
                    for z in (59.7,ZLINE) for h in (0., .000080 if name<"I" else 0.))
        row={"device":name,"simulated_C_fF":c,"reported_center_GHz":f, "reported_Q":q,
             "reported_Q_last_digit":digit, "prediction":loaded,
             "Q_no_internal_loss_full_width":ext["Q_full_width"],
             "nominal_Q_prediction_relative_error":loaded["Q_full_width"]/q-1,
             "largest_Q_no_internal_loss_in_four_stated_design_examples":largest,
             "Q_above_all_four_after_half_last_digit_allowance":q-digit/2>largest}
        rows.append(row)
    flagged=[r["device"] for r in rows if r["Q_above_all_four_after_half_last_digit_allowance"]]
    assert flagged==["C","D","F","G"]
    return {"reference":"https://arxiv.org/pdf/0807.4094, Tables I/II and equations (14)-(28)",
        "calibration":{"longest_design_length_m":LENGTH,"device_I_center_Hz":FI,
        "speed_m_s":VEL,"line_impedance_ohm":ZLINE,"termination_R_ohm":RLOAD,
        "lossless_phase_delay_ps":transit(ZLINE,0)*1e12,"adopted_internal_Q":QI},
        "last_digit_is_only_rounding_not_measurement_error":True,
        "flagged_in_four_nominal_designs":flagged,"rows":rows,
        "matched_half_power_divider_extra_insertion_loss_dB":
        -10*math.log10(.5)}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    elif isinstance(x,(str,bool)): assert x==y
    else: assert math.isclose(x,y,rel_tol=2e-6,abs_tol=1e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    data=results()
    if opt.check:
        compare(data,json.loads(OUT.read_text(encoding="utf-8")))
        print("3438 independent --check passed")
    else:
        OUT.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
