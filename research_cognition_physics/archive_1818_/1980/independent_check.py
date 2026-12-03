"""R1980: mass-resolved even angular observable complementary to the NA62 A_FB."""
from functools import lru_cache
from pathlib import Path
import argparse
import hashlib
import json
import math

from numpy.polynomial.legendre import leggauss


RPI = (139.57039/493.677)**2
RMU = (105.6583755/493.677)**2
ZMIN, ZMAX = 4*RMU, (1-math.sqrt(RPI))**2
ZREF = .35
OUT = Path(__file__).with_name("independent_results.json")


@lru_cache(None)
def nodes(order):
    xs, ws = leggauss(order)
    return list(zip(xs.tolist(), ws.tolist()))


def factors(z):
    return 1-4*RMU/z, ((1-math.sqrt(RPI))**2-z)*((1+math.sqrt(RPI))**2-z)


def moments(z, h, phase_cos):
    b, _ = factors(z)
    d2 = (1/3-b/5)/(1-b/3)
    d4 = (1/5-b/7)/(1-b/3)
    norm = 1+h*h*d2
    mean_c2 = (d2+h*h*d4)/norm
    return {"AFB": h*phase_cos*(1-b/2)/((1-b/3)*norm),
            "centered_cos2": mean_c2-d2, "mean_cos2": mean_c2,
            "mean_P4": -8*b*h*h/(315*(1-b/3)*norm),
            "null_cos2_variance": d4-d2*d2}


def angular_direct(z, h, phase_cos):
    b, _ = factors(z)
    def vect(c):
        w = (1-b*c*c)*(1+2*phase_cos*h*c+h*h*c*c)
        return [w, w*math.copysign(1.,c), w*c*c, w*(35*c**4-30*c*c+3)/8]
    sums = [sum(w*(vect((t-1)/2)[j]+vect((t+1)/2)[j])/2 for t,w in nodes(10))
            for j in range(4)]
    return [v/sums[0] for v in sums[1:]]


def summary(slope, order):
    b0, l0 = factors(ZREF)
    sums = [0.]*6
    for s,w in nodes(order):
        # sin^2 map removes square-root endpoints of beta*lambda^(3/2).
        u = math.pi*(s+1)/4
        z = ZMIN+(ZMAX-ZMIN)*math.sin(u)**2
        jac = (ZMAX-ZMIN)*math.sin(2*u)*math.pi/4
        b,l = factors(z)
        h = math.sqrt(b*l/(b0*l0))
        weight = w*jac*math.sqrt(b)*l**1.5*(1+2*RMU/z)*(1+slope*z)**2
        null = moments(z, 0, 0)
        alt = moments(z, h, 0)
        real = moments(z, h, 1)
        row = [1, null["mean_cos2"], alt["centered_cos2"],alt["mean_P4"],
               real["AFB"],null["null_cos2_variance"]]
        sums = [prior+weight*entry for prior,entry in zip(sums,row)]
    c2,shift,p4,real_afb,var = [v/sums[0] for v in sums[1:]]
    return {"electron_linear_slope":slope, "null_mean_cos2":c2,
            "imaginary_competitor_AFB":0, "imaginary_competitor_centered_cos2":shift,
            "imaginary_competitor_mean_P4":p4,
            "unit_real_phase_AFB_coefficient":real_afb,
            "allowed_absolute_phase_cosine_given_one_printed_width":.007/real_afb,
            "null_ideal_27679_stationary_iid_standard_error":math.sqrt(var/27679)}


def rounded(v):
    if isinstance(v, float):
        return float(format(v, ".10g"))
    if isinstance(v, dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v, list):
        return list(map(rounded,v))
    return v


def off_shell(a, virtualities):
    x,y = [q/(q-1) for q in virtualities]  # q_i^2 / m_V^2 in the ansatz
    return 1+a*(x+y)+(-1-2*a)*x*y


def run():
    for z in [.20,.27,.35,.45,.49]:
        for h in [.3,1.,2.]:
            for cp in [-1,0,.3,1]:
                mm = moments(z,h,cp)
                for val,key in zip(angular_direct(z,h,cp), ["AFB","mean_cos2","mean_P4"]):
                    assert abs(mm[key]-val)<3e-14
    central = summary(2.32,96)
    coarse = summary(2.32,48)
    assert max(abs(float(central[k])-float(coarse[k])) for k in central)<2e-13
    return rounded({"NA62": {"signal_candidates":27679,"background":[7.8,5.6],
                              "AFB_final":[0,.007],"sigma_stat_syst_ext_printed":[.007,.002,.002],
                              "diphoton_signal_candidates":3984,"diphoton_background":[291,14],
                              "diphoton_BR_z_above_point2_times_1e7":[9.46,.19,.07]},
                    "example_z":ZREF, "thresholds_z":[ZMIN,ZMAX],
                    "at_reference_null":moments(ZREF,0,0),"at_reference_competitor":moments(ZREF,1,0),
                    "integrated":central,"slope_variation":[summary(s,96) for s in [2.14,2.50]],
                    "gao_on_shell":[off_shell(a,[0,0]) for a in [-1,0]],
                    "gao_equal_spacelike":[off_shell(a,[-1,-1]) for a in [-1,0]],
                    "false_AFB_example_pure_even_acceptances":[.1014,.1000],
                    "false_AFB":(.1014-.1000)/(.1014+.1000)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    buf = (json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    if args.check:
        assert OUT.read_bytes().replace(b"\r\n",b"\n")==buf
    else:
        OUT.write_bytes(buf)
    print("1980 independent",hashlib.sha256(buf).hexdigest()[:12])
