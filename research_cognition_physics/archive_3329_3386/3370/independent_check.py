"""Brown et al. Zenodo 6788172: two-valley traversal, Fourier contrast, dither."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
# Official tables, rows preserved. Means precede the author's error bars.
FIG3 = """0.220482242,0.245985751,0.259847305,0.334400571,0.330751846
0.330027873,0.440907778,0.561019022,0.615078681,0.729588666
0.540992096,0.684588301,0.824368936,0.825998115,0.886217777
0.591704578,0.791686937,0.842685112,0.907081847,0.960259905
0.600344618,0.74489115,0.914944508,0.907805346,0.955824474
0.549401621,0.73557101,0.906544372,0.880958031,0.940859797
0.588863662,0.698486937,0.813593851,0.922819807,0.872268126
0.425834864,0.558433377,0.637421879,0.673962268,0.728941964
0.377050729,0.293687392,0.34933961,0.2329877,0.435263288
0.025682965,0.035991177,0.047699205,0.069558399,0.073491654
0.037517061,0.057821754,0.081506272,0.09895001,0.072814889
0.027193438,0.04717006,0.031850605,0.064665782,0.035113158
0.017818539,0.014983878,0.024981284,0.02630165,0.014832915
0.031937728,0.047213401,0.020485426,0.004736143,0.014040033
0.004689042,0.026255833,0.021565706,0.003327473,0.012054138
0.055492045,0.042641978,0.069613371,0.032624926,0.023183941
0.028581568,0.042905768,0.031655389,0.096863379,0.083154854
0.034102205,0.052622837,0.066054741,0.028276047,0.052240527"""

FIGS4 = """0.176299328,0.244287383,0.220482242,0.196947957,0.245985751,0.257520928,0.259847305,0.252528324,0.334400571,0.284921907,0.330751846
0.149388028,0.309325389,0.330027873,0.431495544,0.440907778,0.548761824,0.561019022,0.641641076,0.615078681,0.622527088,0.729588666
0.174284967,0.387687607,0.540992096,0.623480271,0.684588301,0.704098637,0.824368936,0.783909116,0.825998115,0.756203329,0.886217777
0.175891773,0.462566025,0.591704578,0.681014152,0.791686937,0.851366876,0.842685112,0.907637873,0.907081847,0.937963554,0.960259905
0.167086823,0.474086135,0.600344618,0.667548581,0.74489115,0.859296655,0.914944508,0.895814043,0.907805346,0.951749321,0.955824474
0.012048574,0.026198574,0.025682965,0.025805386,0.035991177,0.08019196,0.047699205,0.057726351,0.069558399,0.070858502,0.073491654
0.008822338,0.026734206,0.037517061,0.040050509,0.057821754,0.038473979,0.081506272,0.042722761,0.09895001,0.081911438,0.072814889
0.001885952,0.028969055,0.027193438,0.025489984,0.04717006,0.057416238,0.031850605,0.049530822,0.064665782,0.068337355,0.035113158
0.011010372,0.014434659,0.017818539,0.031103872,0.014983878,0.003751707,0.024981284,0.014943037,0.02630165,0.015337959,0.014832915
0.007198414,0.04476395,0.031937728,0.023483649,0.047213401,0.028251222,0.020485426,0.013023833,0.004736143,0.003317803,0.014040033"""


def table(source, registered):
    # Zenodo's CSV uses Windows newlines. Only line endings may differ.
    candidates = [(source.replace("\n", sep)+end).encode() for sep in ("\n","\r\n","\r")
                  for end in ("",sep)]
    assert any(hashlib.md5(raw).hexdigest()==registered for raw in candidates)
    return np.loadtxt(io.StringIO(source), delimiter=",")


def radius(probabilities):
    """First 50% crossing, in units of full K--K' edge. Linear interpolation."""
    for j, (left,right) in enumerate(zip(probabilities,probabilities[1:])):
        if left<=.5<=right and left<right:
            return (j+(.5-left)/(right-left))/8
    return None


def width_table(p, err):
    results=[]
    for column,sigma in zip(p.T,err.T):
        results.append({"center":radius(column),"upper_curve_crossing":radius(column+sigma),
                        "lower_curve_crossing":radius(column-sigma)})
    return results


def different_times(p, err):
    # Train at .5 ms on the K side. Time-only scaling is a hypothesis to test;
    # this is not a radius fit, and misses between pixel centers need a model.
    reference=radius(p[:5,0])
    times=np.arange(.5,2.11,.4)
    pred=reference*np.sqrt(.5/times)
    left=width_table(p[:5],err[:5])
    right=width_table(p[8:3:-1],err[8:3:-1])
    return {"times_ms":times.tolist(),"first_K_time_scaled_prediction":pred.tolist(),
            "K_piecewise_linear_first_crossings":left, "Kprime_piecewise_linear_first_crossings":right,
            "Kprime_mean_abs_residual_time_scaling":float(np.mean(np.abs([r["center"]-v for r,v in zip(right,pred)]))),
            "Kprime_mean_abs_residual_constant_K_first_width":float(np.mean(np.abs([r["center"]-reference for r in right])))}


def harmonics(channel, order):
    data=np.array(channel["initial"])
    error=np.array(channel["initial_sem"])
    size=len(data)
    angle=np.deg2rad(channel["first_angle_deg"]+channel["step_deg"]*np.arange(size))
    amplitudes=[abs(2*np.mean(data*np.exp(-1j*k*angle))) for k in range(1,size//2)]
    largest=int(np.argmax(amplitudes))+1
    assert largest==order
    d=math.pi/12
    transfer=np.sinc(order*d/math.pi)
    first_alias=size-order
    return {"orders_1_through_"+str(size//2-1):amplitudes,
            "component_complex_one_SEM_box_radius":float(2*np.mean(error)),
            "uniform_15deg_dither_fundamental_factor":transfer,
            "lowest_absolute_alias_order":first_alias,
            "all_aliases_absolute_dither_factor_upper":float(transfer*order/first_alias)}


def run():
    cfg=json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    m=table(FIG3,"400a6b2e5fa03994db1522cef0ca0463")
    s=table(FIGS4,"ff90aede6db228fd6731dfbe8a09e05c")
    assert np.array_equal(m[:5],s[:5,2::2])
    assert np.array_equal(m[9:14],s[5:,2::2])
    q=s[:5]
    sigma=s[5:]
    # Difference of differences between M and K, .1 to 1.9 ms, both times
    # absent from the five principal Figure 3B time columns.
    contrast=q[4]-q[0]
    box=sigma[4]+sigma[0]
    ix=9
    sig=contrast[ix]-contrast[0]
    worst=box[ix]+box[0]
    dft={name:harmonics(cfg["ordered_spectra"][name],n) for name,n in [("linear",1),("quadratic",2)]}
    # Bloch precession about -n. Two coherent holding times at 1/4 and 3/4
    # of the local interband period both reject an unknown constant z offset.
    coherent={}
    for label,w in [("positive",1),("negative",-1)]:
        theta=math.pi/3
        coherent[label]=[float(math.sin(w*theta)*math.sin(phase)) for phase in (math.pi/2,3*math.pi/2)]
    return {"unique_Fig3B_and_S4_population_means":9*5+5*11-5*5,
            "reused_means_across_two_tables":25,
            "S4_M_minus_K_at_point1_and_1point9_ms":[contrast[0],contrast[ix]],
            "S4_difference_in_differences_one_SEM_box":[sig-worst,sig,sig+worst],
            "S4_fastest_five_P1_range":[float(min(q[:,0])),float(max(q[:,0]))],
            "independent_midpoint_scan":different_times(m[:9],m[9:]),
            "angular_fourier":dft,"two_signed_held_site_imbalances":coherent}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif a is None:
        assert b is None
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=5e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    target=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(target.read_text(encoding="utf8")))
        print("3370 two-valley, finite-duration and angle-resolution checks verified")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
