"""Slice the daughter sphere perpendicular to y; keep all possible incoming occupations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def transverse_counts(lengths, radius):
    lx,ly,lz = lengths
    spacing = 2*np.pi/np.array([lx,ly,lz])
    ix,iy,iz = np.floor(radius/spacing).astype(int)
    kxz2 = ((np.arange(-ix,ix+1)*spacing[0])[:,None]**2
            + (np.arange(-iz,iz+1)*spacing[2])[None,:]**2)
    return np.array([np.count_nonzero(kxz2+(j*spacing[1])**2<=radius**2)
                     for j in range(iy+1)])


def calculate():
    gate = read("../2892/inputs.json")
    wave = read("../2882/inputs.json")
    widths = read("../../archive_2824_2842/2837/results.json")
    mh = read("../../archive_2824_2842/2837/inputs.json")["higgs_mass_GeV"]
    lx,ly = read("../../archive_2854_2877/2857/inputs.json")["rectangles_in_inverse_higgs_mass"]["narrow"]
    lz = read("../../archive_2854_2877/2865/inputs.json")["normal_length_in_inverse_mass"]
    slices = transverse_counts((lx,ly,lz),gate["cut_daughter_momentum_over_higgs_mass"])
    suffix = np.cumsum(slices[::-1])[::-1]
    count = int(2*suffix[0]-slices[0])
    # For +n odd, the two spheres have two equal central longitudinal slices.
    n = np.arange(1,2*len(slices)-1,2)
    overlap = 2*suffix[(n+1)//2]
    omega = np.hypot(1,2*np.pi*n/ly)
    mode_square = 2*np.sinc(n*wave["width"]/ly)**8/((151/315)*ly/wave["width"])
    mu = wave["early_strength"]**2*mode_square/(8*omega)
    mean = read("../2892/results.json")["total_mean_higgs_number"]
    time = gate["duration"]
    result = {}
    for label,key in [("A","constant_sterile_two_neutral_width_GeV"),
                      ("B","higgs_generated_sterile_two_neutral_width_GeV")]:
        # Rounded upwards to cover the negligible finite-mass terms in the input width.
        trace = 16*np.pi*widths[key]/mh*(1+1e-10)
        kmax_square = count*trace/(lx*ly*lz)
        eta2 = time**2 * 2*np.dot(mu,overlap*trace/(omega*lx*ly*lz))
        trace_bound = (eta2+time**2*kmax_square*math.sqrt(mean+mean**2))/2
        result[label] = {"complete_half_distance":math.sqrt(eta2),
                         "real_neutrals_probability_upper":eta2,
                         "unobserved_neutrals_half_distance":trace_bound,
                         "free_energy_shift_over_mass_upper":
                             time**2*kmax_square*math.hypot(1,60)*(mean+mean**2)}
    return {"daughter_sphere_count":count,"two_prepared_parents_probability":
            math.exp(-mean)*mean**2/2,"models":result}


def check(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            check(x[k],y[k])
    else:
        assert math.isclose(x,y,rel_tol=3e-12,abs_tol=1e-40)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    res=calculate()
    if parser.parse_args().check:
        check(res,read("independent_results.json"))
    else:
        (HERE/"independent_results.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print("2893 independent pair-count and all-occupation estimates passed")

