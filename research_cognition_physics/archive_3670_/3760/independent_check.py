"""Pair work on a periodic six-cell network and an independent two-box comparison."""
import argparse
import cmath
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def sub(a,b):
    return [x-y for x,y in zip(a,b)]


def co_spectrum(j1,j2,mutual):
    total = math.hypot(j1+j2, mutual/2)
    difference = math.hypot(j1-j2, mutual/2)
    hi,lo = (total+difference)/2, (total-difference)/2
    assert math.isclose(hi*lo,j1*j2)
    return [lo,hi]


def calculate(P):
    d = read(P["device"])
    z = P["z"]
    zlo,zhi = read(P["impedance_calibration"])["rows"][0]["z_interval_from_cold_flux"]
    n,f0 = d["cells_per_axis"],d["f0_Hz"]
    h,kb,ell = d["Planck_Js"],d["Boltzmann_J_per_K"],d["length_unit_m"]
    pts = dict(zip("abcd",P["physical_lifts"]))
    klist = []
    for m in itertools.product(range(n),repeat=3):
        if any(m):
            k = [2*math.pi*j/n for j in m]
            klist.append((k,sum(4*math.sin(j/2)**2 for j in k)))
    def probe(pair):
        i,j = pair
        return [cmath.exp(1j*dot(k,pts[i]))-cmath.exp(1j*dot(k,pts[j]))
                for k,_ in klist],sub(pts[j],pts[i])
    def split(x,y):
        px,tx = x
        py,ty = y
        return [f0*z*sum((a.conjugate()*b).real/e for a,b,(_,e) in zip(px,py,klist))/n**3,
                f0*z*dot(tx,ty)/n**3]
    work = {}
    for pair in ("ad","bc","ac","bd"):
        x=probe(pair)
        work[pair] = sum(split(x,x))/2e6
    first,second=probe("ab"),probe("cd")
    field,toron = split(first,second)
    cross=(field+toron)/1e6
    assert math.isclose(work["ad"]+work["bc"]-work["ac"]-work["bd"],cross,abs_tol=1e-10)
    wind=f0*dot(first[1],P["additional_second_transport"])/n**3/1e6
    # Shift the lift of d and independently recompute all four work legs.
    pts["d"] = [x+y for x,y in zip(pts["d"],P["additional_second_transport"])]
    shifted=[sum(split(probe(pair),probe(pair)))/2e6 for pair in ("ad","bc","ac","bd")]
    assert math.isclose(shifted[0]+shifted[1]-shifted[2]-shifted[3],cross+wind*z,abs_tol=1e-10)
    defect=[]
    gap,slope,dist=P["defect_base_gap_Hz"],P["defect_conditional_strain_slope_Hz"],P["symmetric_dimensionless_displacement"]
    for T in d["temperatures_K"]:
        theta=kb*T/h
        prob=1/(1+math.exp(gap/theta))
        def free(nu):
            return -theta*math.log1p(math.exp(-nu/theta))
        variance=(h*slope/ell)**2*prob*(1-prob)
        defect.append({"T_K":T,"p_exc":prob,"odd_extra_force_aN":-h*slope/ell*1e18*prob,
                       "added_double_source_force_variance_aN2":variance*1e36,
                       "added_double_source_isothermal_spring_pN_per_m":-variance/(kb*T)*1e12,
                       "odd_free_energy_excursion_over_h_MHz":(free(gap+slope*dist)-free(gap-slope*dist))/1e6})
    j1,j2=P["published_single_Josephson_frequencies_GHz"]
    em,fit=P["published_DC_E_m_over_h_GHz"],P["published_coupled_dynamics_fit_E_m_over_h_GHz"]
    predict,comp=co_spectrum(j1,j2,em),co_spectrum(j1,j2,fit)
    return {"single_pair_work_over_h_MHz":work,
            "signed_cross_over_h_MHz":{"longitudinal":field/1e6,"harmonic":toron/1e6,"positive":cross,"reversed":-cross},
            "winding_shift_MHz":wind*z,"winding_shift_interval_MHz_including_z_and_two_odd_work_reads":
            [min(wind*zlo,wind*zhi)-4*P["work_readout_halfwidth_Hz_per_reading"]/1e6,
             max(wind*zlo,wind*zhi)+4*P["work_readout_halfwidth_Hz_per_reading"]/1e6],
            "defect_temperatures":defect,
            "extra_hot_minus_cold_odd_force_aN":defect[1]["odd_extra_force_aN"]-defect[0]["odd_extra_force_aN"],
            "hot_minus_cold_excursion_over_h_MHz":defect[1]["odd_free_energy_excursion_over_h_MHz"]-defect[0]["odd_free_energy_excursion_over_h_MHz"],
            "two_box":{"frequencies_from_dc_GHz":predict,"frequencies_using_double_box_fit_GHz":comp,
                       "double_fit_minus_DC_prediction_GHz":sub(comp,predict),
                       "relative_static_to_dynamic_parameter_difference":fit/em-1,
                       "FWHM_of_Ideal_Lorentzian_power_envelope_GHz":1/(math.pi*P["published_double_box_decay_time_ns"])}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    def roundnum(x):
        if isinstance(x,dict):
            return {k:roundnum(v) for k,v in x.items()}
        if isinstance(x,list):
            return [roundnum(v) for v in x]
        return float(format(x,".10g")) if isinstance(x,float) else x
    val=roundnum(calculate(read("independent_inputs.json")))
    path=HERE/"independent_results.json"
    if ap.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8"))!=val:
            raise SystemExit("stored independent results differ")
        print("3760 independent: periodic lift, signed dipole, two-temperature force and coupled charge boxes verified")
    else:
        path.write_text(json.dumps(val,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()
