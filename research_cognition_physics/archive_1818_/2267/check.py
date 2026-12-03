"""Test one-temperature calibrations and the same-charge displacement identities."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def common_energy_test():
    """Compare affinities to independently specified force integrals on a triangle."""
    beta = 2.
    slope = np.array([0.,-.4,.7])
    constant = np.array([0.,.3,-.2])
    degeneracy = [1,2,1]
    edges = [(0,1),(1,2),(2,0)]
    work = [.1,-.05,.15]
    def energy(x):
        return x*x/2 + constant + slope*x
    def adjusted_ratio(i,j,w,x,shift):
        log_ratio = math.log(degeneracy[j]/degeneracy[i]) + beta*(w-energy(x)[j]+energy(x)[i]) + shift
        forward, reverse = math.exp(log_ratio/2), math.exp(-log_ratio/2)
        return math.log(forward/reverse)-beta*w-math.log(degeneracy[j]/degeneracy[i])
    rows = {}
    for case, offset, gradient in [("common_energy",0,0),("base_cycle_break",.3,0),
                                   ("force_exchange_break",0,.2)]:
        def odds(x):
            return np.array([adjusted_ratio(i,j,w,x,(offset+gradient*x) if n==2 else 0.)
                             for n,((i,j),w) in enumerate(zip(edges,work))])
        at_zero = odds(0.)
        observed_change = odds(1.)-at_zero
        integrated_difference = np.array([slope[i]-slope[j] for i,j in edges])
        mismatch = max(abs(observed_change-beta*integrated_difference))
        assert abs(at_zero.sum()-offset)<1.e-12 and abs(mismatch-abs(gradient))<1.e-12
        rows[case] = [round(float(at_zero.sum()),8),round(float(mismatch),8)]
    # Six independent relative energies at two positions map to 15 raw readings.
    # The spanning tree on K4 makes the source vector identifiable in each position.
    incidence = np.array([[int(j==k)-int(i==k) for k in (1,2,3)]
                          for i in range(4) for j in range(i+1,4)])
    zero = np.zeros_like(incidence)
    readouts = np.block([[incidence,zero],[zero,incidence],[-np.eye(3),np.eye(3)]])
    assert readouts.shape==(15,6) and np.linalg.matrix_rank(readouts)==6
    rows["four_states_two_positions"] = {"raw_values":15,"compatible_degrees":6,"independent_tests":9}
    return rows


def run():
    inp = json.loads((HERE/"inputs.json").read_bytes())
    curve_file = HERE/"published_frequency_curve.txt"
    curve_bytes = curve_file.read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
    assert hashlib.sha256(curve_bytes).hexdigest() == inp["member_hashes"]["Fig 3/d/Fig3d_fit.txt"]
    curve = np.loadtxt(curve_file)
    tc, fc = curve.T
    assert np.all(np.diff(tc)>0) and np.all(np.diff(fc)>=0)
    rows = np.array(inp["frequency_data_T_ratio_error"])
    warm_t, warm_y, warm_e = rows[0]
    assert warm_t == max(rows[:,0]) and len(rows)==10
    # Invert only the local monotone bracket, never extrapolate a target.
    def inverse(y):
        j = np.searchsorted(fc,y)
        assert 0<j<len(fc) and fc[j]>fc[j-1]
        return float(np.interp(y, fc[j-1:j+1], tc[j-1:j+1]))
    anchors = [inverse(warm_y+d*warm_e) for d in (-1,0,1)]
    required = [(inverse(y-e)/t, inverse(y+e)/t, t) for t,y,e in rows]
    left = max(required,key=lambda z:z[0])
    right = min(required,key=lambda z:z[1])
    theta = [warm_t * (1-(warm_y+d*warm_e)**2) for d in (-1,0,1)]
    values = []
    shape_overlap = curvature_overlap = 0
    for t,y,err in rows[1:]:
        args = np.array(anchors) * t / warm_t
        assert args[0]>=tc[0] and args[-1]<=tc[-1]
        pred = np.interp(args,tc,fc)
        linear = [math.sqrt(max(0, 1-b/t)) for b in theta]
        matches = lambda low, high: bool(low<=y+err and high>=y-err)
        ok, other = matches(pred[0],pred[-1]), matches(linear[0],linear[-1])
        shape_overlap += ok
        curvature_overlap += other
        values.append({"T":t,"measured":y,"published_y_error":err,
                       "dynamic_template_range":pred.tolist(),"linear_curvature_range":linear,
                       "overlap_with_quoted_y_interval":[ok,other]})
    # The Fig 5d 'amplitude' is tabulated as an estimate; test its functional dependence.
    temp, amp, frac, fracerr = np.array(inp["temperature_estimated_amplitude_energyfraction_err"]).T
    amp_over_sqrtT = amp/np.sqrt(temp)
    # Fig 4a: the independent estimate and the resonance-based fit share device inputs.
    gate, fit, fit_e, geom, geom_e = np.array(inp["coupling_gate_fit_err_geometry_err"]).T
    assert all(abs(fit-geom)<fit_e+geom_e)
    # Model prediction conditional on the authors' full-curve parameter.
    theta_p = inp["curve_fit_epsilonP_over_kB_K"]/4
    r = theta_p/rows[-1,0]
    rho_squared = r/(1+r)
    kurt = -2*rho_squared**2
    # Integrate the original Gibbs energy directly, including independent Gaussian readout noise.
    # Set kT=k=1, a^2=r. Use trapezoidal integration of both discrete charge sectors.
    a = math.sqrt(r)
    for noise_var in [0.,.35]:
        x = np.linspace(-12,12,8193)
        noise_sd = math.sqrt(1+noise_var)
        plus = np.exp(-.5*((x-a)/noise_sd)**2)
        minus = np.exp(-.5*((x+a)/noise_sd)**2)
        norm = np.trapezoid(plus+minus,x)
        mean2 = np.trapezoid(x*x*(plus+minus),x)/norm
        mean4 = np.trapezoid(x**4*(plus+minus),x)/norm
        c = np.trapezoid(x*(plus-minus),x)/norm
        assert abs((mean4-3*mean2**2)+2*c**4)<5.e-12
        assert abs(math.log(plus[4352]/minus[4352])-2*c*x[4352]/(mean2-c*c))<1.e-11
    def clean(x):
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list): return [clean(v) for v in x]
        if isinstance(x,(float,np.floating)): return round(float(x),9)
        return x
    return clean({"mixed_graph_base_cycle_and_max_displacement_mismatch":common_energy_test(),
                  "warm_anchor_T":warm_t, "warm_anchor_template_coordinate_low_centre_high":anchors,
                  "warm_anchor_linear_Tc_lowY_centre_highY":theta,"other_nine":values,
                  "retrospective_y_interval_overlap_out_of_nine":{"dynamic_shape":shape_overlap,"local_curvature":curvature_overlap},
                  "any_single_scale_constraints":{"largest_lower_bound":left[0],"from_T_lower":left[2],
                        "smallest_upper_bound":right[1],"from_T_upper":right[2],
                        "common_scale_exists_with_quoted_y_intervals":bool(left[0]<=right[1])},
                  "source_5d_estimated_amplitude_over_sqrt_T_min_max":[min(amp_over_sqrtT),max(amp_over_sqrtT)],
                  "source_4a_fit_minus_geometric_estimate_GHz":((fit-geom)*1.e-9).tolist(),
                  "source_4a_published_error_intervals_overlap_count":5,
                  "lowest_T_conditional_on_full_shape_fit":{"T":rows[-1,0], "Tc":theta_p,"r":r,
                     "population_position_rho_squared":rho_squared,"position_excess_kurtosis":kurt,
                     "rms_spectral_frequency_in_bare_units":1/math.sqrt(1+r),
                     "local_curvature_frequency_in_bare_units":math.sqrt(1-r),
                     "position_width_in_bare_thermal_units":math.sqrt(1+r)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    path = HERE/"results.json"
    if parser.parse_args().check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("2267 source-table holdouts differ")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("2267 thermal-frequency holdouts and joint charge-position test checked")
