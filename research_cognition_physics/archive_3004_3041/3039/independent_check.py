"""Two-ion mechanical invariants and a local shelving read with a phase reference."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def modes(r,gamma,off=-1):
    k = np.array([[1+gamma,off*gamma],[off*gamma,1+gamma]])
    return np.linalg.eigh(k/np.sqrt(np.outer([1.,r],[1.,r])))


def branches(r,fmin,fmax):
    tr = r/(1+r)**2*(fmax/fmin+fmin/fmax)**2
    return tr-1-np.sqrt(tr*(tr-1)),tr-1+np.sqrt(tr*(tr-1))


def calculate():
    src = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    mg = src["mg_neutral_u"]-src["electron_u"]
    single,width = src["mg_single_MHz_2015"]
    boxes = [(single-width,single+width)]
    separate = {}
    coefficients = []
    for label,mass in src["calcium_neutral_u"].items():
        r = (mass-src["electron_u"])/mg
        eig,vec = modes(r,1)
        rev,u = modes(r,1,1)
        assert np.allclose(eig,rev) and np.allclose(abs(vec),abs(u))
        coeff = np.sqrt(eig[0])
        coefficients.append((label,coeff))
        obs,err=src["mixed_low_MHz_2015"][label]
        box=((obs-err)/coeff,(obs+err)/coeff)
        boxes.append(box)
        separate[label]={"predicted_low_MHz":single*coeff,"data_kHz_residual":1000*(single*coeff-obs),
                         "single_frequency_compatible_box":list(box)}
    # Inflate all five printed halfwidths by the SAME factor with ONE common scale.
    def allowed(scale):
        lower,upper=single-width*scale,single+width*scale
        for label,coeff in coefficients:
            obs,err=src["mixed_low_MHz_2015"][label]
            lower=max(lower,(obs-scale*err)/coeff)
            upper=min(upper,(obs+scale*err)/coeff)
        return lower,upper
    left,right=0.,3.
    for _ in range(56):
        middle=(left+right)/2
        a,b=allowed(middle)
        if a<=b:
            right=middle
        else:
            left=middle
    r=(src["calcium_neutral_u"]["40"]-src["electron_u"])/mg
    old=src["wan_2014"]
    lower_line,upper_line=old["low_MHz"],old["high_MHz"]
    g0,g1=branches(r,lower_line,upper_line)
    gamma_a=branches(r,lower_line+.005,upper_line-.005)
    gamma_b=branches(r,lower_line-.005,upper_line+.005)
    model_rows={}
    for j,g in enumerate((g0,g1)):
        lo,hi = sorted((gamma_a[j],gamma_b[j]))
        # Rayleigh monotonicity in gamma for K=kI+gamma*k*d*d^T.
        scale_lo=(lower_line-.005)/np.sqrt(modes(r,hi)[0][0])
        scale_hi=(lower_line+.005)/np.sqrt(modes(r,lo)[0][0])
        model_rows[["stable_negative","positive"][j]]={
            "gamma":g,"ratio_rounding_box":[lo,hi],"inferred_single_MHz":lower_line/np.sqrt(modes(r,g)[0][0]),
            "single_rounding_box_MHz":[scale_lo,scale_hi]}
    assert model_rows["stable_negative"]["single_rounding_box_MHz"][0]>3.7
    # Signed coherent kicks. Jointly calibrated conditional gates, not random absorptions.
    min_amplitude,max_amplitude,phase,nbar=.75,.85,.10,.10
    strong=2*min_amplitude*np.cos(phase/2)
    weak_sq=(max_amplitude-min_amplitude)**2+4*max_amplitude**2*np.sin(phase/2)**2
    true_low=1-np.exp(-strong**2/(1+nbar))
    true_high=1-np.exp(-weak_sq)/(1+nbar)
    shelf_low=.8*true_low-.025
    shelf_high=true_high+.15*(1-true_high)+.025
    assert shelf_low>shelf_high
    return {"2015_shared_Mg_scale":{"species":separate,"intersection_at_one_published_width":list(allowed(1)),
                "smallest_common_width_multiplier":right,"unique_scale_at_threshold_MHz":sum(allowed(right))/2,
                "isotope_only_unconstrained_by_Mg":[max(x[0] for x in boxes[1:]),min(x[1] for x in boxes[1:])]},
            "2014_doublet_inversion":model_rows,
            "new_referenced_shelving":{"Ca_and_Mg_coherent_amplitudes_and_phase_bound":[min_amplitude,max_amplitude,phase],
                "initial_thermal_mean_bound":nbar,"conditional_transfer_lower":.8,"false_ground_shelving_upper":.15,
                "absolute_reading_halfwidth":.025,"add_shelf_lower":shelf_low,
                "subtract_shelf_upper":shelf_high,"gap":shelf_low-shelf_high}}


def validate(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            validate(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=1.e-10,atol=2.e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    option=p.add_mutually_exclusive_group()
    option.add_argument("--write",action="store_true")
    option.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    file=Path(__file__).with_name("independent_results.json")
    if args.write:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        validate(result,json.loads(file.read_text(encoding="utf-8")))
        print("3039 common scale, doublet branches and polarity-sensitive shelving OK")
