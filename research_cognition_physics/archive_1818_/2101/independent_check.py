"""Transfer the charged cascade analyser between two measured production resonances."""
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent

def signed_moment(analyser, anisotropy, phase):
    return analyser*math.sqrt(1-anisotropy**2)*math.sin(phase)/(2*(3+anisotropy))

def run():
    # BESIII PRL 136,201802 Table I; PRD 106,L091101 Table I. Signed Xi-, not CP averages.
    first, second = -0.3813, -0.344
    a, phase = 0.693, 0.667
    width_1, width_2 = 0.0026+0.0005, 0.025+0.007
    needed = abs(first-second)/(width_1+width_2)
    assert 1 < needed < 1.1
    prediction = signed_moment(first,a,phase)
    inferred = signed_moment(second,a,phase)
    # Signed t integral checked by exact primitive u=1-t^2. An isotropic
    # decay for the first daughter sends the signed azimuthal count to 0.
    angular_integral = (2/3)/(2*(1+a/3))
    assert math.isclose(prediction, first*math.sqrt(1-a*a)*math.sin(phase)*angular_integral/2)
    # Bound the separately reported errors by their sums, without assuming fit covariances.
    da = 0.048+0.049
    dp = 0.111+0.058
    vals = [signed_moment(x,y,z) for x in (first-width_1,first+width_1)
            for y in (a-da,a+da) for z in (phase-dp,phase+dp)]
    assert max(vals) < 0
    return dict(source_alpha=first, other_resonance_alpha=second, equal_alpha_min_width_factor=round(needed,7),
                signed_moment_with_transferred_decay=round(prediction,8),
                signed_moment_with_local_fit=round(inferred,8),
                interval_from_source_and_production_parameter_boxes=[round(min(vals),8), round(max(vals),8)])

if __name__=="__main__":
    out=HERE/"independent_results.json"
    result=run()
    if "--check" in sys.argv:
        assert json.loads(out.read_bytes())==result
    else:
        with out.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    print("2101 independent production and first-daughter count",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
