"""Two finite energy ladders and a recorded, locally controlled feedback pulse."""
import argparse
import cmath
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def pulse(state, site, level_cap, with_feedback):
    result = defaultdict(complex)
    for key, amplitude in state.items():
        material = key[site]
        total = material + key[site + 2]
        sign = 1 - 2*key[0] if with_feedback else 1
        if total in (0, level_cap + 1):
            result[key] += amplitude
            continue
        for output in (0, 1):
            coefficient = -1 if material == output == 1 else 1
            if material != output:
                coefficient = sign
            final = list(key)
            final[site], final[site + 2] = output, total - output
            assert 0 <= final[site + 2] <= level_cap and sum(key) == sum(final)
            result[tuple(final)] += amplitude * coefficient / math.sqrt(2)
    return result


def trial(p, width, phi, phase_a, phase_b, branch, feedback):
    # width = number of occupied consecutive reference levels; edges have one buffer.
    state = {}
    for i in range(1, width + 1):
        for j in range(1, width + 1):
            pair = cmath.exp(1j * (i*phase_a + j*phase_b)) / width
            state[(0,1,i,j)] = pair * math.sqrt(p) * cmath.exp(-1j*phi)
            state[(1,0,i,j)] = pair * (-1j) * branch * math.sqrt(1-p)
    final = pulse(pulse(state, 0, width+1, False), 1, width+1, feedback)
    moments = [0.] * 6
    initial_mean = (width + 1)/2
    # Reading A after its pulse and keeping the result makes the two a values
    # incoherent. They never rejoin and all terminal counters below are diagonal.
    for (a,b,i,j), amplitude in final.items():
        prob = abs(amplitude)**2
        sample = (1, 1-a, 1-b, (1-2*a)*(1-2*b), i-initial_mean, j-initial_mean)
        for k, value in enumerate(sample):
            moments[k] += prob * value
    assert abs(moments[0] - 1) < 1e-12
    assert abs(moments[4] + moments[5] + 1 - moments[1] - moments[2]) < 1e-12
    return moments


def close(a, b):
    assert abs(a-b) < 2e-12, (a,b)


def rounded(x):
    return round(x, 10)


def report(p, width):
    nu = (width-1)/width
    amplitude = 2*math.sqrt(p*(1-p))
    records = {}
    for name, coherence in (("prepared_pair", 1.), ("unread_orthogonal_page", 0.)):
        def counts(phi, feedback, phase_a=0., phase_b=0.):
            rows = [trial(p,width,phi,phase_a,phase_b,s,feedback) for s in (1,-1)]
            return [(1+coherence)/2*x + (1-coherence)/2*y for x,y in zip(*rows)]
        c0, c90 = [counts(phi,False)[3] for phi in (0,math.pi/2)]
        close(c0, 0.)
        close(c90, coherence*nu**2*amplitude)
        phi = math.pi/3
        prediction = p-.5 + .5*(c0*math.cos(phi) + c90*math.sin(phi))
        actual = counts(phi,True)
        close(actual[1], .5)
        close(actual[4], .5-p)
        close(actual[5], prediction)
        for common in (.123, 1.7, 4.1):
            close(counts(phi, True, common, common)[5], prediction)
        independent_phase = sum(counts(phi,True,0.,j*math.pi/2)[5] for j in range(4))/4
        close(independent_phase, p-.5)
        records[name] = {
            "calibration_C0_Cquarter": list(map(rounded, (c0,c90))),
            "blind_predicted_measured_B_energy_collected_over_gap": list(map(rounded,(prediction,actual[5]))),
            "blind_A_energy_collected_and_total_collected_over_gap": list(map(rounded,(actual[4],actual[4]+actual[5]))),
            "independent_reference_phase_average_B_collected": rounded(independent_phase),
        }
    amplitude_energy = nu**2*math.sqrt(p*(1-p))
    gamma = .6
    p_guess = (1+math.sqrt(1-4*p*(1-p)*gamma**2))/2
    close((2*p_guess-1)**2 + (2*gamma*amplitude_energy/nu**2)**2, 1.)
    return {"baseline_A_ground": rounded(p), "occupied_levels_each_reference": width,
            "time_phase_contrast_ideal_visibility_factor": rounded(nu**2), "trials": records,
            "at_record_overlap_point6_full_record_optimum_guess": rounded(p_guess),
            "at_record_overlap_point6_B_modulation_amplitude_over_gap": rounded(gamma*amplitude_energy)}


def calculate():
    cfg = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
    beta_gap = cfg["beta"] * cfg["single_gap"]
    p = 1/(1+math.exp(-beta_gap))
    return {"same_main_beta_times_gap": beta_gap, "reference_drift": "common phase twirl allowed",
            "local_A_static_susceptibility_times_gap": rounded((2*p-1)/2),
            "same_temperature_finite_experiment": report(p,3), "rational_source_comparison": report(.75,3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, ensure_ascii=False) + "\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if args.check:
        if out.read_bytes() != data:
            raise SystemExit("independent results differ")
    else:
        out.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
