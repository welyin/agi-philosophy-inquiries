"""All-integer mean-energy lower certificates and a two-winding holdout."""

import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent
TARGET = F(4,5)
# Symmetric, finite wavefunctions. Integers are amplitudes on flux n=k*j,
# normalized only after the exact moment sums; no eigensolver is needed.
WITNESSES = {
    1: ("4.689516", ".99979977", ".99979979",
        [1000000000000,586801087280,189192661515,38673305104,4636053184,
         379957789,23052221,1026225,35550,995]),
    2: ("14.222157", "2.68416779", "2.68416780",
        [1000000000000,611268584562,177098763542,28619913636,2779123249,
         180708014,8429321,291682,7811,167]),
    3: ("28.514212", "5.02441966", "5.02441978",
        [1000000000000,623792439947,172011829085,25146530795,2227536064,
         131128558,5476927,170326,4091,78]),
}


def electric(n):
    return n*n + int(n % 3 != 0)


def positive_on_infinite_interval(k, coupling, threshold, positive_half=False):
    """Schur outer tail lower bound; exact rational pivots per residue."""
    boundary = 30
    begin = 1 if positive_half else -boundary
    outside_gap = (boundary+1)**2-coupling-threshold
    assert outside_gap > 0
    cross = coupling**2/(4*outside_gap)
    for residue in range(k):
        pivot = None
        for n in range(begin,boundary+1):
            if n % k != residue:
                continue
            correction = cross*int(n+k>boundary or (not positive_half and n-k<begin))
            value = electric(n)-threshold-correction
            if pivot is not None:
                value -= coupling**2/(4*pivot)
            assert value > 0
            pivot = value


def moments(amplitudes,k):
    norm = sum(v*v for v in amplitudes.values())
    return (F(sum(electric(n)*v*v for n,v in amplitudes.items()),norm),
            F(sum(v*amplitudes.get(n+k,0) for n,v in amplitudes.items()),norm))


def mean_budget(k):
    z,lower,upper,amps = WITNESSES[k]
    z,lower,upper = map(F,(z,lower,upper))
    threshold = lower-z*TARGET
    positive_on_infinite_interval(k,z,threshold)
    state = {k*j: amps[abs(j)] for j in range(1-len(amps),len(amps))}
    energy, visibility = moments(state,k)
    assert visibility >= TARGET and energy < upper
    shell = max(electric(n+i) for n in state for i in range(k+1))
    return state, (energy, visibility), {
        "mean_field_energy_infimum_interval": [float(lower),float(upper)],
        "upper_witness_visibility":round(float(visibility),12),
        "upper_witness_field_energy":round(float(energy),12),
        "sufficient_joint_energy_shell":shell,
        "rational_dual_multiplier":str(z),
    }


def approx_ground():
    q,(energy,first),_ = mean_budget(1)
    z,lower = map(F,WITNESSES[1][:2])
    threshold = lower-z*TARGET
    second_floor = F(54,100)
    # Removing the coordinate at zero is codimension one and leaves two
    # identical half-line operators. This certifies the spectral gap.
    positive_on_infinite_interval(1,z,second_floor,positive_half=True)
    gap = second_floor-threshold
    impurity = (1-z*TARGET-threshold)/gap
    q_impurity = (energy-z*first-threshold)/gap
    assert 0 <= q_impurity < impurity < F(61,1_000_000)
    r2q = moments(q,2)[1]
    radius = 2*(math.sqrt(float(impurity))+math.sqrt(float(q_impurity)))
    assert radius < .0158
    slack = (F(1,1000)+z*F(1,1000))/gap
    with_readout_errors = 2*(math.sqrt(float(impurity+slack))+math.sqrt(float(q_impurity)))
    assert with_readout_errors < .085
    c2 = F(-7,25)
    return {"orthogonal_population_max":round(float(impurity),12),
            "joint_density_after_embedding":"effective field obtained by tracing shell label",
            "exact_witness_r2":round(float(r2q),12),
            "safe_complex_disk_radius":.0158,
            "safe_disk_radius_if_mean_energy_le_1p001_and_real_first_ge_p799":.085,
            "same_W_twice_Pplus_interval_rounded_outward":[
                math.floor((1+float(c2)*(float(r2q)+.0158))/2*1e7)/1e7,
                math.ceil((1+float(c2)*(float(r2q)-.0158))/2*1e7)/1e7]}


def soft_adversaries():
    # Powers of zeta=e^{i pi/3}, expressed in the integral basis (1,zeta).
    zeta = [(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]
    fluxes = list(range(-4,6))
    result = []
    for positive, negative in [(2,3),(2,5)]:
        phases = [0]
        for j in range(9):
            phases.append(phases[-1]+(j==positive)-(j==negative))
        obs = []
        energy_by_arm = []
        for k in (0,1,2):
            coeffs = [zeta[(phases[i]-phases[i+k])%6] for i in range(10-k)]
            assert sum(v for _,v in coeffs)==0
            obs.append(F(sum(u for u,_ in coeffs),10))
            ef = F(sum(electric(n+k) for n in fluxes),10)
            eb = F(sum(50-electric(n+k) for n in fluxes),10)
            assert ef+eb == 50 and max(electric(n+k) for n in fluxes) <= 50
            energy_by_arm.append([str(ef),str(eb)])
        assert obs[1]==TARGET
        result.append({
            "initial_uniform_support":[-4,5], "phase_increment_addresses":[positive,negative],
            "r1":str(obs[1]),"r2":str(obs[2]),
            "electric_and_store_mean_after_0_1_2_windings":energy_by_arm,
            "same_W_each_time_plus":str((1-F(7,25)*obs[2])/2),
            "one_separate_end_rotation_plus":str((1+F(3,5)*obs[2])/2)})
    return result


def run():
    return {"target_abs_winding_overlap":"4/5",
            "energy_certificates":{str(k):mean_budget(k)[2] for k in WITNESSES},
            "unit_mean_energy_and_positive_one_step":approx_ground(),
            "same_energy_and_single_winding_counterparts":soft_adversaries()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    output = HERE/"independent_results.json"
    data = run()
    if args.check:
        if json.loads(output.read_bytes()) != data:
            raise SystemExit("Soft energy certificate differs.")
    else:
        output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("1834 independent",hashlib.sha256(output.read_bytes()).hexdigest()[:12])
