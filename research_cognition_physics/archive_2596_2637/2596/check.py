"""Momentum-transfer phase, recoil visibility and blind direction tests on a heat-extended bar."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
QX, QY = math.pi / 66, math.pi / 88  # q/hbar in inverse length units
CX, CY = QX/2, QY/2
BASELINES = [(33,44), (-33,-44), (33,-44), (-33,44)]
SPECIES = {"neutral":{"weight":0.5,"phase":0.29},
           "charged":{"weight":0.8,"phase":-0.47}}


def dot(q, d):
    return q[0]*d[0]+q[1]*d[1]


def form(q):
    # Variances of the relative displacement of the two recoil cells.
    return math.exp(-2*(q[0]**2+q[1]**2))


def calibration(species, q):
    s=SPECIES[species]
    visibility=2*math.sqrt(s["weight"]*(1-s["weight"]))*form(q)
    return visibility*cmath.exp(1j*s["phase"])


def phasor(s, q, ensemble):
    return calibration(s,q)*sum(cmath.exp(1j*dot(q,d)) for d in ensemble)/len(ensemble)


def port(s, q, ensemble, phase):
    # One normalized, lossless two-arm interferometer. Missing launches are counted separately.
    return (1+(phasor(s,q,ensemble)*cmath.exp(-1j*phase)).real)/2


def read(s, q, ensemble):
    raw=complex(2*port(s,q,ensemble,0)-1,2*port(s,q,ensemble,math.pi/2)-1)
    return raw/calibration(s,q)


def rounded(x):
    return round(float(x),10)


def phase(z):
    return math.atan2(z.imag,z.real)


def xy(s, d):
    if s=="neutral":
        x=phase(read(s,(CX,0),[d]))/CX
        y=phase(read(s,(0,CY),[d]))/CY
    else:
        plus=phase(read(s,(CX,CY),[d]))
        minus=phase(read(s,(CX,-CY),[d]))
        x=(plus+minus)/(2*CX)
        y=(plus-minus)/(2*CY)
    return x,y


def certified_sum_phase(x,y):
    return cmath.exp(1j*(x+y))


def population_pair(s,q,ds):
    return [rounded(port(s,q,ds,p)) for p in (0,math.pi/2)]


def run():
    result = {}
    for d in ((30,40),(33,44)):
        coords = {s:xy(s,d) for s in SPECIES}
        assert max(math.dist(v,d) for v in coords.values()) < 1e-10
        predicted = certified_sum_phase(phase(read("neutral",(CX,0),[d])),phase(read("neutral",(0,CY),[d])))
        assert abs(predicted-read("charged",(CX,CY),[d])) < 1e-12
        result[str(d)] = {"neutral_inferred_xy":list(map(rounded,coords["neutral"])),
                          "charged_inferred_xy":list(map(rounded,coords["charged"])),
                          "inferred_length":rounded(math.hypot(*coords["charged"])),
                          "raw_neutral_x_two_ports":population_pair("neutral",(CX,0),[d]),
                          "raw_neutral_y_two_ports":population_pair("neutral",(0,CY),[d]),
                          "raw_charged_plus_two_ports":population_pair("charged",(CX,CY),[d]),
                          "raw_charged_minus_two_ports":population_pair("charged",(CX,-CY),[d])}
    ensembles = {"same_sign":BASELINES[:2], "opposite_sign":BASELINES[2:]}
    contrast = {}
    for name,ds in ensembles.items():
        joint = sum(cmath.exp(1j*QX*d[0])*cmath.exp(1j*QY*d[1]) for d in ds)/len(ds)
        assert abs(joint-read("charged",(QX,QY),ds)) < 1e-12
        assert abs(read("neutral",(QX,0),ds)) < 1e-12
        assert abs(read("neutral",(0,QY),ds)) < 1e-12
        contrast[name]={"normalized_same_specimen_neutral_composite_fringe":rounded(joint.real),
                        "charged_physical_bright_fraction_at_calibrated_phase":rounded(port("charged",(QX,QY),ds,SPECIES["charged"]["phase"])),
                        "raw_neutral_x_two_ports":population_pair("neutral",(QX,0),ds),
                        "raw_neutral_y_two_ports":population_pair("neutral",(0,QY),ds)}
    largest_phase=55*math.hypot(CX,CY)
    assert largest_phase < math.pi-0.02
    ticket_ok=(2**13-1)/(2**17-1)
    orbit = []
    q = 0.03
    count = 12
    for d in ((30,40),(33,44)):
        row = {}
        for s, zero in (("neutral",0.13),("charged",-0.42)):
            entries = []
            for j in range(count):
                angle=zero+2*math.pi*j/count
                transfer=(q*math.cos(angle),q*math.sin(angle))
                entries.append(read(s,transfer,[d]).real)
            observed = sum(entries)/count
            lo, hi = 45., 60.
            for _ in range(48):
                mid=(lo+hi)/2
                z=q*mid
                radial=sum((-z*z/4)**k/math.factorial(k)**2 for k in range(15))
                if radial > observed:
                    lo=mid
                else:
                    hi=mid
            row[s] = {"average_corrected_fringe":rounded(observed),"inferred_length":rounded((lo+hi)/2)}
            assert abs((lo+hi)/2-math.hypot(*d)) < 0.001
        orbit.append(row)
    alias_bound=2*1.8**count/math.factorial(count)
    derivative_bound=q*1.35*math.sin(1.8)/3.6
    return {"fixed_configuration":result, "opposite_orientation_ensembles":contrast,
            "independent_azimuth_origins_radial_lengths":orbit,
            "finite_angle_alias_upper_bound":rounded(alias_bound),
            "length_error_for_mean_fringe_error_0.002":rounded((alias_bound+0.002)/derivative_bound),
            "successful_4_unit_thermal_step":rounded(ticket_ok),
            "two_bright_fractions_per_initial_eligible_thermal_launch":[rounded(ticket_ok*port("charged",(QX,QY),ds,SPECIES["charged"]["phase"])) for ds in ensembles.values()],
            "common_recoil_characteristic_at_fine_diagonal":rounded(form((QX,QY))),
            "worst_coarse_diagonal_phase_with_radius_55":rounded(largest_phase),
            "max_vector_or_length_error_for_normalized_complex_noise_0.01":rounded(math.asin(0.01)*math.hypot(1/CX,1/CY))}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    body=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("2596 saved readouts differ")
    else:
        path.write_text(body,encoding="utf-8")
    print("2596 primary",hashlib.sha256(body.encode()).hexdigest()[:12])
