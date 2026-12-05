"""Two moving absorbers and the ordinary, linear memory of their final merger."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(round_number):
    return json.loads((next(HERE.parent.parent.glob("archive_*/" + str(round_number))) / "results.json").read_bytes())


def combine(*legs):
    return tuple(map(sum, zip(*legs)))


def invariant(leg):
    e, p = leg
    return e*e - p*p


def projected(legs, mu):
    return (1-mu**2) * sum(p*p/(e-mu*p) for e,p in legs)


def fragmentation(first, second, mu):
    e1,p1 = first
    e2,p2 = second
    e,p = combine(first, second)
    value = (1-mu**2) * (p1*e2-p2*e1)**2 / ((e1-mu*p1)*(e2-mu*p2)*(e-mu*p))
    assert value == projected([first,second],mu) - projected([(e,p)],mu)
    return value


def velocity_box(positive, negative, v, mu):
    # Positive ratios are recast in terms of two quadratic-polynomial values.
    error = F(1,10000)
    yp = (1-mu**2)/(positive*(1-mu*v))
    ym = (1-mu**2)/(negative*(1+mu*v))
    def bounds(y):
        return y*(1-error)/(1+error), y*(1+error)/(1-error)
    ap,bp = bounds(yp)
    am,bm = bounds(ym)
    slo,shi = (am-bp)/(2*mu), (bm-ap)/(2*mu)
    plo,phi = (am+ap-2)/(2*mu*mu), (bm+bp-2)/(2*mu*mu)
    dlo,dhi = slo**2-4*phi, shi**2-4*plo
    assert 0 < dlo < dhi and slo > 0
    small = [(float(slo)-math.sqrt(dhi))/2,(float(shi)-math.sqrt(dlo))/2]
    large = [(float(slo)+math.sqrt(dlo))/2,(float(shi)+math.sqrt(dhi))/2]
    assert small[0] < 1/4 < small[1] < large[0] < 3/7 < large[1]
    return {"response_curvature_values_plus_minus":[str(yp),str(ym)],
            "relative_error_of_each_matched_angular_step":float(error),
            "outer_low_velocity": [math.floor(small[0]*1e6)/1e6,math.ceil(small[1]*1e6)/1e6],
            "outer_high_velocity":[math.floor(large[0]*1e6)/1e6,math.ceil(large[1]*1e6)/1e6]}


def run():
    old = load(1893)
    assert old["untrained_asymmetric_second_outgoing_p_nominal_and_band"][0] == 2.4
    ready = old["heat_carrier_ready_tag"][-1]
    m = F(str(load(1845)["receiver_mass"]))
    incoming = [(F(5),F(4)),(F(1),F(0))]
    outgoing = [(F(17,5),F(8,5)),(F(13,5),F(12,5))]
    assert combine(*incoming) == combine(*outgoing) == (6,4)
    assert [invariant(x) for x in outgoing] == [9,1]
    catch = [(e+m,p) for e,p in outgoing]
    total = combine(*catch)
    assert total == (12,4) and [invariant(x) for x in catch] == [F(192,5),F(128,5)]
    # Events in one freely falling inertial laboratory; the slow incident A
    # crosses the loaded B transparently before its own absorption.
    ta,xa,tb,xb = F(34),F(16),F(13,12),F(1)
    va,vb = (p/e for e,p in catch)
    tf = (xa-va*ta-xb+vb*tb)/(vb-va)
    xf = xa + va*(tf-ta)
    crossing = (xb-vb*tb)/(outgoing[0][1]/outgoing[0][0]-vb)
    assert tb < crossing < ta < tf and (tf,xf) == (39,F(69,4))
    times = [(F(0),F(0)),(tb,xb),(ta,xa),(tf,xf)]
    angles = [F(0), F(1,2), -F(1,2)]
    steps = {}
    stages = [incoming,outgoing,[outgoing[0],catch[1]],catch,[total]]
    for mu in angles:
        # Rest absorbers can be omitted numerically in this spacelike projection.
        levels = [projected(legs,mu) for legs in stages]
        changes = [b-a for a,b in zip(levels,levels[1:])]
        assert -changes[-1] == fragmentation(*catch,mu) > 0
        assert sum(changes) == projected([total],mu) - projected(incoming,mu)
        retarded = [t-mu*x for t,x in times]
        assert all(b-a >= F(7,12) for a,b in zip(retarded,retarded[1:]))
        steps[str(mu)]={"arrival_u_over_L":list(map(str,retarded)),
                        "scattering_B_capture_A_capture_fusion_steps":list(map(str,changes)),
                        "total_segment_ordinary_step":str(sum(changes))}
    central = fragmentation(*catch,angles[0])
    plus,minus = (fragmentation(*catch,mu)/central for mu in angles[1:])
    assert (central,plus,minus) == (F(2,21),F(72,55),F(8,17))
    g = [F(7,5),F(23,5)]
    coasting = [(e+mass,p) for (e,p),mass in zip(outgoing,g)]
    assert combine(*coasting) == total and sum(g) == 2*m
    for i in range(-32,33):
        mu = F(i,32)
        assert fragmentation(*coasting,mu) == 0 and fragmentation(*catch,mu) >= 0
    return {"upstream_heat_tag_per_original_preparation_only":ready,
            "emitted_to_caught_legs_E_p":[list(map(str,x)) for x in catch],
            "caught_mass_squares":list(map(str,map(invariant,catch))),
            "fused_E_p":list(map(str,total)),
            "fusion_rest_excitation":round(math.sqrt(invariant(total))-sum(
                math.sqrt(invariant(x)) for x in catch),11),
            "unloaded_A_transparent_crossing_t_over_L":str(crossing),
            "angles":steps, "fusion_step_ratios_to_perpendicular":list(map(str,(plus,minus))),
            "two_velocity_inversion":velocity_box(plus,minus,total[1]/total[0],F(1,2)),
            "same_budget_comoving_initial_receiver_masses":list(map(str,g))}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = json.dumps(run(),ensure_ascii=False,indent=2) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        if json.loads(target.read_bytes()) != json.loads(data):
            raise SystemExit("Stored results differ")
    else:
        target.write_bytes(data.encode("utf-8"))
    print("1899 complete capture and fusion",sha256(data.encode("utf-8")).hexdigest()[:12])
