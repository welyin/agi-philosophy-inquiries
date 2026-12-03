"""Independent outgoing-port and public-record audit for the bright-stop collision."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = (2/3, 1/3)
DELTA = 2
G = 1


def velocity(kinetic):
    return math.sqrt(kinetic*(4-kinetic))


def amplitudes(energy):
    # Unit flux on the incident channel, occupied stop initially in its ground state.
    inv_v = [1/velocity(energy-i*DELTA) for i in (0,1)]
    contact = 1j*G/(1-1j*G*sum(w*u for w,u in zip(WEIGHTS, inv_v)))
    elastic = contact*WEIGHTS[0]*inv_v[0]
    up = contact*math.sqrt(math.prod(WEIGHTS)*math.prod(inv_v))
    total = abs(elastic)**2 + abs(1+elastic)**2 + 2*abs(up)**2
    assert math.isclose(total, 1, abs_tol=2e-14)
    return elastic, up


def compute():
    E = 3.
    r, s = amplitudes(E)
    t = 1+r
    elastic = abs(r)**2 + abs(t)**2
    inelastic = 2*abs(s)**2
    # Linear functional det((r,t), outgoing)/sqrt(elastic) defines the click arm.
    def hit(left, right):
        return abs(r*right-t*left)**2 / elastic
    good = hit(s, s)
    false_bright = hit(r,t)
    false_dark = hit(0,1)
    assert math.isclose(good, 1/16) and false_bright == 0
    assert math.isclose(false_dark, 1/8)
    left = abs(r)**2+abs(s)**2
    right = abs(t)**2+abs(s)**2
    odd_elastic = abs(r-t)**2/2
    ov2 = abs(r+t)**2/(2*elastic)
    helstrom = (1-math.sqrt(1-4*elastic*inelastic*ov2))/2
    mixed_f = .5
    posterior = mixed_f*good/(mixed_f*good+(1-mixed_f)*false_dark)
    # Time reverse uses a fresh ground-kinetic 1 packet and an initially raised stop.
    second_given_first_up = inelastic
    joint = good*second_given_first_up
    other_joint = (inelastic-good)*second_given_first_up
    assert math.isclose(joint, 1/144) and math.isclose(other_joint,7/1296)
    # Uniform finite-band certificate from |v^-1|' on both kinetic bands.
    h = .01
    vmin = math.sqrt(4-(1+h)**2)
    vmax = math.sqrt(4-(1-h)**2)
    derivative = (1+h)/vmin**3
    r_lip = G*WEIGHTS[0]*derivative*(1+G/vmin)
    false_cap = (r_lip*h)**2/elastic
    p1_floor = 2*G**2*math.prod(WEIGHTS)/vmax**2/(1+(G/vmin)**2)
    good_floor = p1_floor/(2*elastic)
    for i in range(301):
        e = E-h+2*h*i/300
        er, es = amplitudes(e)
        assert hit(er,1+er) <= false_cap+1e-15
        assert hit(es,es) >= good_floor-1e-15
    click_misid_cap = false_cap/(false_cap+good_floor)
    # Return of the entire initial pure train, including a dark/bright flag's reference.
    p = .5*inelastic
    physical_return = p*p+(1-p)**2
    return dict(model=dict(J=1, g=G, gap=DELTA, upper_weight=WEIGHTS[1],
                           incident_kinetic=E, admitted_root_yield=3/8),
                monochromatic=dict(elastic_left=[r.real,r.imag], elastic_right=[t.real,t.imag],
                    inelastic_total=inelastic, left_rate=left, right_rate=right,
                    rise_given_left=abs(s)**2/left, rise_given_right=abs(s)**2/right,
                    energy_blind_direction_guess_error=min(abs(r)**2,abs(s)**2)+min(abs(t)**2,abs(s)**2),
                    coherent_port_min_guess_error=helstrom, odd_elastic_absolute=odd_elastic,
                    no_false_bright_click=good, click_given_rise=good/inelastic,
                    click_if_dark=false_dark, rise_given_click_half_bright=posterior,
                    joint_public_click_and_second_gain=joint, joint_no_click_and_second_gain=other_joint,
                    second_gain_if_no_click=other_joint/(1-good),
                    public_click_per_ready_root=(3/8)*good),
                static_reader_over_continuous_band=dict(kinetic_interval=[E-h,E+h],
                    upper_elastic_false_per_admitted=false_cap,
                    lower_true_flag_per_admitted=good_floor,
                    upper_false_fraction_among_flags=click_misid_cap,
                    derivative_bound_elastic_amplitude=r_lip),
                inverse_with_physical_two_copy_energy_record=dict(
                    superposed_bright_dark_test_rise=p, full_return_with_pages=physical_return,
                    no_record_full_return=1, return_gap=1-physical_return))


def round_tree(a):
    if isinstance(a,dict):
        return {k:round_tree(v) for k,v in a.items()}
    if isinstance(a,list):
        return [round_tree(v) for v in a]
    if isinstance(a,float):
        return float(format(a,".11g"))
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = round_tree(compute())
    raw = (json.dumps(data,indent=2,sort_keys=True)+"\n").encode()
    dest = HERE/"independent_results.json"
    if args.check:
        assert json.loads(dest.read_bytes())==data, "Stored independent results differ"
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
