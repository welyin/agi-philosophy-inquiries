"""Compare a held-out cart recoil to the independently sealed 2077 spectrum."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mixed(values):
    return values["00"] + values["11"] - values["01"] - values["10"]


def kick(rest, initial, q):
    # Rationalized difference of two total energies, including a negative transfer.
    return (q*q + 2*initial*q) / (math.hypot(rest, initial+q) + math.hypot(rest, initial))


def around(center, width):
    return center-width, center+width


def positive_product(a, b):
    assert min(a+b) > 0
    return a[0]*b[0], a[1]*b[1]


def divide(a, b):
    assert min(b) > 0
    v = [x/y for x in a for y in b]
    return min(v), max(v)


def add(a, b):
    return a[0]+b[0], a[1]+b[1]


def sub(a, b):
    return a[0]-b[1], a[1]-b[0]


def scale(a, x):
    return tuple(sorted((a[0]*x, a[1]*x)))


def mass_box(q1, q2, dp, dm):
    # q1,q2 are independently measured positive impulse magnitudes.
    def sq(x):
        return positive_product(x, x)
    num = add(positive_product(q2, sub(sq(q1), sq(dp))),
              positive_product(q1, sub(sq(q2), sq(dm))))
    den = scale(add(positive_product(q2, dp), positive_product(q1, dm)), 2)
    energy = divide(num, den)
    def direction(q, d):
        return sub(divide(positive_product(d, add(scale(energy, 2), d)), q), q)
    momentum = scale(sub(direction(q1, dp), direction(q2, dm)), 0.25)
    assert momentum[0] > 0  # the finite example, not needed in the exact inversion
    mass = sub(sq(energy), sq(momentum))
    return tuple(math.sqrt(x) for x in mass), momentum


def box_mix(box):
    return sub(add(box["00"], box["11"]), add(box["01"], box["10"]))


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    book = json.loads((HERE/cfg["previous_stop_spectrum"]).read_bytes())
    labels = cfg["order"]
    binding = {s: book["passive_and_pulsed"][s]["energy_over_g"] for s in labels}
    j = mixed(binding)
    assert abs(j-book["mixed_energy_difference_over_g"]) < 3e-11
    floor, l, r, pair = cfg["empty_cart_terms"]
    add_mass, al, ar = cfg["added_terms"]
    k = cfg["load_seat_stiffness"]
    u,v = cfg["load_seat_strokes"]
    empty, seat, loaded = {}, {}, {}
    for s in labels:
        a,b = map(int,s)
        empty[s] = floor+l*a+r*b+pair*a*b
        seat[s] = add_mass+al*a+ar*b+k*(u*a+v*b)**2/2
        loaded[s] = empty[s]+binding[s]+seat[s]
    assert abs(mixed(seat)-k*u*v) < 1e-12
    p0 = cfg["initial_longitudinal_pc_example"]
    q1,q2 = cfg["kick_pc"]
    dq = cfg["kick_pc_absolute_error"]
    de = cfg["recoil_energy_absolute_error"]

    arms, empty_box, trained = {}, {}, {}
    for name, data in [("empty", empty),("loaded", loaded)]:
        for s in labels:
            q = q2 if name=="loaded" and s=="11" else q1
            dp,dm = (kick(data[s],p0,signed) for signed in (q,-q))
            box, pbox = mass_box(around(q,dq),around(q,dq),around(dp,de),around(dm,de))
            single, pinv = mass_box((q,q),(q,q),(dp,dp),(dm,dm))
            assert abs(single[0]-data[s]) < 1e-10 and abs(pinv[0]-p0) < 1e-10
            assert box[0] < data[s] < box[1]
            arms[name+"_"+s] = dict(q=q, signed_energy=[dp,dm], rest_box=box, initial_pc_box=pbox)
            if name=="empty":
                empty_box[s]=box
            elif s!="11":
                trained[s]=box
            else:
                blind=box
    jfix = k*u*v
    predicted = sub(add(add(trained["01"],trained["10"]),box_mix(empty_box)),trained["00"])
    predicted = add(predicted, around(j+jfix, cfg["mixed_binding_spectroscopy_absolute_error"]
                    +cfg["mixed_load_correction_absolute_error"]
                    +cfg["unresolved_boundary_and_transverse_mixed_error"]))
    corrected = sub(sub(box_mix({**trained,"11":blind}),box_mix(empty_box)),
                    around(jfix, cfg["mixed_load_correction_absolute_error"]
                           +cfg["unresolved_boundary_and_transverse_mixed_error"]))
    assert corrected[1]<0 and predicted[0]<loaded["11"]<predicted[1]
    # Same three fitted loaded stops; the interaction carries no extra translational mass.
    null_rest = loaded["11"]-j
    assert predicted[1]<null_rest
    amp=cfg["dispersion_correction_amplitude"]
    # Optional raw-energy hold-out only when an independent entrance monitor
    # certifies the common entrance momentum. The mass hold-out needs no such match.
    same_p=arms["empty_00"]["initial_pc_box"]
    raw_windows=[]
    for sign in (1,-1):
        candidates=[kick(rest,p,sign*q) for rest in predicted for p in same_p
                    for q in around(q2,dq)]
        raw_windows.append([min(candidates)-de,max(candidates)+de])
    def shift(p):
        return amp*(1-math.cos(2*math.pi*p/q1))
    for p in [0,p0,-1.2,4.3]:
        for sign in (-1,1):
            assert abs(shift(p+sign*q1)-shift(p)) < 1e-13
    shift2=[shift(p0+s*q2)-shift(p0) for s in (1,-1)]
    # Counterpropagating light exchanges. These are external meter settings
    # in the laboratory, derived from the predicted hold-out transfers.
    optical=[]
    for signed_energy in arms["loaded_11"]["signed_energy"]:
        incoming=(q2+signed_energy)/2
        outgoing=(q2-signed_energy)/2
        assert incoming>0 and outgoing>0
        assert abs(incoming-outgoing-signed_energy)<1e-12
        assert abs(incoming+outgoing-q2)<1e-12
        optical.append([incoming,outgoing])
    alt_box,_=mass_box(around(q2,dq),around(q2,dq),
                       around(kick(loaded["11"],p0,q2)+shift2[0],de),
                       around(kick(loaded["11"],p0,-q2)+shift2[1],de))
    assert alt_box[1]<predicted[0]
    si=cfg["SI_example"]
    delta_joule=j*si["gap_eV"]*si["J_per_eV"]
    c=si["c_m_per_s"]
    beta2=(si["speed_m_per_s"]/c)**2
    sens=-beta2/(1+math.sqrt(1-beta2))
    signal=delta_joule*sens
    return dict(binding_over_g=binding, binding_mixed_over_g=j,
                empty_and_extra_seat_mixed=[mixed(empty),jfix],
                rest_grid_example={"empty":empty,"loaded":loaded},
                measured_ports_example=arms,
                blind_11_predicted_rest_box=predicted,blind_11_measured_model_box=blind,
                corrected_mixed_recoil_box=corrected,
                blind_signed_energy_if_entrance_pc_matched=raw_windows,
                zero_coupling_competitor=dict(rest_11=null_rest,signed_recoils=[
                  kick(null_rest,p0,s*q2) for s in (1,-1)]),
                periodic_competitor_second_recoil_offset=shift2,
                blind_counterpropagating_input_output_light_energies=optical,
                periodic_competitor_effective_rest_box=alt_box,
                closed_cart_battery_mixed=-mixed(loaded)+mixed(empty),
                SI_order=dict(mass_difference_kg=delta_joule/c**2,
                   relative_to_complete_cart=delta_joule/(si["cart_kg"]*c**2),
                   recoil_shift_J=signal,recoil_frequency_equivalent_Hz=signal/si["h_J_s"],
                   relative_to_nominal_kinetic=signal/(0.5*si["cart_kg"]*si["speed_m_per_s"]**2)))


def rounded(obj):
    if isinstance(obj, float):
        return float(format(obj, ".11g"))
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [rounded(v) for v in obj]
    return obj


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=rounded(compute())
    raw=json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False)+"\n"
    dest=HERE/"results.json"
    if args.check:
        assert json.loads(dest.read_bytes())==result,"Stored results differ"
    else:
        dest.write_bytes(raw.encode())
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
