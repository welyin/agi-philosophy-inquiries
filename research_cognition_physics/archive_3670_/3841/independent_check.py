"""Two metal spheres, charge on test and voltage on source. SI unless marked."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
I = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))


def images(radius_left, radius_right, d, order):
    """Capacitance column for unit left voltage, zero right voltage."""
    q_left = np.full_like(d, radius_left)
    x_left = np.zeros_like(d)
    total_left = q_left.copy()
    total_right = np.zeros_like(d)
    for _ in range(order):
        q_right = -q_left * radius_right / (d - x_left)
        x_right = d - radius_right**2 / (d - x_left)
        total_right += q_right
        q_left = -q_right * radius_left / x_right
        x_left = radius_left**2 / x_right
        total_left += q_left
    cap = 4 * np.pi * I["epsilon0"]
    return cap*total_left, cap*total_right


def energy_coefficients(d, order):
    a, b = I["test_radius_model_m"], I["source_radius_m"]
    ct, cross = images(a, b, d, order)
    cs, cross_transpose = images(b, a, d, order)
    assert np.allclose(cross, cross_transpose, rtol=1e-13, atol=0)
    return np.array([.5/ct, -cross/ct, -.5*(cs-cross**2/ct)])


def harmonic_coefficients(n, order, finite_step=0.):
    phi = np.arange(n)*2*np.pi/n
    d = I["mean_spacing_m"] + I["peak_modulation_m"]*np.cos(phi)
    if finite_step:
        force = (energy_coefficients(d+finite_step,order) -
                 energy_coefficients(d-finite_step,order))/(2*finite_step)
    else:
        h = 1e-14
        force = energy_coefficients(d+1j*h,order).imag/h
    newton = I["G"]*I["ms_kg"]*I["mt_kg"]/d**2
    # Positive first coefficient when attraction peaks at closest separation.
    basis = np.stack([-2*np.cos(phi),2*np.cos(2*phi)]) / n
    force *= np.array([(1000*I["e"])**2, 1000*I["e"], 1.])[:,None]
    return (basis @ force.T)*1e15, (basis @ newton)*1e15


def identify(measure,q1,q2,v):
    plus1,minus1,zero1 = (measure(q1,u) for u in (v,-v,0))
    plus2,minus2 = (measure(q2,u) for u in (v,-v))
    odd1 = (plus1-minus1)/(2*v)
    odd2 = (plus2-minus2)/(2*v)
    c = (.5*(plus1+minus1)-zero1) / v**2
    b = (odd2-odd1)/(q2-q1)
    contact = (b*q1-odd1)/(2*c)
    zero2 = .5*(plus2+minus2)-c*v**2
    z1 = zero1 + b*q1*contact-c*contact**2
    z2 = zero2 + b*q2*contact-c*contact**2
    a = (z2-z1)/(q2*q2-q1*q1)
    return z1-a*q1*q1, a, b, c, contact


def evaluate():
    coeffs, grav = harmonic_coefficients(512,40)
    compare, g2 = harmonic_coefficients(1024,60,1e-8)
    assert np.allclose(grav,g2) and np.allclose(coeffs,compare,rtol=3e-7,atol=0)
    vals = np.array(I["charges_thousand_e"])
    errors = np.array(I["accuracy_thousand_e"])
    design = I["design"]
    q1,q2 = min(vals),max(vals)
    low,high = vals[1],vals[3]
    results=[]
    for k,(a,b,c) in enumerate(coeffs):
        bias = design["applied_bias_V"]
        contact = design["unknown_contact_example_V"]
        mass = grav[k]+design["unknown_charge_independent_background_fN"][k]
        def read(q,v):
            w=v-contact
            return mass + a*q*q + b*q*w + c*w*w
        independent_charge = design["holdout_charge_thousand_e"]
        found = identify(read,q1,q2,bias)
        base,aa,bb,cc,v0 = found
        held = base + aa*independent_charge**2 - bb*independent_charge*v0 + cc*v0**2
        assert np.allclose(found,[mass,a,b,c,contact],rtol=1e-9,atol=0)
        assert math.isclose(held,read(independent_charge,0.),rel_tol=1e-12)
        results.append({"harmonic":k+1,"gravity_fN":grav[k],
                        "q2_qV_V2_coeffs_fN_ke_V":list(coeffs[k]),
                        "image_force_low_q_fN":a*low**2,"image_force_high_q_fN":a*high**2,
                        "image_over_gravity_high_q":a*high**2/grav[k],
                        "five_read_recovered_neutral_response_fN":base,
                        "neutral_minus_gravity_fN":base-grav[k],
                        "frozen_new_charge_zero_bias_prediction_fN":held})
    return {"unshielded_design":results,"charge_squared_ratio_high_over_low":(high/low)**2,
            "ratio_range_charges_individually_within_listed_accuracy":
            [((high-errors[3])/(low+errors[1]))**2,((high+errors[3])/(low-errors[1]))**2]}


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=evaluate()
    dest=HERE/"independent_results.json"
    if args.check:
        assert agrees(result,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3841 mixed conductor harmonics, capacitance reciprocity and withheld charge verified")
