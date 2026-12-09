"""Recompute raw-photon holdouts from two independent target campaigns, in eV."""
import argparse
import json
from math import hypot
from pathlib import Path


EV_U = 931494013.0  # Belgya et al., p.1076
CL_MASS = (35.9, 36.1)  # broad enclosing interval, including excited daughters, u
CL = {
    "517": (517069.64, .23), "786": (786295.74, .34),
    "788": (788421.81, .33), "1165": (1164856.51, .53),
    "1951": (1951125.2, 1.1), "6111": (6110977.6, 5.1),
    "7414": (7414080., 20.), "7790": (7790416., 29.),
}
SI = [(3538966.3, 1.6), (4933946.3, 4.)]
S = [(840974.08, .28), (2379557.6, 1.1), (5420525.5, 2.3)]
D = (2223248.44, .44)
DM_SI = (.00670861569, .00000000047)
DM_S = (.00688901053, .00000000050)


def recoil(photon, mass_u):
    m = mass_u * EV_U
    return photon * photon / (hypot(m, photon) + m)


def transition(photon, mass_u, standard):
    return photon + standard * recoil(photon, mass_u)


def photon(energy, mass_u, standard):
    if standard not in (0., 1.):
        if standard < 0:
            raise ValueError("This inversion assumes nonnegative recoil strength")
        low, high = 0., energy
        for _ in range(60):
            mid = (low + high) / 2.
            if transition(mid, mass_u, standard) < energy:
                low = mid
            else:
                high = mid
        return (low + high) / 2.
    x = energy / (mass_u * EV_U)
    return energy * (1. + .5 * x) / (1. + x) if standard else energy


def edge(item, sign, widths):
    return item[0] + sign * widths * item[1]


def si_s(sign, widths, standard):
    # Monotone photon intervals; mass widths independently encompass charge and excitation.
    def ms(center, width, direction):
        return center + (sign * direction * width if widths else 0.)

    ratio = edge(DM_S, sign, widths) / edge(DM_SI, -sign, widths)
    si = sum(transition(edge(i, sign, widths), ms(28.9765, .012, -1), standard) for i in SI)
    slow = sum(transition(edge(i, -sign, widths), ms(32.97146, .012, 1), standard) for i in S[:2])
    d = transition(edge(D, -sign, widths), ms(2.01410, .001, 1), standard)
    return photon(ratio * si + (1. - ratio) * d - slow, ms(32.97146, .012, 1), standard)


def chlorine(source, subtract, sign, widths, standard):
    lo, hi = CL_MASS if widths else (36., 36.)
    m_in, m_out = (lo, hi) if sign > 0 else (hi, lo)
    known = sum(transition(edge(CL[i], sign, widths), m_in, standard) for i in source)
    known -= sum(transition(edge(CL[i], -sign, widths), m_out, standard) for i in subtract)
    return photon(known, m_out, standard)


def compare(observed, predict):
    result = {}
    for label, enabled in (("free_daughter", True), ("zero_recoil", False)):
        central = predict(1, 0, enabled)
        boxes = {}
        for n in (1, 2, 5):
            low, high = (predict(s, n, enabled) for s in (-1, 1))
            boxes[str(n)] = [round(edge(observed, -1, n) - high, 6),
                             round(edge(observed, 1, n) - low, 6)]
        result[label] = {"predicted_eV": round(central, 6),
                         "observed_minus_predicted_eV": round(observed[0] - central, 6),
                         "residual_boxes_eV": boxes}
    return result


def calculate():
    out = {"silicon_to_sulfur": compare(S[-1], si_s)}
    # Separate transfer experiment: consume the sulfur line to train k, leave every Cl line untouched.
    ratio = DM_S[0] / DM_SI[0]
    def si_s_residual(strength):
        si_total = sum(transition(p[0], 28.9765, strength) for p in SI)
        s_total = sum(transition(p[0], 32.97146, strength) for p in S)
        return s_total - ratio * si_total + (ratio - 1.) * transition(D[0], 2.0141, strength)
    k_transfer = -si_s_residual(0.) / (si_s_residual(1.) - si_s_residual(0.))
    transfer = {"nominal_recoil_strength_from_Si_and_S": round(k_transfer, 9)}
    for named, source, subtract in (("1951", ["786", "1165"], []),
                                     ("7414", ["6111", "517", "1951"], ["1165"]),
                                     ("7790", ["6111", "517", "1951"], ["788"])):
        def predict(sign, widths, enabled):
            return chlorine(source, subtract, sign, widths, enabled)
        out["chlorine_" + named] = compare(CL[named], predict)
        transfer[named + "_observed_minus_prediction_eV"] = round(
            CL[named][0] - predict(1, 0, k_transfer), 6)
    for key, row in out.items():
        assert not (row["zero_recoil"]["residual_boxes_eV"]["5"][0] <= 0 <=
                    row["zero_recoil"]["residual_boxes_eV"]["5"][1]), key
        assert (row["free_daughter"]["residual_boxes_eV"]["2"][0] <= 0 <=
                row["free_daughter"]["residual_boxes_eV"]["2"][1]), key
    out["separate_SiS_to_Cl_transfer_at_central_inputs"] = transfer
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--check", action="store_true")
    cmd.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().with_name("independent_results.json")
    result = calculate()
    if args.write:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != result:
        raise SystemExit("Stored independent results disagree")
    print("3040 independent four raw-line predictions verified.")
