"""Check a translated emitter against complete outgoing electron and photon modes."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
HC = 1239.841984  # eV nm, rounded; hbar c uses a factor 2pi
MASS_ENERGY = 510998.95  # eV


def conditional_phase(cosine, loss, wavelength, displacement):
    kinetic = 200000.0
    initial_energy = MASS_ENERGY + kinetic
    initial_pc = math.sqrt(kinetic * (kinetic + 2 * MASS_ENERGY))
    photon = HC / wavelength
    transverse_pc = photon * math.sqrt(1 - cosine**2)
    final_pc_z = math.sqrt((initial_pc**2 - loss * (2 * initial_energy - loss))
                           - transverse_pc**2)
    electron_transfer = (loss * (2 * initial_energy - loss) + transverse_pc**2) / (
        initial_pc + final_pc_z)
    residual_pc = electron_transfer - photon * cosine
    return residual_pc, cmath.exp(2j * math.pi * residual_pc * displacement / HC)


def calculate():
    wavelength = 550
    photon = HC / wavelength
    step = 50  # nm, independent proposed scan setting
    rows = []
    for cosine in (0.8, -0.8):
        kick, phase = conditional_phase(cosine, photon, wavelength, step)
        rows.append(dict(cos_theta=cosine, residual_eV_over_c=round(kick, 9),
                         phase_rad=round(cmath.phase(phase), 9)))
    gap = rows[1]["residual_eV_over_c"] - rows[0]["residual_eV_over_c"]
    assert abs(gap - 1.6 * photon) < 2e-9
    # Use independently assigned non-identical electron loss and escaped photon energy.
    kicks = [conditional_phase(z, loss, wavelength, 0)[0]
             for z, loss in ((0.8, 2.5), (-0.8, 3.2))]
    weights = (0.4, 0.6)
    slope = sum(w * p for w, p in zip(weights, kicks))
    variable = 1e-4  # d/(hbar c) in 1/eV
    fringe = sum(w * cmath.exp(1j * variable * p) for w, p in zip(weights, kicks))
    variance = sum(w * (p - slope)**2 for w, p in zip(weights, kicks))
    assert abs(fringe.imag / variable - slope) < 1e-6
    assert abs((1 - abs(fringe)**2) / variable**2 - variance) < 1e-6
    return {"test_only": True, "displacement_nm": step, "angles": rows,
            "unequal_loss_examples_eV": [2.5, 3.2],
            "bucket_mean_residual_eV_over_c": round(slope, 9),
            "bucket_variance_eV2_over_c2": round(variance, 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(data):
            raise ValueError("Saved translated-source predictions differ")
    else:
        path.write_text(data, encoding="utf-8")
    print("2483 independent", hashlib.sha256(data.encode()).hexdigest()[:12])
