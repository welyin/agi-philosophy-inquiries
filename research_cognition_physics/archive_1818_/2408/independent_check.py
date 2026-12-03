"""Compare independent thermodynamic extensions of the same measured peel receipts."""
import argparse
from decimal import Decimal as D
import hashlib
import json
from pathlib import Path


def results():
    # Goldfarb and Farris, Table II. Work supplied and heat released per projected area.
    rows = [(D(660), D(310)), (D(800), D(750))]
    temperatures = [D(280), D("298.15"), D(320)]
    surface_enthalpy = D("0.25")
    models = []
    for entropy in (D("-0.0004"), D("0.0004")):
        states = []
        for temp in temperatures:
            free = surface_enthalpy - temp * entropy
            assert free > 0 and free + temp * entropy == surface_enthalpy
            for work, heat in rows:
                stored = work - heat - surface_enthalpy
                assert stored >= 0 and work - (free + stored) == heat + temp * entropy
                assert heat / temp + entropy > 0
            states.append({"T_K": str(temp), "free_J_per_m2": str(free)})
        models.append({"surface_entropy_J_per_m2K": str(entropy), "states": states})
    # A change of endpoint at fixed T and p with a matching reverse path.
    temp = temperatures[1]
    lower, upper = D("0.12"), D("0.38")
    interval = [(surface_enthalpy-upper)/temp, (surface_enthalpy-lower)/temp]
    assert interval[0] < D("-0.0004") < D("0.0004") < interval[1]
    scaled = D(12)*D(120)/D(63)
    assert abs(scaled - D(23)) < D("0.2")
    return {"measured_internal_energy_remainders_J_per_m2": [int(w-q) for w,q in rows],
            "constructed_bulk_stores_J_per_m2": [str(w-q-surface_enthalpy) for w,q in rows],
            "equal_calorimetry_models": models,
            "synthetic_isothermal_work_bracket_J_per_m2": [str(lower),str(upper)],
            "synthetic_entropy_bracket_J_per_m2K": [round(float(x),9) for x in interval],
            "residual_elastic_scale_J_per_m2_at_120um_from_63um": round(float(scaled),6),
            "published_approximate_elastic_scale_J_per_m2_at_120um":23}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    verify = cli.parse_args().check
    payload = (json.dumps(results(), ensure_ascii=False, indent=2)+"\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if verify or target.exists():
        if target.read_bytes() != payload:
            raise ValueError("Peel comparison differs from saved results")
    else:
        with target.open("xb") as out:
            out.write(payload)
    print("2408 independent", hashlib.sha256(payload).hexdigest()[:12])
