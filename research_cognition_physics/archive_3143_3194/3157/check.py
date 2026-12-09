"""Check projected current blocks and Wilson-line sectors of a heterotic joining vertex."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent


def covering_block(first, second, cutoff):
    z, w = first**2, second**2
    # Each lifted weight-one current contributes 1/(2t). Unit two-point normalization.
    same = F(1, 4*first*second*(first-second)**2)
    crossed = F(-1, 4*first*second*(first+second)**2)
    mean_z, mean_w = F(-1, 16*z*z), F(-1, 16*w*w)
    flat = F(1, (z-w)**4)
    connected = same**2 + crossed**2
    full = connected + mean_z*mean_w
    assert same+crossed == F(1, (z-w)**2)
    assert connected/flat == 1+F((z-w)**2,8*z*w)
    # Independent radial check: B is the difference of two c=1 stress tensors.
    # Only the odd boson is in its twist primary, h=1/16.
    x = F(min(z,w),max(z,w))
    radial = sum((n*(n*n-1)*F(2,12)+2*n*F(1,16))*x**n
                 for n in range(1,cutoff+1))/((z*w)**2)
    relative_error = (connected-radial)/connected
    assert 0 < relative_error < F(1,10**13)
    return {"base_positions":[z,w], "same_sheet":str(same), "other_sheet":str(crossed),
            "uniform_probe_over_flat":str((same+crossed)*(z-w)**2),
            "invariant_composite_one_point":list(map(str,(mean_z,mean_w))),
            "full_two_point":str(full),"connected_two_point":str(connected),
            "connected_over_untwisted":str(connected/flat),
            "radial_relative_truncation_error":float(f"{float(relative_error):.4g}")}


def cycle_data(length, signs):
    result = {}
    for epsilon in (-1,1):
        first, second = [epsilon*s**length for s in signs]
        n_periodic = 16*int(first == 1)+16*int(second == 1)
        # Cylinder vacuum energy of 8 transverse real bosons and 32 real fermions.
        left_E = (8*F(-1,24) + n_periodic*F(1,24) + (32-n_periodic)*F(-1,48))/length
        mixed_sign = first*second
        result[str(epsilon)] = {
            "fermions":"".join("P" if s == 1 else "A" for s in (first,second)),
            "left_vacuum_energy":str(left_E),
            "mixed_bilinear_has_zero_mode_before_projection":mixed_sign == 1,
            "smallest_positive_mixed_frequency":str(F(1,length) if mixed_sign == 1 else F(1,2*length)),
        }
    return result


def compute(c):
    left = F(c["left_transverse_bosons"],16) + F(c["real_left_gauge_fermions"],32)
    right = F(c["right_transverse_bosons"],16) + F(1,2) + F(c["right_real_fermions"],16)
    assert left == right == F(3,2)
    cycles = {str(n):cycle_data(n,c["wilson_sign_first16_last16"]) for n in c["cycle_lengths"]}
    assert cycles["6"]["1"]["left_vacuum_energy"] == "1/6"
    assert cycles["6"]["-1"]["left_vacuum_energy"] == "-1/6"
    return {"round":c["round"], "interaction_weights":[str(left),str(right)],
            "two_interaction_current_blocks":[covering_block(a,b,c["radial_mode_cutoff"])
                           for a,b in c["positive_cover_insertion_positions"]],
            "signed_long_cycles":cycles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    values = compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    rendered = json.dumps(values,indent=2,ensure_ascii=False) + "\n"
    if args.check:
        if (HERE/"results.json").read_text(encoding="utf-8") != rendered:
            raise SystemExit("3157 results differ from the reconstruction")
        print("3157 current blocks, Virasoro modes and heterotic sectors OK")
    else:
        (HERE/"results.json").write_text(rendered,encoding="utf-8")


if __name__ == "__main__":
    main()
