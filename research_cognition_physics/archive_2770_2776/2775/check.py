"""Compare source receipts with shell intersections on a supplied curved optical geometry."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(i):
    start, stop, a = i["start_radius"], i["end_radius"], i["station"]
    span = start-stop
    legacy = json.loads((HERE.parent/"../archive_1855_1892/1860"/"results.json").read_text(encoding="utf-8-sig"))
    energy = legacy["active_payment"]["inner_local"]
    assert energy == i["energy"]
    rows = []
    for q in i["background_profiles"]:
        # Independent test geometry f=1-q/r; affine normalisation dr/dlambda=-1.
        # Shell crossings use station emission and inversion of measured wavefront time.
        fa = 1-q/a

        def retarded(lam):
            return 2*(lam+q*math.log((start-q)/(start-lam-q)))

        def receipt_weight(lam):
            return (1+(lam/span)**2)*math.sqrt(fa)*2/(1-q/(start-lam))

        for name in ("front", "back"):
            source, local, lo, hi = 0, 0, 0, 0
            for beta, share in zip(i["packet_centers"], i[name], strict=True):
                lam = beta*span
                e = energy*share
                tau = math.sqrt(fa)*retarded(lam)
                left, right = 0., span
                for _ in range(60):
                    mid = (left+right)/2
                    if math.sqrt(fa)*retarded(mid) < tau:
                        left = mid
                    else:
                        right = mid
                recovered = (left+right)/2
                source += e*receipt_weight(recovered)
                # The same packet is measured in the static orthonormal frame
                # at the crossing; convert its energy to -p.k for the ingoing ray.
                f = 1-q/(start-lam)
                local_packet_energy = e*math.sqrt(fa/f)
                local += (1+beta**2)*2*local_packet_energy/math.sqrt(f)
                dl = i["bins_halfwidth"]*span
                lo += e*receipt_weight(lam-dl)
                hi += e*receipt_weight(lam+dl)
            assert abs(local-source) < 1e-15 and lo <= local <= hi
            rows.append({"q": q, "schedule": name, "total_payment": energy,
                         "opposite_sheet_energy": round(local, 12),
                         "from_source_clock": round(source, 12),
                         "finite_bin_enclosure": [round(lo, 12), round(hi, 12)]})
        assert rows[-1]["finite_bin_enclosure"][0] > rows[-2]["finite_bin_enclosure"][1]
    return {"round": 2775, "source": "1860 model payment; independent test backgrounds",
            "model_predictions": rows}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    payload = (json.dumps(run(inputs), indent=2, ensure_ascii=False)+"\n").encode("utf8")
    out = HERE / "results.json"
    if args.check:
        assert out.read_bytes() == payload
    else:
        out.write_bytes(payload)
    print(HERE.name, "main", hashlib.sha256(payload).hexdigest()[:12])
