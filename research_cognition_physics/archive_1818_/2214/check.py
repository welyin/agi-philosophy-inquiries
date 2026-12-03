"""Test a held-out spin correlation using the two published remote-atom event logs."""
import argparse
import json
from math import exp, hypot, log, sqrt
from pathlib import Path
from collections import Counter
import csv
import hashlib
import io
import zipfile


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def unpack_counts(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        def read(suffix, delimiter):
            member = next(n for n in archive.namelist() if n.endswith(suffix))
            return list(csv.reader(archive.read(member).decode("utf-8-sig").splitlines(),
                                   delimiter=delimiter))[1:]
        first = read("lab_1.csv", ";")
        second = read("lab_2.csv", ";")
        pairs = read("pairs.csv", "\t")
    cells = {}
    used = Counter()
    all_heralds = Counter()
    seen_a, seen_b = set(), set()
    for stamp, label, x, a, y, b, ia, ib in pairs:
        ia, ib = int(ia), int(ib)
        left, right = first[ia], second[ib]
        assert ia not in seen_a and ib not in seen_b
        seen_a.add(ia)
        seen_b.add(ib)
        assert left[0] == stamp and left[1:3] == [x, a] and left[4] == label
        assert right[1:3] == [y, b]
        assert left[5].strip() == right[4].strip() == "no"
        assert abs(int(stamp)-int(right[0])) <= 100
        all_heralds[label] += 1
        if used[label] >= 5000:
            continue
        used[label] += 1
        cell = cells.setdefault(label + "/" + x + y, [0, 0, 0, 0])
        cell[2*int(a)+int(b)] += 1
    assert used == {"Psi+":5000, "Psi-":5000}
    return {"zip_sha256":digest(payload), "local_rows":[len(first),len(second)],
            "local_flagged":[sum(row[5].strip()=="yes" for row in first),
                             sum(row[4].strip()=="yes" for row in second)],
            "all_valid_pairs":len(pairs), "paired_by_herald":dict(all_heralds),
            "first_5000_each_bit_counts":dict(sorted(cells.items()))}

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def event_statistics(counts):
    n = sum(counts)
    e = (counts[0] + counts[3] - counts[1] - counts[2]) / n
    return e, (1-e**2)/(n-1), n


def nuclear_norm(row1, row2):
    a, b = row1
    c, d = row2
    return sqrt(a*a+b*b+c*c+d*d+2*abs(a*d-b*c))


def read_herald(counts):
    # Equal priors; each entry is a distinct conditional experiment.
    p, m = ([v/sum(counts[h]) for v in counts[h]] for h in ("Psi+", "Psi-"))
    def guess(probs, other):
        return .5 + .25 * sum(abs(a-b) for a,b in zip(probs,other))
    left = abs(sum(p[:2]) - sum(m[:2]))
    right = abs(p[0]+p[2]-m[0]-m[2])
    return {"with_both_bits":guess(p,m), "only_A":(1+left)/2, "only_B":(1+right)/2}


def run(data):
    cells = data["first_5000_each_bit_counts"]
    stats = {key:event_statistics(counts) for key,counts in cells.items()}
    L, D, se2, ranges, ignored = [], [], [], [], []
    for x in range(2):
        for y in range(2):
            ep, vp, np = stats[f"Psi+/{x}{y}"]
            em, vm, nm = stats[f"Psi-/{x}{y}"]
            if x == 0:
                L.append((em+ep)/2)
            else:
                D.append((em-ep)/2)
                ignored.append((em+ep)/2)
            se2.append((vp+vm)/4)
            ranges.append(1/np+1/nm)

    r = L[0]/L[1]
    sigma_r = hypot(sqrt(se2[0])/L[1],r*sqrt(se2[1])/L[1])
    prediction = -r*D[0]
    var_pred = D[0]**2*sigma_r**2 + r**2*se2[2]
    discrepancy = D[1]-prediction
    delta = L[0]-L[1]
    # Conditional on counts, cell signs are independent bounded observations.
    order_tail = exp(-2*delta**2/(ranges[0]+ranges[1]))
    alpha = CFG["sampling"]["family_alpha"]
    radii = [sqrt(q*log(8/alpha)/2) for q in ranges]
    norm = nuclear_norm(L,D)
    norm_lower = norm - sqrt(2*sum(radius**2 for radius in radii))
    bell = {h:abs(stats[h+"/00"][0]+stats[h+"/01"][0])
              +abs(stats[h+"/10"][0]-stats[h+"/11"][0]) for h in ("Psi+","Psi-")}
    guess = read_herald({h:cells[h+"/11"] for h in ("Psi+","Psi-")})
    assert abs(guess["with_both_bits"]-(1+abs(D[1]))/2) < 1e-12
    return {"L":L,"D":D,"unlabelled_equal_mixture_transverse":ignored,
            "geometric_ratio":r,"ratio_delta_se":sigma_r,
            "heldout_D11":{"prediction":prediction,"observed":D[1],"residual":discrepancy,
                           "residual_delta_se":sqrt(var_pred+se2[3])},
            "L0_minus_L1":delta,"one_sided_sign_bound":order_tail,
            "reference_checks_herald_CHSH":bell,"cell_mean_variance_diagnostics":se2,
            "unseen_future_herald_guess_plugin_known_setting_11":guess,
            "heldout_parity_classifier_fixed_rule_success":(1-D[1])/2,
            "nuclear_norm":norm,"pauli_bell_overlap_lower_point":norm/2,
            "simultaneous_component_radii":radii,"pauli_bell_overlap_lower_sampling_95":norm_lower/2}


def result():
    dates = CFG["measured_runs"]
    april, june = (run(data) for data in dates.values())
    r = april["geometric_ratio"]
    cross = -r*june["D"][0]
    weights = june["cell_mean_variance_diagnostics"]
    sigma = sqrt(june["D"][0]**2 * april["ratio_delta_se"]**2 + r**2*weights[2] + weights[3])
    assert april["L0_minus_L1"] > 0 > june["L0_minus_L1"]
    return {"per_run":dict(zip(dates,(april,june))),
            "april_analyzer_on_june_data":{"prediction":cross,"observed":june["D"][1],
                    "residual":june["D"][1]-cross,"residual_delta_se":sigma},
            "fixed_order_both_reversal_directions_hoeffding_bound":
                min(1., 2*max(april["one_sided_sign_bound"],june["one_sided_sign_bound"]))}


def clean(value):
    if isinstance(value, float):
        return float(format(value, ".11g"))
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--archives", type=Path, help="Directory with the two original ZIP files")
    parser.add_argument("--verify-online", action="store_true", help="Read the two public ZIPs in memory")
    args = parser.parse_args()
    if args.archives or args.verify_online:
        from urllib.request import urlopen
        for date, expected in CFG["measured_runs"].items():
            filename = f"Bell_{date}.zip"
            if args.archives:
                blob = (args.archives / filename).read_bytes()
            else:
                origin = f"https://zenodo.org/records/{CFG['source']['archive_record']}/files/"
                with urlopen(origin+filename+"?download=1",timeout=40) as source:
                    blob = source.read()
            assert digest(blob) == expected["zip_sha256"]
            assert unpack_counts(blob) == expected
    actual = clean(result())
    if args.check:
        assert actual == json.loads((HERE / "results.json").read_bytes())
        print("2214 verified both event-ready runs, held-out axis and dated transfer.")
    else:
        print(json.dumps(actual, sort_keys=True, indent=2))
