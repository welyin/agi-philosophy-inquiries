"""Verify the original 120 certificates and the scientific checks across seven physical archives."""
import base64
from functools import cache
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


ARCHIVE = Path(__file__).resolve().parent.parent
PROJECT = ARCHIVE.parent
LEGACY = "archive_2777_"
MIGRATION = PROJECT / "_migration" / "split_2777_2896"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def phase_roots():
    result = {}
    next_round = 2777
    for phase in load_json(MIGRATION / "phases.json")["phases"]:
        first, last = phase["start"], phase["end"]
        assert first == next_round and last >= first, phase
        root = PROJECT / f"archive_{first}_{last}"
        assert root.is_dir(), root
        result.update((n, root) for n in range(first, last + 1))
        next_round = last + 1
    assert next_round == 2897 and result[2896] == ARCHIVE
    return result


PHASES = phase_roots()
MANIFEST = load_json(MIGRATION / "manifest.json")
OLD_FILES = MANIFEST["old_files"]
EDITS = MANIFEST["edits"]


def current_path(logical):
    old = PurePosixPath(logical)
    if old.parts[0] != LEGACY:
        return PROJECT / old
    rel = old.relative_to(LEGACY)
    first = rel.parts[0]
    if first.isdecimal():
        number = int(first)
    elif match := re.fullmatch(r"research_note_(\d+)\.md", first):
        number = int(match[1])
    elif first == "_shared" and (match := re.fullmatch(r"joint_model_after(\d+)\.md", rel.name)):
        number = int(match[1])
    else:
        number = 2896
    return PHASES[number] / rel


@cache
def original_digest(logical):
    # Rebuild signed bytes in memory; no old archive or second copy of the results is required.
    data = current_path(logical).read_bytes()
    change = EDITS.get(logical)
    if change is None:
        return hashlib.sha256(data).hexdigest()
    assert hashlib.sha256(data).hexdigest() == change["after"], ("current", logical)
    # Offsets refer to current bytes. Descending application leaves all earlier offsets intact.
    end = len(data)
    for offset, size, encoded in sorted(change["reverse"], key=lambda row: row[0], reverse=True):
        assert 0 <= offset <= offset + size <= end, ("reverse edit", logical, offset, size)
        data = data[:offset] + base64.b64decode(encoded, validate=True) + data[offset+size:]
        end = offset
    digest = hashlib.sha256(data).hexdigest()
    assert digest == change["before"], ("original", logical)
    return digest


def record(number, filename="results.json"):
    return load_json(PHASES[number] / str(number) / filename)


def check_certificates():
    # Old certificates mix research-root and archive-relative names. Preserve their signed keys.
    for relative, expected in OLD_FILES.items():
        logical = f"{LEGACY}/{relative}"
        assert original_digest(logical) == expected, ("file inventory", logical)
    comparisons = 0
    for number in range(2777, 2897):
        acceptance = f"{number}/acceptance.json"
        assert acceptance in OLD_FILES and f"{LEGACY}/{acceptance}" not in EDITS, acceptance
        certificate = record(number, "acceptance.json")
        assert certificate["round"] == number
        for relative, expected in certificate["sha256"].items():
            logical = f"{LEGACY}/{relative}" if relative in OLD_FILES else relative
            assert original_digest(logical) == expected, (number, relative)
            comparisons += 1
    index = ARCHIVE / "_shared" / "papers_03_18_common_model.md"
    rows = re.findall(r"^\|\[(\d\d) · [^]]+\]\(([^)]+)\)\|\[(\d\d) · [^]]+\]\(([^)]+)\)\|", index.read_text(encoding="utf8"), re.M)
    assert [(int(first), int(second)) for first, _, second, _ in rows] == [(n, n+17) for n in range(3, 19)]
    for _, left, _, right in rows:
        assert (index.parent/left).is_file() and (index.parent/right).is_file()
    return comparisons


def close(actual, expected, relative=1e-10, absolute=0.0):
    assert math.isclose(actual, expected, rel_tol=relative, abs_tol=absolute), (actual, expected)


def check_shared_material():
    late = record(2891)
    gate = record(2892)
    all_particles = record(2893)
    gravity = record(2894)
    triple = record(2895)
    heat = record(2888)
    region = record(2896)
    terminal_time = record(2892, "inputs.json")["duration"]
    assert terminal_time == record(2894, "inputs.json")["active_until"] == region["time"] == record(2895, "inputs.json")["late_T"]
    assert gravity["optical_end"] <= terminal_time
    mass = record(2837, "inputs.json")["higgs_mass_GeV"]
    close(2*late["mean_work_per_arm_over_m"]*mass, gate["common_work_GeV"])
    close(heat["mean_early_field_work_GeV"], gate["common_work_GeV"])
    close(gravity["total_loaded_matter_plus_interaction_energy_over_m"], gate["common_work_GeV"]/mass)
    close(gravity["free_first_order_radar_seconds"], late["inherited_first_order_differential_radar_seconds"])
    assert 0 <= all_particles["source_mean_number_upper"]-gate["total_mean_higgs_number"] < 1e-13

    free = late["times"][str(float(terminal_time))]["one_field"]
    close(triple["unselected_YY_free"], free["YY"])
    tag_row = next(r for r in gate["rows"] if (r["n"], r["j"], r["z"]) == (5, -4, 1))
    for model in ("A", "B"):
        w = all_particles["models"][model]["windows"][str(terminal_time)]
        geom = gravity["cases"][model]
        tagged = triple["models"][model]
        close(w["same_source_early_on_minus_idle_free_LX"], free["later_X_on_minus_idle"])
        close(geom["integrated_free_energy_at_closing_over_m_error"], w["integrated_free_matter_energy_difference_over_m_upper"])
        assert geom["absolute_proper_seconds_echo_error"] < gravity["free_first_order_radar_seconds"]*3e-15
        p = tag_row["expected_mode_number"]*tag_row[model]["conditional_first_order"]
        close(tagged["leading_inclusive_tag_probability"], p)
        close(tag_row[model]["all_start_exact_probability"][0]*math.exp(gate["total_mean_higgs_number"]), p, relative=3e-10)
        lower, upper = tagged["controlled_tag_probability"]
        assert lower < p < upper
        assert free["YY"]+w["YY_or_late_X_mean_error_upper"] < 0 < tagged["sign_lower_at_registered_exposure"]
        for key, (lo, hi) in tagged["joint_probabilities_Y_early_Y_late_and_tag"].items():
            i, j = map(int, key.split(","))
            assert lo < p*(1-i*j*free["YY"])/4 < hi

    largest_error = max(row["windows"][str(terminal_time)]["vacuum_blind_scalar_control_half_trace_upper"] for row in all_particles["models"].values())
    close(region["branch_scalar_trace_error"], largest_error)
    for name, receipt in heat["cases"].items():
        old_prior = receipt["high_prob_release_idle_absorb"]
        new = region["cases"][name]
        independent = record(2896, "independent_results.json")["menus"][name]
        for prior, joint in zip(old_prior, new["linked_joint_probabilities"], strict=True):
            close(sum(joint), prior)
        close(new["linked_covariance"], independent["heat_field_covariance"], relative=1e-9)
        assert new["reassigned_covariance"] == 0 < new["covariance_certified_nominal_gap"]
        assert new["analytic_flagged_mode_heat_info_lower"] <= independent["single_mode_heat_Holevo_bounds"][0]


if __name__ == "__main__":
    hashes = check_certificates()
    check_shared_material()
    print(f"16 paper pairs, 120 certificates, {hashes} hashes, {len(OLD_FILES)} original files; shared clock, work, source, pair and heat checks passed")

