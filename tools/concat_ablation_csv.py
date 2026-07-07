import argparse
import csv
import os
from typing import Dict, List, Tuple


def read_make_tables_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise SystemExit(f"Empty CSV: {path}")
    if "System" not in rows[0]:
        raise SystemExit(f"Unexpected CSV schema (missing 'System'): {path}")
    return rows


def get_field(row: Dict[str, str], keys: List[str]) -> str:
    for k in keys:
        if k in row and row.get(k) is not None:
            return row.get(k, "")
    return ""


def parse_gate(system_name: str) -> str:
    s = system_name.lower()
    if "gateoff" in s or "gate_off" in s or "gate-off" in s:
        return "off"
    if "gate12" in s or "gate_12" in s or "gate-12" in s:
        return "12"
    return ""


def fmt_float(x: str) -> str:
    if x is None:
        return ""
    x = str(x).strip()
    if x == "":
        return ""
    try:
        return f"{float(x):.2f}"
    except Exception:
        return x


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Concatenate per-mapping ablation CSVs (from tools/make_tables.py) into a single grouped ablation table."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="One or more inputs of the form k:path, e.g. --input 9:reports_pub/ablation/ablation_s9.csv",
    )
    parser.add_argument("--out_csv", required=True, help="Output CSV path")
    parser.add_argument("--out_tex", required=True, help="Output LaTeX table path")
    args = parser.parse_args()

    inputs: List[Tuple[int, str]] = []
    for item in args.input:
        if ":" not in item:
            raise SystemExit(f"--input must be k:path, got: {item}")
        k_str, path = item.split(":", 1)
        k = int(k_str)
        inputs.append((k, path))

    inputs.sort(key=lambda x: x[0])

    out_rows: List[Dict[str, str]] = []

    for k, path in inputs:
        rows = read_make_tables_csv(path)
        beam_rows = [r for r in rows if r.get("System", "") == "Beam"]
        if len(beam_rows) != 1:
            raise SystemExit(f"Expected exactly one Beam row in {path}, got {len(beam_rows)}")
        beam_seqacc = get_field(beam_rows[0], ["SeqAcc", "SeqAcc [%]", "SeqAcc (%)"])

        # Order: Beam first, then gate12, then gateoff, then anything else
        def sys_key(r: Dict[str, str]) -> Tuple[int, str]:
            sys = r.get("System", "")
            if sys == "Beam":
                return (0, sys)
            gate = parse_gate(sys)
            if gate == "12":
                return (1, sys)
            if gate == "off":
                return (2, sys)
            return (3, sys)

        for r in sorted(rows, key=sys_key):
            sys = r.get("System", "")
            if sys == "Beam":
                out_rows.append(
                    {
                        "map(k)": str(k),
                        "gate": "–",
                        "Beam SeqAcc": fmt_float(beam_seqacc),
                        "RRF+KenLM SeqAcc": "",
                        "Δ vs Beam": "0.00",
                        "Degrade": "0.00",
                        "Changed": "0.00",
                    }
                )
            else:
                out_rows.append(
                    {
                        "map(k)": str(k),
                        "gate": parse_gate(sys) or "on",
                        "Beam SeqAcc": fmt_float(beam_seqacc),
                        "RRF+KenLM SeqAcc": fmt_float(get_field(r, ["SeqAcc", "SeqAcc [%]", "SeqAcc (%)"])),
                        "Δ vs Beam": fmt_float(get_field(r, ["Delta", "Δ", "Δ vs Beam", "ΔSeqAcc vs Beam [pt]"])),
                        "Degrade": fmt_float(get_field(r, ["Degrade", "Degrade [%]"])),
                        "Changed": fmt_float(get_field(r, ["Changed", "Changed [%]"])),
                    }
                )

        # Visual separation between groups in CSV/TeX: blank row in CSV
        out_rows.append({k: "" for k in ["map(k)", "gate", "Beam SeqAcc", "RRF+KenLM SeqAcc", "Δ vs Beam", "Degrade", "Changed"]})

    # Drop trailing blank separator
    while out_rows and all(v == "" for v in out_rows[-1].values()):
        out_rows.pop()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        fieldnames = ["map(k)", "gate", "Beam SeqAcc", "RRF+KenLM SeqAcc", "Δ vs Beam", "Degrade", "Changed"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    # LaTeX
    os.makedirs(os.path.dirname(args.out_tex), exist_ok=True)
    with open(args.out_tex, "w") as f:
        f.write("\\begin{tabular}{lcccccc}\n")
        f.write("\\toprule\n")
        f.write("map(k) & gate & Beam SeqAcc (\\%) & RRF+KenLM SeqAcc (\\%) & $\\Delta$ (pt) & Degrade (\\%) & Changed (\\%) \\\\\n")
        f.write("\\midrule\n")
        for r in out_rows:
            if all(v == "" for v in r.values()):
                f.write("\\midrule\n")
                continue
            f.write(
                f"{r['map(k)']} & {r['gate']} & {r['Beam SeqAcc']} & {r['RRF+KenLM SeqAcc']} & {r['Δ vs Beam']} & {r['Degrade']} & {r['Changed']} \\\\\n"
            )
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")

    print(f"Wrote {args.out_csv} and {args.out_tex}")


if __name__ == "__main__":
    main()


