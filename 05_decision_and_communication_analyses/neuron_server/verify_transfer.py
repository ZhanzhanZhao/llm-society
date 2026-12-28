"""Verify the Qwen3-8B neuron selection and Fig. S7 directly from the author release."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import struct
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "upstream_release"
ARCHIVE = RELEASE / "paper_neuron_experiments.tar.gz"
PDF = ROOT.parents[1] / "00_paper/pics/transfer.pdf"
CHECKPOINT = "checkpoints/qwen3_lr_l1_10.pt"
SCORES = "results/transfer/results.csv"
FIGURE = "results/transfer/figures/sandbox_D_metrics_panel.pdf"
CHECKPOINT_SHA = "55af1717aef46b215b9331b0ec1ee867c9094159132f71e928259408d6c3cbbd"
METRICS = ("r2", "pearson", "mse", "mae", "explained_var")


def require(test, message):
    if not test:
        raise ValueError(message)


def load_members():
    listed = [line.split()[0] for line in (RELEASE / "SHA256SUMS").read_text().splitlines()
              if line.split()[-1].lstrip("*./") == ARCHIVE.name]
    require(len(listed) == 1 and hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == listed[0],
            "The workflow archive failed the author's checksum.")
    wanted = {CHECKPOINT, SCORES, FIGURE}
    members = {}
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for entry in tar:
            name = entry.name.partition("/")[2]
            if entry.isfile() and name in wanted:
                members[name] = tar.extractfile(entry).read()
    require(members.keys() == wanted, "A required workflow archive member is missing.")
    return members


def selected_neurons(checkpoint):
    # For this SHA-verified PyTorch file, data/0 stores the flattened 'coef' tensor.
    # Read its known little-endian float32 layout without executing Python pickle.
    require(hashlib.sha256(checkpoint).hexdigest() == CHECKPOINT_SHA, "Unexpected checkpoint schema.")
    with zipfile.ZipFile(io.BytesIO(checkpoint)) as z:
        base = "qwen3_lr_l1_10/"
        require(z.read(base + "byteorder") == b"little", "Unexpected byte order.")
        data = z.read(base + "data/0")
    require(len(data) == 4 * 36 * 12288, "Unexpected FFN dimensionality.")
    return [(i, value) for i, (value,) in enumerate(struct.iter_unpack("<f", data)) if value != 0]


def read_figure(pdf_path):
    """Read marker coordinates on the five linear axes of the submitted vector PDF."""
    from collections import defaultdict
    import re
    from pypdf import PdfReader

    operations = PdfReader(pdf_path).pages[0].get_contents().operations
    markers = defaultdict(list)
    ticks = defaultdict(list)
    selected_lines = []
    stack = []
    x = y = 0.0
    for index, (args, op) in enumerate(operations):
        if op == b"q":
            stack.append((x, y))
        elif op == b"Q":
            x, y = stack.pop()
        elif op == b"cm" and tuple(args[:4]) == (1, 0, 0, 1):
            x += float(args[4])
            y += float(args[5])
        elif op == b"Do" and re.fullmatch(r"/P[0-4]", str(args[0])):
            markers[str(args[0])].append(x)
        elif op == b"TJ" and re.fullmatch(r"\d+\.\d+", str(args[0][0])):
            # Each tick label follows a vertical gridline at the tick's true x.
            gridlines = [v for v, k in operations[max(0, index - 30):index] if k == b"m"]
            if gridlines:
                tick_x, axis_y = map(float, gridlines[-1])
                ticks[round(axis_y)].append((tick_x, float(args[0][0])))
        elif op == b"RG" and float(args[0]) > float(args[1]) + 0.1:
            # The selected set is drawn as a vertical red line on each axis.
            following = operations[index + 2:index + 4]
            if (len(following) == 2 and [k for _, k in following] == [b"m", b"l"] and
                    following[0][0][0] == following[1][0][0] and following[0][0][1] != following[1][0][1]):
                selected_lines.append(tuple(map(float, following[0][0])))

    if len(selected_lines) != len(METRICS):
        raise ValueError("The expected five selected-set lines were not found in the PDF.")
    panels = {}
    for panel, (metric, (selected_x, axis_y)) in enumerate(zip(METRICS, selected_lines)):
        (x1, value1), (x2, value2), *_ = ticks[round(axis_y)]
        scale = (value2 - value1) / (x2 - x1)
        def axis_value(position):
            return value1 + (position - x1) * scale
        panels[metric] = (axis_value(selected_x),
                          [axis_value(position) for position in markers[f"/P{panel}"]])
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-points", action="store_true",
                        help="also compare all rendered score markers against the CSV (requires pypdf)")
    parser.add_argument("--show-neurons", action="store_true",
                        help="print the zero-based layer, FFN dimension and source coefficient")
    args = parser.parse_args()
    members = load_members()
    selected = selected_neurons(members[CHECKPOINT])
    require(len(selected) == 276, "Incorrect number of selected neurons.")
    require(members[FIGURE] == PDF.read_bytes(), "The archive PDF differs from the manuscript figure.")
    print("Matched archived and manuscript Figure S7 PDFs byte for byte.")
    print(f"Selected {len(selected)} of 442,368 dimensions in {len({i//12288 for i, _ in selected})} layers.")
    rows = list(csv.DictReader(io.StringIO(members[SCORES].decode("utf-8"))))
    require(all(int(row["support_size"]) == len(selected) for row in rows), "Subset sizes differ.")
    fixed = [row for row in rows if row["model_type"] == "schelling_support"]
    random_rows = [row for row in rows if row["model_type"] == "random_support"]
    require(len(rows) == 1001 and len(fixed) == 1 and len(random_rows) == 1000 and
            {int(row["run_id"]) for row in random_rows} == set(range(1000)), "Wrong comparison set.")
    plotted = read_figure(PDF) if args.check_points else None
    print("metric          selected      best random     random as good or better")
    for metric in METRICS:
        value = float(fixed[0][metric])
        random_scores = [float(row[metric]) for row in random_rows]
        require(all(map(math.isfinite, [value] + random_scores)), "A score is nonfinite.")
        higher = metric in ("r2", "pearson", "explained_var")
        best = (max if higher else min)(random_scores)
        as_good = sum(x >= value if higher else x <= value for x in random_scores)
        print(f"{metric:14s} {value:.9f}   {best:.9f}      {as_good}/1000")
        require(as_good == 0, f"The reported ranking did not hold for {metric}.")
        if plotted:
            selected_mark, random_marks = plotted[metric]
            require(len(random_marks) == 1000, f"Expected 1,000 PDF points for {metric}.")
            errors = [abs(value - selected_mark)]
            errors.extend(abs(x-y) for x,y in zip(sorted(random_marks), sorted(random_scores)))
            # PDF vector and axis tick positions are rounded at export.
            require(max(errors) < 1e-7, f"The plotted {metric} values differ from the score file.")
    if plotted:
        print("Matched all 5,005 plotted scores to the canonical CSV within 1e-7 on each axis.")
    if args.show_neurons:
        print("layer	ffn_dimension	coefficient")
        for index, value in selected:
            layer, dimension = divmod(index, 12288)
            print(f"{layer}	{dimension}	{value:.9g}")


if __name__ == "__main__":
    main()
