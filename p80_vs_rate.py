import os
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


def parse_best_method(bm: str, default_method: str):
    """
    Interpret best_method with knowledge of which method-file we're in.

    Rules:
      - 'base'      -> (default_method, '0p0', 0.0)
      - 'xxx_0p60'  -> ('xxx', '0p60', 0.60)
      - anything else / invalid -> (None, None, None)
    """
    bm = str(bm).strip()
    if bm == "":
        return None, None, None

    # base = this csv's method, rate 0
    if bm.lower() == "base":
        if not default_method:
            return None, None, None
        return default_method, "0p0", 0.0

    # explicit method_0pXX
    m = re.fullmatch(r"(.+)_0p(\d+)", bm)
    if not m:
        return None, None, None

    method = m.group(1)
    digits = m.group(2)
    rate_str = f"0p{digits}"
    rate_float = float("0." + digits)
    return method, rate_str, rate_float


def build_question_maps(context_df: pd.DataFrame, max_q: int = 50):
    """
    Build mapping from (dataset, index_in_dataset, q) to (row_id, q_index).

    We support:
      - q in best_dir as integer j  (1..50)
      - q in best_dir as full question text.

    row_id is derived from the context_df row index.
    If your px_ratio filenames use 1-based rows, change:
        row_id = row_idx
    to:
        row_id = row_idx + 1
    """
    text_map = {}
    qid_map = {}

    required_cols = {"dataset", "index_in_dataset"}
    if not required_cols.issubset(context_df.columns):
        raise ValueError(f"Context CSV missing required columns: {required_cols}")

    for row_idx, row in context_df.iterrows():
        ds = str(row["dataset"]).strip()
        idx = str(row["index_in_dataset"]).strip()
        row_id = row_idx  # <-- CHANGE TO (row_idx + 1) IF FILENAMES ARE 1-BASED

        for j in range(1, max_q + 1):
            q_col = f"question{j}"
            if q_col not in context_df.columns:
                break

            q_val = row[q_col]
            if pd.isna(q_val):
                continue

            q_text = str(q_val).strip()
            if not q_text:
                continue

            q_index_str = str(j)

            # map by question index
            key_idx = (ds, idx, q_index_str)
            if key_idx not in qid_map:
                qid_map[key_idx] = (row_id, q_index_str)

            # map by question text
            key_text = (ds, idx, q_text)
            if key_text not in text_map:
                text_map[key_text] = (row_id, q_index_str)

    return text_map, qid_map


def resolve_row_q(ds, idx, q_val, text_map, qid_map):
    """
    Given dataset, index_in_dataset, and q from best_dir,
    return (row_id, q_index_str) for constructing filenames.

    Supports:
      - q = integer index (e.g., 3)
      - q = '3'
      - q = full question text
    """
    ds = str(ds).strip()
    idx = str(idx).strip()
    q_str = str(q_val).strip()

    # Case 1: integer index
    if q_str.isdigit():
        key_idx = (ds, idx, q_str)
        if key_idx in qid_map:
            return qid_map[key_idx]

    # Case 2: full text
    key_text = (ds, idx, q_str)
    if key_text in text_map:
        return text_map[key_text]

    return None, None


def main(ratio_dir: str, best_dir: str, context_csv: str, output_dir: str):
    ratio_dir = os.path.abspath(ratio_dir)
    best_dir = os.path.abspath(best_dir)
    context_csv = os.path.abspath(context_csv)
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    metrics = ["p60/p99", "p70/p99", "p80/p99"]

    # 1) Build mapping from context CSV
    context_df = pd.read_csv(context_csv)
    text_map, qid_map = build_question_maps(context_df, max_q=50)

    # rows_data[row_id][method][metric][layer] = list of (x_val, rate_float)
    rows_data = {}

    # 2) Scan best-method CSVs (each csv = one "method context")
    for fname in os.listdir(best_dir):
        if not fname.endswith(".csv"):
            continue

        best_path = os.path.join(best_dir, fname)
        method_from_file = os.path.splitext(fname)[0].strip()

        try:
            best_df = pd.read_csv(best_path)
        except Exception as e:
            print(f"Warning: failed to read {best_path}: {e}")
            continue

        required = {"dataset", "index_in_dataset", "q", "best_method"}
        if not required.issubset(best_df.columns):
            print(f"Warning: {best_path} missing required columns {required}, skipping.")
            continue

        print(f"Processing {best_path} as method group '{method_from_file}' with {len(best_df)} rows")

        for _, row in best_df.iterrows():
            method, rate_str, rate_float = parse_best_method(row["best_method"], method_from_file)
            if method is None:
                continue

            row_id, q_index_str = resolve_row_q(
                row["dataset"],
                row["index_in_dataset"],
                row["q"],
                text_map,
                qid_map,
            )
            if row_id is None:
                continue

            ratio_fname = f"row{row_id}_q{q_index_str}_px_ratio.csv"
            ratio_path = os.path.join(ratio_dir, ratio_fname)

            if not os.path.exists(ratio_path):
                # Uncomment to debug:
                # print(f"Missing ratio file: {ratio_path}")
                continue

            try:
                ratio_df = pd.read_csv(ratio_path)
            except Exception as e:
                print(f"Warning: failed to read {ratio_path}: {e}")
                continue

            if not all(m in ratio_df.columns for m in metrics) or "layer" not in ratio_df.columns:
                continue

            # For each layer row in this ratio file:
            for _, r in ratio_df.iterrows():
                layer = r["layer"]
                # ensure clean layer id for filenames and sorting
                try:
                    layer_id = int(layer)
                except Exception:
                    layer_id = layer

                for metric in metrics:
                    x_val = r[metric]
                    if pd.isna(x_val):
                        continue

                    rows_data \
                        .setdefault(row_id, {}) \
                        .setdefault(method, {}) \
                        .setdefault(metric, {}) \
                        .setdefault(layer_id, []) \
                        .append((x_val, rate_float))

    if not rows_data:
        print("No matching data found. Check: row index base (0/1), q format, and ratio filenames.")
        return

    # 3) For each row_id, create one PDF:
    #    contains one plot per (method, metric, layer)
    for row_id in sorted(rows_data.keys(), key=lambda x: int(x) if str(x).isdigit() else x):
        row_methods = rows_data[row_id]

        jpeg_dir = os.path.join(output_dir, f"row{row_id}_jpeg")
        os.makedirs(jpeg_dir, exist_ok=True)
        jpeg_files = []

        for method, metric_dict in row_methods.items():
            for metric in metrics:
                layer_dict = metric_dict.get(metric, {})
                if not layer_dict:
                    continue

                for layer_id in sorted(layer_dict.keys(), key=lambda x: int(x) if str(x).isdigit() else x):
                    points = layer_dict[layer_id]
                    if not points:
                        continue

                    xs = [p[0] for p in points]
                    ys = [p[1] for p in points]
                    if not xs:
                        continue

                    plt.figure(figsize=(6, 4))
                    plt.scatter(xs, ys, alpha=0.7)
                    plt.xlabel(metric)
                    plt.ylabel("rate")
                    plt.title(f"Row {row_id} - {method} - layer {layer_id}: {metric} vs rate")

                    safe_metric = metric.replace("/", "_")
                    jpeg_name = f"row{row_id}_{method}_layer{layer_id}_{safe_metric}.jpeg"
                    jpeg_path = os.path.join(jpeg_dir, jpeg_name)
                    plt.savefig(jpeg_path, dpi=300, bbox_inches="tight")
                    plt.close()
                    jpeg_files.append(jpeg_path)

        if jpeg_files:
            pdf_path = os.path.join(output_dir, f"row{row_id}.pdf")
            images = [Image.open(p).convert("RGB") for p in jpeg_files]
            first, rest = images[0], images[1:]
            first.save(pdf_path, save_all=True, append_images=rest)
            for img in images:
                img.close()

            for p in jpeg_files:
                try:
                    os.remove(p)
                except OSError:
                    pass

            try:
                os.rmdir(jpeg_dir)
            except OSError:
                pass

            print(f"Saved {pdf_path}")
        else:
            try:
                os.rmdir(jpeg_dir)
            except OSError:
                pass
            print(f"No valid plots for row {row_id}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio-dir", required=True,
                    help="Directory containing row{i}_q{j}_px_ratio.csv files.")
    ap.add_argument("--best-dir", required=True,
                    help="Directory containing best_method CSVs (one per method group).")
    ap.add_argument("--context-csv", required=True,
                    help="Context CSV with dataset/index_in_dataset/question1..50.")
    ap.add_argument("--output-dir", required=True,
                    help="Directory to store per-row PDFs.")
    args = ap.parse_args()

    main(args.ratio_dir, args.best_dir, args.context_csv, args.output_dir)
