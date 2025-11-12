import torch
import math
import argparse
import os
import csv

ap = argparse.ArgumentParser()
ap.add_argument("--row-index", required=True, help="Row index of the dataset (used for naming).")
ap.add_argument("--question-index", required=True, help="Question index (used for naming).")
ap.add_argument("--base-dir", required=True, help="Base directory containing Q/K tensors.")
args = ap.parse_args()

index = 0  # base index for Q/K
num_layers = 32
num_heads = 32

# === Construct CSV output path ===
csv_path = os.path.join(
    "p80_csvs",
    f"row{args.row_index}_q{args.question_index}_px_ratio.csv"
)
rows = []

# === Iterate over layers ===
for layer_index in range(num_layers):
    A_all = []

    for q_head_index in range(num_heads):
        k_head_index = q_head_index // 4

        data = torch.load(f"{args.base_dir}/qk_{index}_layer{layer_index}.pt")
        K = data["K"][0, k_head_index]

        data = torch.load(f"{args.base_dir}/qk_{index+1}_layer{layer_index}.pt")
        Q = data["Q"][0, q_head_index]

        A = (Q @ K.T) / math.sqrt(Q.shape[-1])
        A = torch.softmax(A, dim=-1)
        A_all.append(A)

    # Save raw attention matrices per layer (optional)
    a_all_path = os.path.join(
        "p80_csvs/raw_data",
        f"row{args.row_index}_q{args.question_index}_A_all_layer_{layer_index:02d}.pt"
    )
    torch.save(A_all, a_all_path)

    # === Aggregate over heads and query tokens ===
    A_avg = torch.stack(A_all).mean(0)          # [num_queries, seq_len]
    A_avg = A_avg.mean(dim=0, keepdim=True)     # [1, seq_len]
    v = A_avg.view(-1).detach().to(dtype=torch.float32, device="cpu")

    if v.numel() == 0:
        print(f"[Layer {layer_index:02d}] Empty vector, skip.")
        continue

    # === Percentiles ===
    p99 = torch.quantile(v, 0.99)
    if p99 <= 0:
        p60 = torch.quantile(v, 0.60)
        p70 = torch.quantile(v, 0.70)
        p80 = torch.quantile(v, 0.80)
        print(f"[Layer {layer_index:02d}] p99<=0, raw values only.")
        rows.append([layer_index, p60.item(), p70.item(), p80.item(), p99.item(), None, None, None])
        continue

    p60 = torch.quantile(v, 0.60)
    p70 = torch.quantile(v, 0.70)
    p80 = torch.quantile(v, 0.80)

    ratio60 = (p60 / p99).item()
    ratio70 = (p70 / p99).item()
    ratio80 = (p80 / p99).item()

    rows.append([
        layer_index,
        p60.item(), p70.item(), p80.item(), p99.item(),
        ratio60, ratio70, ratio80
    ])

# === Save to CSV ===
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["layer", "p60", "p70", "p80", "p99", "p60/p99", "p70/p99", "p80/p99"])
    writer.writerows(rows)

print(f"✅ Saved percentile ratios to {csv_path}")
