import torch
import math
import matplotlib.pyplot as plt
import argparse
import os
from PIL import Image
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("--pdf-filename", required=True, help="Output PDF filename.")
ap.add_argument("--base-dir", required=True, help="Base directory containing Q/K tensors.")
args = ap.parse_args()

index = 0  # base index for Q/K
num_layers = 32
num_heads = 32

pdf_filename = args.pdf_filename
jpeg_dir = os.path.splitext(pdf_filename)[0] + "_jpeg"
os.makedirs(jpeg_dir, exist_ok=True)
jpeg_files = []

# === 1️⃣ 每层保存 JPEG ===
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


    A_avg = torch.stack(A_all).mean(0)
    A_plot = A_avg.detach().to(dtype=torch.float32, device="cpu").numpy()

    plt.figure(figsize=(20, 6))
    plt.imshow(A_plot, aspect="auto", cmap="viridis", vmin=0.0, vmax=0.0001)
    plt.xlabel("Context tokens")
    plt.ylabel("Query tokens")
    plt.title(f"Average Attention Matrix (layer {layer_index})")
    plt.colorbar(label="Attention weight")

    jpeg_path = os.path.join(jpeg_dir, f"layer_{layer_index:02d}.jpg")
    plt.savefig(jpeg_path, dpi=300, bbox_inches="tight")
    plt.close()
    jpeg_files.append(jpeg_path)


# === 2️⃣ 合并为 PDF ===
images = [Image.open(f).convert("RGB") for f in jpeg_files]
pdf_path = pdf_filename
images[0].save(pdf_path, save_all=True, append_images=images[1:])
print(f"Combined all JPEGs into {pdf_path}")

# === 3️⃣ 删除 JPEG 目录 ===
shutil.rmtree(jpeg_dir)
