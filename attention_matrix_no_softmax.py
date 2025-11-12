import torch
import math
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

index = 0  # base index for Q/K
num_layers = 32
num_heads = 32

for layer_index in range(num_layers):
    pdf_filename = f"attention_layer{layer_index:02d}.pdf"
    with PdfPages(pdf_filename) as pdf:
        for q_head_index in range(num_heads):
            k_head_index = q_head_index // 4  # keep your mapping

            # Load K (context step)
            data = torch.load(f"QK/qk_{index}_layer{layer_index}.pt")
            K = data["K"][0, k_head_index]

            # Load Q (query step)
            data = torch.load(f"QK/qk_{index+1}_layer{layer_index}.pt")
            Q = data["Q"][0, q_head_index]

            # Compute raw attention logits (no softmax)
            A = (Q @ K.T) / math.sqrt(Q.shape[-1])

            # Convert for plotting
            A_plot = A.detach().to(dtype=torch.float32, device="cpu").numpy()

            # Plot and add to PDF
            plt.figure(figsize=(8, 6))
            plt.imshow(A_plot, aspect="auto", cmap="viridis")
            plt.xlabel("Context tokens")
            plt.ylabel("Query tokens")
            plt.title(f"Attention Matrix (layer {layer_index}, head {q_head_index})")
            plt.colorbar(label="Attention score (raw logits)")
            pdf.savefig(dpi=300, bbox_inches="tight")
            plt.close()

    print(f"Saved {pdf_filename}")
