from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from scripts.data import GenesDataset, normalize_and_log
from scripts.models import MLP
from scripts.train import train_model
from scripts.utils import set_seed, EarlyStopping
from scripts.plots import plot_history, plot_residuals
from anndata import read_h5ad

experiment_name = "MLP_standard_45k"

plt.rcParams["figure.dpi"] = 120
torch.set_float32_matmul_precision("high")

DATA_DIR = Path("/dtu/blackhole/19/221977/train_val_split_data/")
# PT_PATH = DATA_DIR / "preprocessed_train_val_3000hvg.pt"
GENE_PATH = DATA_DIR / "sc_processed_genes_train_val_set.h5ad"
ISOFORM_PATH = DATA_DIR / "sc_processed_transcripts_train_val_set.h5ad"

OUT_DIR = Path("/dtu/blackhole/19/221977/Results_2/standard_MLP_45k")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_FRACTION = 0.4
BATCH_SIZE = 64
NUM_EPOCHS = 100

# optimizer / model
LR = 1e-3
WEIGHT_DECAY = 1e-6
HIDDEN_DIMS = [2048, 1024, 512, 256]
DROPOUT = 0.3
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GENE_ID_COL = "gene_name"
ISOFORM_ID_COL = "transcript_id"

# -----------------------------
# Main pipeline
# -----------------------------

def main_mlp():

    set_seed(SEED)

    genes_path = Path("/zhome/af/a/221977/Blackhole/train_val_split_data/sc_processed_genes_train_val_set.h5ad")
    isoforms_path = Path("/zhome/af/a/221977/Blackhole/train_val_split_data/sc_processed_transcripts_train_val_set.h5ad")

    genes_adata = read_h5ad(genes_path)
    genes_adata = normalize_and_log(genes_adata)
    isoforms_adata = read_h5ad(isoforms_path)
    isoforms_adata = normalize_and_log(isoforms_adata)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(genes_adata.obs_names)
    val_size = max(1, int(genes_adata.n_obs * VAL_FRACTION))
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]

    print(f"Gene tensor shape: {genes_adata.X.shape}")
    print(f"Isoform tensor shape: {isoforms_adata.X.shape}")

    train_dataset = GenesDataset(genes_adata[train_idx].X.toarray(), isoforms_adata[train_idx].X.toarray())
    val_dataset = GenesDataset(genes_adata[val_idx].X.toarray(), isoforms_adata[val_idx].X.toarray())
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    
    model = MLP(
        input_dim=genes_adata.n_vars,
        hidden_dims=HIDDEN_DIMS,
        out_dim=isoforms_adata.n_vars,
        dropout=DROPOUT,
    ).to(DEVICE)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    stopper = EarlyStopping(patience=15, min_delta=1e-5, mode="min")
    loss_fn = nn.MSELoss()

    history = train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        loss_fn,
        NUM_EPOCHS,
        scheduler=scheduler,
        early_stopper=stopper,
        device=DEVICE,
        use_amp=True,
    )

    print(history)
    
    # per-run output folder
    mlp_out = OUT_DIR / experiment_name
    mlp_out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = mlp_out / f"{experiment_name}_weights.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"hidden_dims": HIDDEN_DIMS},
        },
        checkpoint_path,
    )
    
    print(f"Saved MLP checkpoint to {checkpoint_path}")
    
    next_index = len(list(mlp_out.glob(f"{experiment_name}_Training_*.png"))) + 1
    plot_history(history, mlp_out / f"{experiment_name}_Training_{next_index}.png")

if __name__ == "__main__":
    main_mlp()