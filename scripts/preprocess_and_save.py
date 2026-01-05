from pathlib import Path
from scripts.data import load_geneaware, save_preprocessed_data, load_preprocessed_data
import anndata as ad
import scanpy as sc
import numpy as np

# Configuration - match your training settings if you want to run on your machine
DATA_DIR = Path("/zhome/af/a/221977/data")

GENE_PATH = DATA_DIR / "sc_processed_genes.h5ad"
ISOFORM_PATH = DATA_DIR / "sc_processed_transcripts.h5ad"

OUTPUT_FOLDER = Path("/dtu/blackhole/19/221977/train_val_split_data")

MIN_COUNTS = 20
MAX_GENES = 3000
MAX_ISOFORMS = None
MAX_SAMPLES = None
SEED = 42

# fixed_gene_ids = None
# fixed_isoform_ids = None
# if TRAIN_FEATURES_PATH:
#     print(f"Loading train feature IDs from {TRAIN_FEATURES_PATH}...")
#     _, _, _, _, fixed_isoform_ids, fixed_gene_ids = load_preprocessed_data(TRAIN_FEATURES_PATH, return_gene_ids=True)

print("Loading and preprocessing full dataset (this will take a few minutes)...")

gene_adata = ad.read_h5ad(GENE_PATH)
isoform_adata = ad.read_h5ad(ISOFORM_PATH)

# Preprocessing steps

sc.pp.filter_cells(gene_adata, min_counts=10, inplace=True)
sc.pp.filter_cells(isoform_adata, min_counts=10, inplace=True)

sc.pp.normalize_total(gene_adata, target_sum=1e4, inplace=True)
sc.pp.log1p(gene_adata)

sc.pp.normalize_total(isoform_adata, target_sum=1e4, inplace=True)
sc.pp.log1p(isoform_adata)

sc.tl.pca(gene_adata, n_comps=50, svd_solver="arpack")
sc.tl.pca(isoform_adata, n_comps=50, svd_solver="arpack")

sc.pp.highly_variable_genes(gene_adata, n_top_genes=2000, flavor='seurat')
sc.pp.highly_variable_genes(isoform_adata, n_top_genes=2000, flavor='seurat')

# random 90-10 train test split

rng = np.random.default_rng(SEED)
split_size = int(gene_adata.n_obs * 0.1)
shuffled_cells = rng.permutation(gene_adata.obs_names)
train_cells = shuffled_cells[split_size:]
test_cells = shuffled_cells[:split_size]

gene_train = gene_adata[train_cells].copy()
gene_test = gene_adata[test_cells].copy()
isoform_train = isoform_adata[train_cells].copy()
isoform_test = isoform_adata[test_cells].copy()

split_dir = OUTPUT_FOLDER / "subset_split"
split_dir.mkdir(parents=True, exist_ok=True)

train_gene_path = split_dir / "genes_train_subset.h5ad"
test_gene_path = split_dir / "genes_test_subset.h5ad"
train_isoform_path = split_dir / "isoforms_train_subset.h5ad"
test_isoform_path = split_dir / "isoforms_test_subset.h5ad"

# save normal split data (normalized log counts)

gene_train.X.write(train_gene_path)
gene_test.X.write(test_gene_path)
isoform_train.X.write(train_isoform_path)
isoform_test.X.write(test_isoform_path)

# save PCA data

gene_train.obsm["X_pca"].write(split_dir / "genes_train_pca.npy")
gene_test.obsm["X_pca"].write(split_dir / "genes_test_pca.npy")
isoform_train.obsm["X_pca"].write(split_dir / "isoforms_train_pca.npy")
isoform_test.obsm["X_pca"].write(split_dir / "isoforms_test_pca.npy")

# save highly variable genes data

# Save highly variable genes boolean masks
np.save(split_dir / "genes_train_hvg.npy", gene_train.var["highly_variable"].to_numpy())
np.save(split_dir / "genes_test_hvg.npy", gene_test.var["highly_variable"].to_numpy())
np.save(split_dir / "isoforms_train_hvg.npy", isoform_train.var["highly_variable"].to_numpy())
np.save(split_dir / "isoforms_test_hvg.npy", isoform_test.var["highly_variable"].to_numpy())

# Save count matrices subset with highly variable genes
gene_train_hvg = gene_train[:, gene_train.var["highly_variable"]].copy()
gene_test_hvg = gene_test[:, gene_test.var["highly_variable"]].copy()
isoform_train_hvg = isoform_train[:, isoform_train.var["highly_variable"]].copy()
isoform_test_hvg = isoform_test[:, isoform_test.var["highly_variable"]].copy()

gene_train_hvg.write(split_dir / "genes_train_hvg_subset.h5ad")
gene_test_hvg.write(split_dir / "genes_test_hvg_subset.h5ad")
isoform_train_hvg.write(split_dir / "isoforms_train_hvg_subset.h5ad")
isoform_test_hvg.write(split_dir / "isoforms_test_hvg_subset.h5ad")

print(f"Selected {split_size} samples ({len(train_cells)} train / {len(test_cells)} test) and saved splits to {split_dir}.")
print(f"Test splits: genes -> {test_gene_path}, isoforms -> {test_isoform_path}.")

# genes_tensor, isoform_proportions, gene_to_iso_map, iso_to_gene_index, isoform_ids, gene_ids = load_geneaware(
#     gene_path=GENE_PATH,
#     isoform_path=ISOFORM_PATH,
#     min_counts=MIN_COUNTS,
#     max_genes=MAX_GENES,
#     max_isoforms=MAX_ISOFORMS,
#     max_samples=MAX_SAMPLES,
#     gene_id_col=None,
#     isoform_id_col=None,
#     seed=SEED,
#     selection_method="hvg",
#     fixed_gene_ids=fixed_gene_ids,
#     fixed_isoform_ids=fixed_isoform_ids,
#     return_gene_ids=True,
# )

# print("Saving preprocessed data...")
# save_preprocessed_data(
#     OUTPUT_PATH,
#     genes_tensor,
#     isoform_proportions,
#     gene_to_iso_map,
#     iso_to_gene_index,
#     isoform_ids,
#     gene_ids=gene_ids,
# )

print("\nDone.")
