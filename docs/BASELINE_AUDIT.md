# FedPall PACS Baseline Audit

Scope: ICCV 2025 FedPall original baseline only. This audit excludes SVD, dual branch models, private adapters, secure aggregation, differential privacy, probabilistic fusion, conditional Amplifier, and any later experimental modules.

## Environment Check

- Repository: `/workspace/FedPall`
- Current commit during audit: `e08e675`
- Python: 3.13.12 at `/root/miniconda3/bin/python`
- PyTorch: 2.12.0+cu130
- Torchvision: 0.27.0+cu130
- CUDA: available, CUDA 13.0, 4 GPUs
- GPU 0: NVIDIA GeForce RTX 3090
- No package upgrade or downgrade was performed.

## Four-Stage Mapping

| FedPall stage | Paper requirement | Original repository implementation | Baseline implementation after fix |
|---|---|---|---|
| 1. Local prototype generation | `c_n^k = mean G_n(x)` and server weighted by class counts | `LocalUpdate.compute_proto_debug` computes class means from collected features; `ours` calls `get_mean`, but `get_mean` normalizes each local prototype before weighting. | `exps/fedpall_core.py::aggregate_prototypes_weighted` aggregates raw local prototypes by `N_n^k / sum_j N_j^k`. |
| 2. Client local training | `CE + mu KL + delta InfoNCE`; global Amplifier frozen, gradients flow through Amplifier output to encoder | `update_weights_ours_debug` computes CE, KL, and prototype contrastive loss. Discriminator is passed as `copy.deepcopy(discriminator)`, so server Amplifier is not updated locally. Features are not detached before KL, so encoder receives gradients. | `local_train_fedpall` explicitly freezes Amplifier parameters with `requires_grad_(False)` but calls it normally, without `torch.no_grad` and without detaching features. |
| 3. Server training | `r = alpha z + (1-alpha)G`; Bernoulli mask; train Amplifier with `client_id`; train global classifier with class label | `ours` mixes collected features with global prototypes, applies a random mask, then trains `global_classifier` on class labels and `discriminator` on client IDs. | `train_server_models` and `make_masked_mixed_features` implement masked mixed features and separate label spaces for Amplifier and global classifier. |
| 4. Global classifier replacement and local retraining | Download `C_g`, replace local classifier, retrain classifier on local data | `update_weights_ours_debug` copies `global_classifier` into the local classifier at the start of the next round, but no explicit post-server replacement plus classifier-only retraining step exists. | `replace_and_retrain_classifier` loads `global_classifier.classifier` into every local model, freezes the feature extractor, and retrains the classifier on local data after each server update. |

## Required Issue Checklist

| Item | Original status | Fix/status |
|---|---|---|
| Default `lr=1e-3` conflicts with PACS paper `0.01` | Yes. `exps/option.py` default is `1e-3`; main PACS branch does not override lr. | `configs/fedpall_pacs_paper.yaml` sets `learning_rate: 0.01`. |
| Default `wk_iters=1` conflicts with PACS local epoch 10 | Yes in parser default, but main PACS branch sets `args.wk_iters = 10`. | Config sets `local_epochs: 10`; smoke overrides to 1. |
| Default `num_users=5` conflicts with PACS 4 domains | Yes in parser default, but main PACS branch sets `args.num_users = 4`. | Config sets and runtime enforces `num_clients: 4`. |
| `mode='ours'` calls full FedPall | Partially. It calls CE/KL/InfoNCE-like local training, prototype aggregation, masked mixed features, server Amplifier, and global classifier. It lacks explicit post-server replacement/retrain. | New baseline path implements all four stages. |
| Amplifier frozen on client while preserving encoder gradient | Mostly yes: original passes a deep copy not in optimizer and does not detach `rep`. | Explicitly frozen, no feature detach, covered by tests. |
| Global classifier replaced and retrained | Original only copies classifier at next local-training entry, with full model training, not explicit classifier-only retraining. | Implemented explicitly after server update, covered by tests. |
| Prototype aggregation weighted by class sample counts | Original `proto_aggregation` is weighted, but `ours` uses `get_mean`, which normalizes local prototypes before weighting. | Raw count-weighted aggregation implemented. |
| Server Amplifier and global classifier use masked mixed features | Original `ours` does this. | Preserved and logged. |
| PACS split per domain 8:2 | `data/PACS/data_pre.py` does 8:2 per class using file order, but the runtime loader reads `../data/PACS/*_train.pkl`, not `/workspace/FedPHA/DATA/PACS`. | `build_pacs_manifests` reads `/workspace/FedPHA/DATA/PACS/raw_images`, creates fixed per-class 8:2 split with `split_seed: 0`, and saves manifests. |
| Empty class risk | Original code does not validate all PACS classes exist in every domain. | Manifest builder requires all 7 class directories and records counts. |
| Shape mismatch risk | Original architecture is correct for PACS only after setting `num_classes=7`, `num_users=4`. | Tests check ResNet-50 feature `(N,2048)`, classifier `(N,7)`, Amplifier `(N,4)`. |
| Wrong detach risk | Original KL path does not detach `rep`; prototype collection detaches after local training, which is expected for server feature transfer. | KL gradient test verifies encoder receives gradients. |
| Wrong device risk | Original mixes CPU/GPU tensors in some paths but usually moves tensors to `args.device`. | New baseline consistently moves tensors to resolved device. |
| Train/test leakage | Original relies on existing pickle files and does not emit split manifest. | Fixed split manifest is saved and train/test records are separate. |

## PACS Data And Preprocessing

Configured data root:

`/workspace/FedPHA/DATA/PACS`

Expected raw layout:

`/workspace/FedPHA/DATA/PACS/raw_images/{art_painting,cartoon,photo,sketch}/{dog,elephant,giraffe,guitar,horse,house,person}/...`

The baseline creates:

- `data_manifest.json`: class/domain counts from raw files.
- `split_manifest.json`: fixed 8:2 per-class split, shared by all training seeds because `split_seed` is fixed at 0.

Transforms inherited from original PACS loader in `exps/util.py`:

- Train: resize to `64x64`, random horizontal flip, random rotation in `[-30, 30]`, tensor conversion.
- Test: resize to `64x64`, tensor conversion.

## Architecture

- Feature extractor/classifier: `exps/models.py::adcol_model`
- ResNet-50 with `weights=None`
- Feature dimension: 2048
- Classifier: `2048 -> 512 -> 512 -> K`
- Amplifier: `exps/models.py::Discriminator`, `2048 -> 512 -> 512 -> N_clients`

No pretrained ResNet is enabled.

## Undetermined Items

The following details are not fully specified by the paper text available in the repository and are therefore fixed transparently rather than claimed as paper facts:

- Classifier-only retraining epoch count after `C_g` replacement. Baseline config uses `classifier_retrain_epochs: 1`.
- Server classifier/Amplifier epoch count. Original code uses `adcol_epoch=3` for office/PACS, so baseline uses `server_epochs: 3`.
- Mask keep probability. Original code uses `p=0.9`, so baseline uses `mask_keep_prob: 0.9`.
- Mix coefficient sampling. Original code samples from a range controlled by `uniform_left/uniform_right`; the paper formula uses `alpha`. Baseline fixes `alpha: 0.8` from the original default lower endpoint and records it in config.
- Exact PACS image size is not specified in the prompt; original PACS branch uses `size=64`, so baseline uses `image_size: 64`.
- Exact optimizer momentum and weight decay are not stated in the prompt; original server optimizers use `momentum=0.9`, `weight_decay=1e-5`. Baseline applies the same values consistently.

## Mode And Parameter Mapping Before Formal Training

Recommended baseline entry:

`python scripts/run_fedpall_baseline.py --config configs/fedpall_pacs_paper.yaml --seed 0`

Important mapping:

- `rounds` -> global communication rounds.
- `local_epochs` -> local worker epochs.
- `mu` -> KL coefficient.
- `delta` -> InfoNCE coefficient.
- `server_epochs` -> server Amplifier and global classifier training epochs.
- `classifier_retrain_epochs` -> local classifier-only retraining after global classifier replacement.

