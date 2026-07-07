import copy
import csv
import json
import os
import random
import subprocess
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from models import Discriminator, adcol_model, classifier_model


PACS_DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
PACS_CLASSES = OrderedDict(
    [("dog", 0), ("elephant", 1), ("giraffe", 2), ("guitar", 3), ("horse", 4), ("house", 5), ("person", 6)]
)
PAPER_REFERENCE = {
    "art_painting": 35.6,
    "cartoon": 59.7,
    "photo": 64.7,
    "sketch": 82.2,
    "average": 60.6,
}


@dataclass
class FedPallArtifacts:
    round_metrics: List[Dict[str, float]]
    server_metrics: List[Dict[str, float]]
    best_metrics: Dict[str, object]
    final_metrics: Dict[str, object]


class PACSManifestDataset(Dataset):
    def __init__(self, records: List[Dict[str, object]], transform=None):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"])


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True)


def build_pacs_manifests(data_root: str, output_dir: str, split_seed: int = 0) -> Tuple[dict, dict]:
    raw_root = os.path.join(data_root, "raw_images")
    if not os.path.isdir(raw_root):
        raise FileNotFoundError(f"PACS raw_images directory not found: {raw_root}")

    rng = random.Random(split_seed)
    data_manifest = {
        "data_root": data_root,
        "raw_root": raw_root,
        "domains": PACS_DOMAINS,
        "classes": dict(PACS_CLASSES),
        "domain_class_counts": {},
        "domain_total_counts": {},
    }
    split_manifest = {
        "split_seed": split_seed,
        "split_ratio": {"train": 0.8, "test": 0.2},
        "records": {domain: {"train": [], "test": []} for domain in PACS_DOMAINS},
        "counts": {domain: {"train": {}, "test": {}} for domain in PACS_DOMAINS},
    }

    for domain in PACS_DOMAINS:
        data_manifest["domain_class_counts"][domain] = {}
        domain_total = 0
        for class_name, class_id in PACS_CLASSES.items():
            class_dir = os.path.join(raw_root, domain, class_name)
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"Missing PACS class directory: {class_dir}")
            files = [
                os.path.join(class_dir, name)
                for name in sorted(os.listdir(class_dir))
                if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]
            rng.shuffle(files)
            train_len = int(len(files) * 0.8)
            parts = {"train": files[:train_len], "test": files[train_len:]}
            data_manifest["domain_class_counts"][domain][class_name] = len(files)
            domain_total += len(files)
            for split_name, split_files in parts.items():
                split_manifest["counts"][domain][split_name][class_name] = len(split_files)
                for path in split_files:
                    split_manifest["records"][domain][split_name].append(
                        {"path": path, "class_name": class_name, "label": class_id, "domain": domain}
                    )
        data_manifest["domain_total_counts"][domain] = domain_total

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(data_manifest, f, indent=2, sort_keys=True)
    with open(os.path.join(output_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2, sort_keys=True)
    return data_manifest, split_manifest


def build_pacs_loaders(cfg: dict, split_manifest: dict):
    train_transform = transforms.Compose(
        [
            transforms.Resize([cfg["image_size"], cfg["image_size"]]),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation((-30, 30)),
            transforms.ToTensor(),
        ]
    )
    test_transform = transforms.Compose(
        [transforms.Resize([cfg["image_size"], cfg["image_size"]]), transforms.ToTensor()]
    )
    train_loaders, test_loaders = [], []
    for domain in PACS_DOMAINS:
        train_ds = PACSManifestDataset(split_manifest["records"][domain]["train"], transform=train_transform)
        test_ds = PACSManifestDataset(split_manifest["records"][domain]["test"], transform=test_transform)
        train_ds = maybe_subset(train_ds, cfg.get("max_train_samples_per_client"))
        test_ds = maybe_subset(test_ds, cfg.get("max_test_samples_per_client"))
        train_loaders.append(
            DataLoader(
                train_ds,
                batch_size=cfg["batch_size"],
                shuffle=True,
                num_workers=cfg["num_workers"],
                pin_memory=torch.cuda.is_available(),
            )
        )
        test_loaders.append(
            DataLoader(
                test_ds,
                batch_size=cfg["batch_size"],
                shuffle=False,
                num_workers=cfg["num_workers"],
                pin_memory=torch.cuda.is_available(),
            )
        )
    return train_loaders, test_loaders


def maybe_subset(dataset: Dataset, max_samples: Optional[int]):
    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    if isinstance(dataset, PACSManifestDataset):
        by_class = {class_id: [] for class_id in PACS_CLASSES.values()}
        for idx, row in enumerate(dataset.records):
            by_class[int(row["label"])].append(idx)
        selected = []
        cursor = 0
        while len(selected) < max_samples:
            added = False
            for class_id in PACS_CLASSES.values():
                if cursor < len(by_class[class_id]):
                    selected.append(by_class[class_id][cursor])
                    added = True
                    if len(selected) >= max_samples:
                        break
            if not added:
                break
            cursor += 1
        return Subset(dataset, selected)
    return Subset(dataset, list(range(max_samples)))


def aggregate_prototypes_weighted(
    local_prototypes: List[Dict[int, torch.Tensor]], local_counts: List[Counter], num_classes: int
) -> Dict[int, torch.Tensor]:
    global_proto = {}
    for cls in range(num_classes):
        total = sum(counts.get(cls, 0) for counts in local_counts)
        if total == 0:
            continue
        acc = None
        for proto, counts in zip(local_prototypes, local_counts):
            if cls not in proto or counts.get(cls, 0) == 0:
                continue
            term = proto[cls] * (counts[cls] / total)
            acc = term.clone() if acc is None else acc + term
        if acc is not None:
            global_proto[cls] = acc
    return global_proto


def infonce_with_global_prototypes(
    features: torch.Tensor, labels: torch.Tensor, global_proto: Dict[int, torch.Tensor], temperature: float
) -> torch.Tensor:
    if not global_proto:
        return features.sum() * 0.0
    proto_matrix = torch.stack([global_proto[i].to(features.device) for i in sorted(global_proto.keys())], dim=0)
    proto_labels = torch.tensor(sorted(global_proto.keys()), device=features.device)
    feature_norm = F.normalize(features, dim=1)
    proto_norm = F.normalize(proto_matrix, dim=1)
    logits = feature_norm @ proto_norm.T / temperature
    positive = labels.view(-1, 1).eq(proto_labels.view(1, -1))
    if not positive.any(dim=1).all():
        valid = positive.any(dim=1)
        logits = logits[valid]
        positive = positive[valid]
        if logits.numel() == 0:
            return features.sum() * 0.0
    log_probs = F.log_softmax(logits, dim=1)
    return -(log_probs * positive.float()).sum(dim=1).mean()


def local_train_fedpall(model, amplifier, train_loader, global_proto, cfg, device):
    model.train()
    amplifier.eval()
    for p in amplifier.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg["learning_rate"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"]
    )
    ce = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")
    local_proto, local_counts = {}, Counter()
    all_features, all_labels = [], []

    for _ in range(cfg["local_epochs"]):
        for batch_idx, (images, labels) in enumerate(train_loader):
            if cfg.get("max_batches_per_epoch") and batch_idx >= cfg["max_batches_per_epoch"]:
                break
            images, labels = images.to(device).float(), labels.to(device).long()
            features, logits = model(images)
            ce_loss = ce(logits, labels)
            client_logits = amplifier(features)
            uniform = torch.full_like(client_logits, 1.0 / cfg["num_clients"])
            kl = kl_loss(F.log_softmax(client_logits, dim=1), uniform)
            info = infonce_with_global_prototypes(features, labels, global_proto, cfg["temperature"])
            loss = ce_loss + cfg["mu"] * kl + cfg["delta"] * info
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite local loss: {loss.item()}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(train_loader):
            if cfg.get("max_collect_batches") and batch_idx >= cfg["max_collect_batches"]:
                break
            images, labels = images.to(device).float(), labels.to(device).long()
            features, _ = model(images)
            all_features.append(features.detach())
            all_labels.append(labels.detach())
            for feature, label in zip(features, labels):
                cls = int(label.item())
                local_counts[cls] += 1
                local_proto.setdefault(cls, []).append(feature.detach().clone())
    averaged = {cls: torch.stack(items, dim=0).mean(dim=0) for cls, items in local_proto.items()}
    return copy.deepcopy(model), averaged, local_counts, torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


def make_masked_mixed_features(features, labels, global_proto, client_id, cfg, device):
    rows = []
    for feature, label in zip(features, labels):
        cls = int(label.item())
        proto = global_proto[cls].to(device)
        mixed = cfg["alpha"] * feature.to(device) + (1.0 - cfg["alpha"]) * proto
        mask = torch.bernoulli(torch.full_like(mixed, cfg["mask_keep_prob"]))
        rows.append(mixed * mask)
    mixed_features = torch.stack(rows, dim=0)
    client_ids = torch.full((mixed_features.shape[0],), client_id, dtype=torch.long, device=device)
    return mixed_features, labels.to(device).long(), client_ids


def train_server_models(amplifier, global_classifier, local_feature_packets, global_proto, cfg, device):
    mixed_class, mixed_client = [], []
    for client_id, (features, labels) in enumerate(local_feature_packets):
        x, y_cls, y_client = make_masked_mixed_features(features, labels, global_proto, client_id, cfg, device)
        mixed_class.append((x, y_cls))
        mixed_client.append((x, y_client))
    x_cls = torch.cat([x for x, _ in mixed_class], dim=0)
    y_cls = torch.cat([y for _, y in mixed_class], dim=0)
    x_client = torch.cat([x for x, _ in mixed_client], dim=0)
    y_client = torch.cat([y for _, y in mixed_client], dim=0)

    ce = nn.CrossEntropyLoss()
    amp_opt = torch.optim.SGD(
        amplifier.parameters(), lr=cfg["learning_rate"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"]
    )
    cls_opt = torch.optim.SGD(
        global_classifier.parameters(),
        lr=cfg["learning_rate"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )
    last_amp_loss, last_cls_loss = 0.0, 0.0
    amplifier.train()
    global_classifier.train()
    perm = torch.randperm(x_cls.shape[0], device=device)
    for _ in range(cfg["server_epochs"]):
        for start in range(0, x_cls.shape[0], cfg["batch_size"]):
            idx = perm[start : start + cfg["batch_size"]]
            pred = global_classifier(x_cls[idx])
            loss = ce(pred, y_cls[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite server classifier loss: {loss.item()}")
            cls_opt.zero_grad()
            loss.backward()
            cls_opt.step()
            last_cls_loss = float(loss.detach().cpu())
        for start in range(0, x_client.shape[0], cfg["batch_size"]):
            idx = perm[start : start + cfg["batch_size"]]
            pred = amplifier(x_client[idx])
            loss = ce(pred, y_client[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite server amplifier loss: {loss.item()}")
            amp_opt.zero_grad()
            loss.backward()
            amp_opt.step()
            last_amp_loss = float(loss.detach().cpu())
    return {"server_classifier_loss": last_cls_loss, "server_amplifier_loss": last_amp_loss}


def replace_and_retrain_classifier(local_model, global_classifier, train_loader, cfg, device):
    local_model.classifier.load_state_dict(copy.deepcopy(global_classifier.classifier.state_dict()))
    for p in local_model.features.parameters():
        p.requires_grad_(False)
    for p in local_model.classifier.parameters():
        p.requires_grad_(True)
    local_model.train()
    optimizer = torch.optim.SGD(
        local_model.classifier.parameters(),
        lr=cfg["learning_rate"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )
    ce = nn.CrossEntropyLoss()
    last_loss = 0.0
    for _ in range(cfg["classifier_retrain_epochs"]):
        for batch_idx, (images, labels) in enumerate(train_loader):
            if cfg.get("max_batches_per_epoch") and batch_idx >= cfg["max_batches_per_epoch"]:
                break
            images, labels = images.to(device).float(), labels.to(device).long()
            _, logits = local_model(images)
            loss = ce(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite classifier retrain loss: {loss.item()}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach().cpu())
    for p in local_model.features.parameters():
        p.requires_grad_(True)
    return copy.deepcopy(local_model), last_loss


@torch.no_grad()
def evaluate_domains(local_models, test_loaders, device):
    ce = nn.CrossEntropyLoss()
    metrics = {}
    for domain, model, loader in zip(PACS_DOMAINS, local_models, test_loaders):
        model.eval()
        total_loss, total_correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device).float(), labels.to(device).long()
            _, logits = model(images)
            total_loss += ce(logits, labels).item()
            total_correct += logits.argmax(dim=1).eq(labels).sum().item()
            total += labels.numel()
        metrics[f"{domain}_acc"] = 100.0 * total_correct / max(total, 1)
        metrics[f"{domain}_loss"] = total_loss / max(len(loader), 1)
    metrics["average_acc"] = float(np.mean([metrics[f"{domain}_acc"] for domain in PACS_DOMAINS]))
    return metrics


def write_environment(output_dir: str):
    lines = [f"python: {sys.version}", f"executable: {sys.executable}"]
    try:
        lines.extend(
            [
                f"torch: {torch.__version__}",
                f"cuda_available: {torch.cuda.is_available()}",
                f"cuda_version: {torch.version.cuda}",
                f"cuda_device_count: {torch.cuda.device_count()}",
            ]
        )
        if torch.cuda.is_available():
            lines.append(f"cuda_device_0: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        lines.append(f"torch_error: {exc!r}")
    with open(os.path.join(output_dir, "environment.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.getcwd(), text=True).strip()
    except Exception:
        commit = "unknown"
    with open(os.path.join(output_dir, "git_commit.txt"), "w", encoding="utf-8") as f:
        f.write(commit + "\n")


def run_fedpall(cfg: dict) -> FedPallArtifacts:
    cfg = dict(cfg)
    set_seed(int(cfg["seed"]))
    device = torch.device(cfg["device"] if torch.cuda.is_available() and cfg["device"].startswith("cuda") else "cpu")
    cfg["device"] = str(device)
    cfg["num_classes"] = 7
    cfg["num_clients"] = 4
    output_dir = cfg["output_dir"].format(seed=cfg["seed"])
    cfg["output_dir"] = output_dir
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
    save_yaml(cfg, os.path.join(output_dir, "resolved_config.yaml"))
    write_environment(output_dir)

    _, split_manifest = build_pacs_manifests(cfg["data_root"], output_dir, split_seed=cfg["split_seed"])
    train_loaders, test_loaders = build_pacs_loaders(cfg, split_manifest)

    global_model = adcol_model(num_classes=cfg["num_classes"]).to(device)
    local_models = [copy.deepcopy(global_model).to(device) for _ in PACS_DOMAINS]
    amplifier = Discriminator(global_model, cfg["num_clients"]).to(device)
    global_classifier = classifier_model(None, cfg["num_classes"]).to(device)

    round_metrics, server_metrics = [], []
    best_average, best_metrics = -1.0, {}
    global_proto = {}
    for round_idx in range(cfg["rounds"]):
        local_protos, local_counts, local_packets = [], [], []
        print(f"[round {round_idx}] local_train_begin", flush=True)
        for client_id, loader in enumerate(train_loaders):
            local_models[client_id], proto, counts, features, labels = local_train_fedpall(
                local_models[client_id], copy.deepcopy(amplifier), loader, global_proto, cfg, device
            )
            local_protos.append(proto)
            local_counts.append(counts)
            local_packets.append((features, labels))
        global_proto = aggregate_prototypes_weighted(local_protos, local_counts, cfg["num_classes"])
        print(f"[round {round_idx}] prototypes classes={sorted(global_proto.keys())}", flush=True)

        server_row = {"round": round_idx}
        server_row.update(train_server_models(amplifier, global_classifier, local_packets, global_proto, cfg, device))
        server_metrics.append(server_row)
        print(
            f"[round {round_idx}] server_update classifier_loss={server_row['server_classifier_loss']:.6f} "
            f"amplifier_loss={server_row['server_amplifier_loss']:.6f}",
            flush=True,
        )

        retrain_losses = {}
        for client_id, loader in enumerate(train_loaders):
            local_models[client_id], retrain_loss = replace_and_retrain_classifier(
                local_models[client_id], global_classifier, loader, cfg, device
            )
            retrain_losses[f"{PACS_DOMAINS[client_id]}_classifier_retrain_loss"] = retrain_loss
        print(f"[round {round_idx}] classifier_replacement_retrain done", flush=True)

        eval_row = {"round": round_idx}
        eval_row.update(evaluate_domains(local_models, test_loaders, device))
        eval_row.update(retrain_losses)
        round_metrics.append(eval_row)
        if eval_row["average_acc"] > best_average:
            best_average = eval_row["average_acc"]
            best_metrics = dict(eval_row)
            for domain, model in zip(PACS_DOMAINS, local_models):
                torch.save(model.state_dict(), os.path.join(output_dir, "checkpoints", f"best_{domain}.pth"))
        torch.save(
            {"amplifier": amplifier.state_dict(), "global_classifier": global_classifier.state_dict()},
            os.path.join(output_dir, "checkpoints", "server_latest.pth"),
        )
        print(f"[round {round_idx}] average_acc={eval_row['average_acc']:.4f}", flush=True)

    final_metrics = dict(round_metrics[-1]) if round_metrics else {}
    write_csv(os.path.join(output_dir, "round_metrics.csv"), round_metrics)
    write_csv(os.path.join(output_dir, "server_metrics.csv"), server_metrics)
    write_json(os.path.join(output_dir, "best_metrics.json"), best_metrics)
    write_json(os.path.join(output_dir, "final_metrics.json"), final_metrics)
    return FedPallArtifacts(round_metrics, server_metrics, best_metrics, final_metrics)


def write_csv(path: str, rows: List[Dict[str, object]]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str, data: Dict[str, object]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
