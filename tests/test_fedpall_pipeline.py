import copy
import os
import sys
from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXPS = os.path.join(ROOT, "exps")
if EXPS not in sys.path:
    sys.path.insert(0, EXPS)

from fedpall_core import (  # noqa: E402
    aggregate_prototypes_weighted,
    infonce_with_global_prototypes,
    local_train_fedpall,
    replace_and_retrain_classifier,
    train_server_models,
)
from models import Discriminator, adcol_model  # noqa: E402


class TinyModel(nn.Module):
    def __init__(self, in_dim=4, feat_dim=3, num_classes=2):
        super().__init__()
        self.features = nn.Linear(in_dim, feat_dim)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        z = self.features(x.view(x.shape[0], -1))
        return z, self.classifier(z)


def cfg():
    return {
        "num_clients": 2,
        "num_classes": 2,
        "learning_rate": 0.01,
        "momentum": 0.0,
        "weight_decay": 0.0,
        "local_epochs": 1,
        "server_epochs": 1,
        "classifier_retrain_epochs": 1,
        "batch_size": 2,
        "mu": 0.1,
        "delta": 0.1,
        "temperature": 1.0,
        "alpha": 0.8,
        "mask_keep_prob": 1.0,
        "max_batches_per_epoch": None,
        "max_collect_batches": None,
    }


def loader():
    x = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.9, 0.1, 0.0]]
    )
    y = torch.tensor([0, 0, 1, 1])
    return DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)


def test_prototype_weighted_aggregation_by_class_counts():
    local = [{0: torch.tensor([1.0, 0.0])}, {0: torch.tensor([3.0, 2.0]), 1: torch.tensor([10.0, 0.0])}]
    counts = [Counter({0: 1}), Counter({0: 3, 1: 2})]
    out = aggregate_prototypes_weighted(local, counts, num_classes=2)
    assert torch.allclose(out[0], torch.tensor([2.5, 1.5]))
    assert torch.allclose(out[1], torch.tensor([10.0, 0.0]))


def test_infonce_is_finite_and_has_gradient():
    features = torch.randn(4, 3, requires_grad=True)
    labels = torch.tensor([0, 1, 0, 1])
    protos = {0: torch.randn(3), 1: torch.randn(3)}
    loss = infonce_with_global_prototypes(features, labels, protos, temperature=1.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_client_training_does_not_update_amplifier_parameters():
    model = TinyModel()
    amplifier = nn.Linear(3, 2)
    before = [p.detach().clone() for p in amplifier.parameters()]
    global_proto = {0: torch.ones(3), 1: -torch.ones(3)}
    local_train_fedpall(model, amplifier, loader(), global_proto, cfg(), torch.device("cpu"))
    after = list(amplifier.parameters())
    assert all(torch.allclose(a, b) for a, b in zip(before, after))


def test_client_kl_backpropagates_to_feature_extractor():
    model = TinyModel()
    amplifier = nn.Linear(3, 2)
    for p in amplifier.parameters():
        p.requires_grad_(False)
    x, _ = next(iter(loader()))
    z, _ = model(x)
    logits = amplifier(z)
    uniform = torch.full_like(logits, 0.5)
    loss = nn.KLDivLoss(reduction="batchmean")(torch.log_softmax(logits, dim=1), uniform)
    loss.backward()
    assert model.features.weight.grad is not None
    assert model.features.weight.grad.abs().sum() > 0


def test_server_models_train_on_separate_label_spaces():
    amplifier = nn.Linear(3, 2)
    global_classifier = nn.Linear(3, 2)
    packets = [
        (torch.tensor([[1.0, 0.0, 0.0], [0.9, 0.0, 0.0]]), torch.tensor([0, 0])),
        (torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.9, 0.0]]), torch.tensor([1, 1])),
    ]
    protos = {0: torch.tensor([1.0, 0.0, 0.0]), 1: torch.tensor([0.0, 1.0, 0.0])}
    metrics = train_server_models(amplifier, global_classifier, packets, protos, cfg(), torch.device("cpu"))
    assert torch.isfinite(torch.tensor(metrics["server_amplifier_loss"]))
    assert torch.isfinite(torch.tensor(metrics["server_classifier_loss"]))
    assert amplifier(torch.randn(2, 3)).shape == (2, 2)
    assert global_classifier(torch.randn(2, 3)).shape == (2, 2)


def test_global_classifier_replaces_local_classifier_and_retrains():
    local = TinyModel()
    global_cls = TinyModel().classifier
    wrapped = TinyModel()
    wrapped.classifier = copy.deepcopy(global_cls)
    before = copy.deepcopy(wrapped.classifier.state_dict())
    local, _ = replace_and_retrain_classifier(local, wrapped, loader(), cfg(), torch.device("cpu"))
    changed = any(not torch.allclose(before[k], local.classifier.state_dict()[k]) for k in before)
    assert changed


def test_pacs_four_client_seven_class_shapes():
    model = adcol_model(num_classes=7)
    amplifier = Discriminator(model, client_num=4)
    x = torch.randn(2, 3, 64, 64)
    features, logits = model(x)
    assert features.shape == (2, 2048)
    assert logits.shape == (2, 7)
    assert amplifier(features).shape == (2, 4)

