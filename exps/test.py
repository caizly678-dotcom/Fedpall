import data_utils
from option import args_parser
from util import *
import torch
import numpy as np
from models import *
import os

def test_ours(args, local_model, test_loader):
    correct = 0
    local_model.eval()
    train_iter = iter(test_loader)
    for batch_idx in range(len(train_iter)):
        images, labels = next(train_iter)
        images, labels = images.to(args.device).float(), labels.to(args.device).long()
        rep, logits = local_model(images)
        pred = logits.data.max(1)[1]
        correct += pred.eq(labels.view(-1)).sum().item()
    acc = correct / len(test_loader.dataset)  
    return acc

def resolve_weights_path(args, dataset):
    candidates = [
        os.path.join("weights", str(args.seed), args.dataset, f"best_local_model_{dataset}.pth"),
        os.path.join("weights", "weights", str(args.seed), args.dataset, f"best_local_model_{dataset}.pth"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Missing model weights. Checked: " + ", ".join(candidates)
    )

if __name__ == "__main__":
    args = args_parser()
    seeds = [0,1,2]
    test_acc = []
    for seed in seeds:
        args.seed = seed
        accs = []
        if args.dataset == "office":
            args.num_classes = 10
            args.num_users = 4
            args.size = 64
            args.batch = 32
            datasets_name = ["amazon", "caltech", "dslr", "webcam"]
            _, test_loader_list = prepare_data_office_feature_noniid(args=args)
        elif args.dataset == "digit":
            args.num_classes = 10
            args.num_users = 5
            args.size = 28
            args.batch = 64
            datasets_name = ["MNIST", "SVHN", "USPS", "SynthDigits", "MNIST-M"]
            _, test_loader_list = prepare_data_digit_feature_noniid(args=args)
        elif args.dataset == "PACS":
            args.num_classes = 7
            args.num_users = 4
            args.size = 64
            args.batch = 32
            datasets_name = ["art_painting", "cartoon", "photo", "sketch"]
            _, test_loader_list = prepare_data_PACS_feature_noniid(args=args)
        print(args)
        for idx, dataset in enumerate(datasets_name):
            weights_path = resolve_weights_path(args, dataset)
            # load best model weight
            model = adcol_model(args.num_classes).to(args.device)
            model.load_state_dict(torch.load(weights_path, weights_only=False, map_location=args.device))
            acc = test_ours(args, model, test_loader_list[idx])
            accs.append(acc)
        test_acc.append(accs)
    test_acc = np.array(test_acc)
    for idx, dataset in enumerate(datasets_name):
        best_acc = sum(test_acc[:, idx]) / len(test_acc[:, idx])
        print(f"accuracy of {dataset} in {args.dataset} is {best_acc}")
        
