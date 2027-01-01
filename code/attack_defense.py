import json
import math
import sys
import traceback
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

import torch

from attacker_defender import Attacker as SigmaAttacker
from datasets import load_dataset
from gnnguard import GNNGuardNodeClassifier
from main import seed_everything
from mfd_defense import MFDDefense
from models import NodeClassifier
from sybilrank_defense import SybilRankDefense
from tdgia_attacker import TDGIAAttacker
from trainer import Trainer
from transforms import FeaturePerturbation, LabelPerturbation
from utils import add_parameters_as_argument, colored_text, from_args, measure_runtime, print_args

def normalize_defense_type(defense_type):
    return str(defense_type).lower()

def run_single_experiment(args, data_to_use, model_cls=NodeClassifier):
    try:
        data = data_to_use.clone().to(args.device)
        model = from_args(model_cls, args, input_dim=data.num_features, num_classes=data.num_classes)
        trainer = from_args(Trainer, args, logger=None)
        trainer.max_epochs = args.max_epochs
        best_metrics = trainer.fit(model, data)
        return best_metrics["test/acc"]
    except Exception as exc:
        print(f"An error occurred during a single training run: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 0.0

def get_baseline_accuracy(args, original_data):
    print(colored_text("\n--- Running Baseline ---", "green"))
    baseline_data = original_data.clone()
    baseline_data = FeaturePerturbation(
        mechanism=args.mechanism,
        x_eps=args.x_eps,
        data_range=args.data_range,
    )(baseline_data)
    baseline_data = LabelPerturbation(y_eps=args.y_eps)(baseline_data)
    baseline_acc = run_single_experiment(args, baseline_data)
    print(colored_text(f"Baseline Accuracy: {baseline_acc:.2f}%", "yellow"))
    return baseline_acc, baseline_data

def parse_attack_z(args, original_dataset):
    z_str = str(args.attack_z)
    if "/" in z_str:
        parts = z_str.split("/")
        args.attack_z = max(1, int(original_dataset.num_features / int(parts[1])))
    else:
        args.attack_z = int(z_str)

def assemble_sigma_data(args, original_dataset, baseline_data, poisoned_graph, fake_labels):
    final_data = poisoned_graph
    if args.attack_type == "input":
        final_data.y = torch.cat([original_dataset.y, fake_labels], dim=0)
        final_data = FeaturePerturbation(
            mechanism=args.mechanism,
            x_eps=args.x_eps,
            data_range=args.data_range,
        )(final_data)
        final_data = LabelPerturbation(y_eps=args.y_eps)(final_data)
    elif args.attack_type == "output":
        final_data.y = torch.cat([baseline_data.y, fake_labels], dim=0)
        final_data.T = baseline_data.T
    else:
        raise ValueError(f"Unsupported SIGMA attack type: {args.attack_type}")
    return final_data

def run_sigma_attack(args, original_dataset, baseline_data):
    print(colored_text("\n--- Running SIGMA Attack ---", "red"))
    attacker = SigmaAttacker(data=original_dataset.clone(), args=args)
    real_x = original_dataset.x if args.attack_type == "input" else baseline_data.x
    poisoned_graph, _, fake_labels, _, _ = attacker.get_poisoned_data(
        defense_type="none",
        perturbed_real_x=real_x,
    )
    attack_data = assemble_sigma_data(args, original_dataset, baseline_data, poisoned_graph, fake_labels)
    attack_acc = run_single_experiment(args, attack_data)
    stats = {
        "attacker": attacker,
        "fake_labels": fake_labels,
        "fake_train_mask": True,
        "fake_label_mode": args.label_popularity,
        "num_fake_nodes": int(attacker.num_fake_nodes),
        "num_fake_edges": "N/A",
    }
    return attack_acc, stats, attack_data

def run_tdgia_attack(args, original_dataset):
    if args.attack_type != "input":
        raise ValueError("TDGIA is input-only because fake features are generated before LDP.")

    print(colored_text("\n--- Running TDGIA Attack ---", "red"))
    attacker = TDGIAAttacker(data=original_dataset.clone().to(args.device), args=args)
    poisoned_graph, _, _, _, tdgia_stats = attacker.get_poisoned_data()
    attack_data = FeaturePerturbation(
        mechanism=args.mechanism,
        x_eps=args.x_eps,
        data_range=args.data_range,
    )(poisoned_graph)
    attack_data = LabelPerturbation(y_eps=args.y_eps)(attack_data)
    attack_acc = run_single_experiment(args, attack_data)
    stats = {
        "attacker": attacker,
        "fake_labels": None,
        "fake_train_mask": True,
        "fake_label_mode": "random-ldp",
        "num_fake_nodes": tdgia_stats.num_fake_nodes,
        "num_fake_edges": tdgia_stats.num_fake_edges,
    }
    return attack_acc, stats, attack_data

def run_legacy_sigma_defense(args, original_dataset, baseline_data, attack_stats):
    defense_type = args.defense_type
    defense_param = args.defense_param
    attacker = attack_stats["attacker"]
    fake_labels = attack_stats["fake_labels"]

    if defense_type == "gamma" and defense_param <= 0:
        return None, {"tpr": 0.0, "fpr": 0.0}
    if defense_type in {"jaccard", "homophily"} and defense_param < 0:
        return None, {"tpr": 0.0, "fpr": 0.0}

    print(colored_text(f"\n--- Running {defense_type.upper()} Defense ---", "green"))
    poisoned_graph, _, _, defense_stats, _ = attacker.get_poisoned_data(
        defense_type=defense_type,
        defense_param=defense_param,
        perturbed_real_x=baseline_data.x,
    )

    if defense_type in {"jaccard", "homophily"}:
        print(colored_text("Pruning detection finished; retraining is skipped for this defense.", "yellow"))
        return "Skipped", defense_stats

    defense_data = assemble_sigma_data(args, original_dataset, baseline_data, poisoned_graph, fake_labels)
    defense_acc = run_single_experiment(args, defense_data)
    print(colored_text(f"Defense Accuracy: {defense_acc:.2f}%", "yellow"))
    return defense_acc, defense_stats

def run_gnnguard_defense(args, attack_data):
    print(colored_text("\n--- Running GNNGuard Defense ---", "green"))
    defense_acc = run_single_experiment(args, attack_data, model_cls=GNNGuardNodeClassifier)
    print(colored_text(f"GNNGuard Defense Accuracy: {defense_acc:.2f}%", "yellow"))
    return defense_acc, {}

def run_mfd_defense(args, attack_data, attack_stats):
    if args.mechanism != "mbm":
        raise ValueError("MFD is designed for mechanism=mbm.")

    print(colored_text("\n--- Running MFD Defense ---", "green"))
    filter_ratio = args.mfd_filter_ratio
    if filter_ratio is None:
        filter_ratio = args.defense_param

    defender = MFDDefense(
        x_eps=args.x_eps,
        data_range=args.data_range,
        attack_m=args.attack_m,
        filter_ratio=filter_ratio,
        min_support=args.mfd_min_support,
        z_threshold=args.mfd_z_threshold,
        pair_weight=args.mfd_pair_weight,
        tol=args.mfd_tol,
    )
    defended_data, defense_stats = defender(attack_data)
    suspicious_mask = defense_stats.pop("suspicious_mask")

    fake_count = attack_stats.get("num_fake_nodes", 0)
    if isinstance(fake_count, int) and fake_count > 0 and suspicious_mask.numel() >= fake_count:
        real_count = suspicious_mask.numel() - fake_count
        fake_suspicious = suspicious_mask[real_count:].sum().item()
        real_suspicious = suspicious_mask[:real_count].sum().item()
        defense_stats["tpr"] = fake_suspicious / fake_count
        defense_stats["fpr"] = real_suspicious / max(1, real_count)
    else:
        defense_stats["tpr"] = 0.0
        defense_stats["fpr"] = 0.0

    defense_acc = run_single_experiment(args, defended_data)
    print(colored_text(f"MFD Defense Accuracy: {defense_acc:.2f}%", "yellow"))
    return defense_acc, defense_stats

def run_sybilrank_defense(args, attack_data, attack_stats):
    print(colored_text("\n--- Running SybilRank Defense ---", "green"))
    filter_ratio = args.sybilrank_filter_ratio
    if filter_ratio is None:
        filter_ratio = args.defense_param

    fake_count = attack_stats.get("num_fake_nodes", 0)
    if not isinstance(fake_count, int) or fake_count <= 0:
        raise ValueError("SybilRank requires attack statistics with num_fake_nodes.")

    real_count = attack_data.num_nodes - fake_count
    trusted_mask = torch.zeros(attack_data.num_nodes, dtype=torch.bool, device=attack_data.x.device)
    trusted_mask[:real_count] = attack_data.train_mask[:real_count]

    defender = SybilRankDefense(
        filter_ratio=filter_ratio,
        seed_ratio=args.sybilrank_seed_ratio,
        propagation_steps=args.sybilrank_propagation_steps,
        seed=args.sybilrank_seed,
    )
    defended_data, defense_stats = defender(attack_data, trusted_mask)
    suspicious_mask = defense_stats["suspicious_mask"]

    fake_suspicious = suspicious_mask[real_count:].sum().item()
    real_suspicious = suspicious_mask[:real_count].sum().item()
    defense_stats["tpr"] = fake_suspicious / fake_count
    defense_stats["fpr"] = real_suspicious / max(1, real_count)

    defense_acc = run_single_experiment(args, defended_data)
    print(colored_text(f"SybilRank Defense Accuracy: {defense_acc:.2f}%", "yellow"))
    return defense_acc, defense_stats

@measure_runtime
def main():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    group_dataset = parser.add_argument_group("dataset arguments")
    add_parameters_as_argument(load_dataset, group_dataset)
    group_model = parser.add_argument_group("model arguments")
    add_parameters_as_argument(NodeClassifier, group_model)
    group_trainer = parser.add_argument_group("trainer arguments")
    add_parameters_as_argument(Trainer, group_trainer)

    group_perturb = parser.add_argument_group("LDP perturbation arguments")
    group_perturb.add_argument("-m", "--mechanism", type=str, default="mbm")
    group_perturb.add_argument("-ex", "--x-eps", type=float, default=float("inf"))
    group_perturb.add_argument("-ey", "--y-eps", type=float, default=float("inf"))

    group_expr = parser.add_argument_group("experiment arguments")
    group_expr.add_argument("-s", "--seed", type=int, default=12345)
    group_expr.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    group_expr.add_argument("--intermediate-data-root", type=str, default="intermediate_data")

    group_attack = parser.add_argument_group("attack arguments")
    group_attack.add_argument("--attack-enabled", action="store_true")
    group_attack.add_argument("--attack-method", type=str, default="sigma", choices=["sigma", "tdgia"])
    group_attack.add_argument("--attack-type", type=str, default="input", choices=["input", "output"])
    group_attack.add_argument("--target-selection", type=str, default="high-influence")
    group_attack.add_argument("--poison-strategy", type=str, default="random-index-based")
    group_attack.add_argument("--influence-ratio", type=float, default=0.15)
    group_attack.add_argument("--k-edges", type=int, default=4)
    group_attack.add_argument("--edge-strategy", type=str, default="1-hop-1-to-1")
    group_attack.add_argument("--direct-target-fanout", type=int, default=1)
    group_attack.add_argument("--attack-m", type=int, default=-1)
    group_attack.add_argument("--attack-z", type=str, default="128")
    group_attack.add_argument("--label-popularity", type=str, default="popular")
    group_attack.add_argument("--attack-stealth-quantile", type=float, default=0)
    group_attack.add_argument("--reject-prob", type=float, default=0.0)
    group_attack.add_argument("--mean-noise-c", type=float, default=0.0)
    group_attack.add_argument("--observe-prob", type=float, default=1.0)

    group_defense = parser.add_argument_group("defense arguments")
    group_defense.add_argument(
        "--defense-type",
        type=str,
        default="none",
        choices=["none", "gamma", "jaccard", "homophily", "gnnguard", "mfd", "sybilrank"],
    )
    group_defense.add_argument("--defense-param", type=float, default=0.0)
    group_defense.add_argument("--gnnguard-prune-threshold", type=float, default=0.5)
    group_defense.add_argument("--gnnguard-memory-init", type=float, default=0.5)
    group_defense.add_argument("--gnnguard-guard-kprop", action="store_true", default=False)
    group_defense.add_argument("--mfd-filter-ratio", type=float, default=None)
    group_defense.add_argument("--mfd-min-support", type=int, default=3)
    group_defense.add_argument("--mfd-z-threshold", type=float, default=3.0)
    group_defense.add_argument("--mfd-pair-weight", type=float, default=1.0)
    group_defense.add_argument("--mfd-tol", type=float, default=1e-6)
    group_defense.add_argument("--sybilrank-filter-ratio", type=float, default=None)
    group_defense.add_argument("--sybilrank-seed-ratio", type=float, default=0.05)
    group_defense.add_argument("--sybilrank-propagation-steps", type=int, default=20)
    group_defense.add_argument("--sybilrank-seed", type=int, default=12345)

    group_tdgia = parser.add_argument_group("TDGIA arguments")
    group_tdgia.add_argument("--tdgia-surrogate-epochs", type=int, default=300)
    group_tdgia.add_argument("--tdgia-feature-epochs", type=int, default=200)
    group_tdgia.add_argument("--tdgia-lr", type=float, default=0.01)
    group_tdgia.add_argument("--tdgia-step-rate", type=float, default=0.2)
    group_tdgia.add_argument("--tdgia-surrogate-hidden-dim", type=int, default=16)

    args = parser.parse_args()
    args.defense_type = normalize_defense_type(args.defense_type)
    print_args(args)

    if args.seed:
        seed_everything(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "mps"
    if args.device == "mps" and not torch.backends.mps.is_available():
        args.device = "cpu"
    print(colored_text(f"--- Running on device: {args.device.upper()} ---", "cyan"))

    original_dataset = from_args(load_dataset, args)
    parse_attack_z(args, original_dataset)
    baseline_acc, baseline_data = get_baseline_accuracy(args, original_dataset)

    attack_acc = "N/A"
    defense_acc = "N/A"
    defense_stats = {"tpr": 0.0, "fpr": 0.0}
    attack_stats = {
        "fake_train_mask": "N/A",
        "fake_label_mode": "N/A",
        "num_fake_nodes": "N/A",
        "num_fake_edges": "N/A",
    }
    attack_data = None

    if args.attack_enabled:
        if args.attack_method == "sigma":
            attack_acc, attack_stats, attack_data = run_sigma_attack(args, original_dataset, baseline_data)
        elif args.attack_method == "tdgia":
            attack_acc, attack_stats, attack_data = run_tdgia_attack(args, original_dataset)
        else:
            raise ValueError(f"Unknown attack method: {args.attack_method}")
        print(colored_text(f"Attack Accuracy: {attack_acc:.2f}%", "yellow"))

        if args.defense_type == "none":
            defense_acc = attack_acc
        elif args.defense_type in {"gamma", "jaccard", "homophily"}:
            if args.attack_method != "sigma":
                raise ValueError(f"{args.defense_type} defense is only supported for attack_method=sigma.")
            defense_acc, defense_stats = run_legacy_sigma_defense(args, original_dataset, baseline_data, attack_stats)
            if defense_acc is None:
                defense_acc = attack_acc
        elif args.defense_type == "gnnguard":
            defense_acc, defense_stats = run_gnnguard_defense(args, attack_data)
        elif args.defense_type == "mfd":
            defense_acc, defense_stats = run_mfd_defense(args, attack_data, attack_stats)
        elif args.defense_type == "sybilrank":
            defense_acc, defense_stats = run_sybilrank_defense(args, attack_data, attack_stats)
        else:
            raise ValueError(f"Unknown defense type: {args.defense_type}")

    final_results = {
        "baseline_acc": baseline_acc,
        "attack_acc": attack_acc,
        "defense_acc": defense_acc,
        "attack_method": args.attack_method,
        "attack_type": args.attack_type,
        "defense_type": args.defense_type,
        "defense_param": args.defense_param,
        "defense_tpr": defense_stats.get("tpr", 0.0),
        "defense_fpr": defense_stats.get("fpr", 0.0),
        "gnnguard_prune_threshold": args.gnnguard_prune_threshold,
        "gnnguard_memory_init": args.gnnguard_memory_init,
        "gnnguard_guard_kprop": args.gnnguard_guard_kprop,
        "mfd_filter_ratio": (
            args.mfd_filter_ratio if args.defense_type == "mfd" and args.mfd_filter_ratio is not None
            else args.defense_param if args.defense_type == "mfd"
            else "N/A"
        ),
        "mfd_min_support": args.mfd_min_support if args.defense_type == "mfd" else "N/A",
        "mfd_z_threshold": args.mfd_z_threshold if args.defense_type == "mfd" else "N/A",
        "mfd_pair_weight": args.mfd_pair_weight if args.defense_type == "mfd" else "N/A",
        "mfd_suspicious_nodes": defense_stats.get("suspicious_nodes", "N/A") if args.defense_type == "mfd" else "N/A",
        "mfd_hot_tokens": defense_stats.get("hot_tokens", "N/A") if args.defense_type == "mfd" else "N/A",
        "mfd_hot_pairs": defense_stats.get("hot_pairs", "N/A") if args.defense_type == "mfd" else "N/A",
        "sybilrank_filter_ratio": (
            args.sybilrank_filter_ratio if args.defense_type == "sybilrank" and args.sybilrank_filter_ratio is not None
            else args.defense_param if args.defense_type == "sybilrank"
            else "N/A"
        ),
        "sybilrank_seed_ratio": args.sybilrank_seed_ratio if args.defense_type == "sybilrank" else "N/A",
        "sybilrank_propagation_steps": args.sybilrank_propagation_steps if args.defense_type == "sybilrank" else "N/A",
        "sybilrank_suspicious_nodes": defense_stats.get("suspicious_nodes", "N/A") if args.defense_type == "sybilrank" else "N/A",
        "fake_train_mask": attack_stats["fake_train_mask"],
        "fake_label_mode": attack_stats["fake_label_mode"],
        "num_fake_nodes": attack_stats["num_fake_nodes"],
        "num_fake_edges": attack_stats["num_fake_edges"],
    }
    print(f"RESULTS_JSON:{json.dumps(final_results)}")

if __name__ == "__main__":
    main()
