import csv
import enum
import functools
import json
import os
import subprocess
import sys
import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

import numpy as np
from tqdm.auto import tqdm

class TermColors:
    class Control(enum.Enum):
        reset = "\033[0m"

    class FG(enum.Enum):
        red = "\033[31m"
        green = "\033[32m"
        yellow = "\033[93m"
        cyan = "\033[36m"
        purple = "\033[35m"

def colored_text(msg, color):
    if isinstance(color, str):
        color = TermColors.FG.__dict__[color]
    return color.value + msg + TermColors.Control.reset.value

def confidence_interval(data):
    if not data or len(data) < 2:
        return 0
    return np.std(data, ddof=1)

def measure_runtime(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        out = func(*args, **kwargs)
        end = time.time()
        print(colored_text(f"\nTotal execution time: {end - start:.2f} seconds.", "purple"))
        return out

    return wrapper

def normalize_defense_type(defense_type):
    return str(defense_type).lower()

def append_arg(cmd, arg, value):
    flag = f"--{arg.replace('_', '-')}"
    if isinstance(value, bool):
        if value:
            cmd.append(flag)
    elif isinstance(value, (list, tuple)):
        cmd.append(flag)
        cmd.extend([str(v) for v in value])
    elif value is not None:
        cmd.append(flag)
        cmd.append(str(value))

def default_output_path(args):
    if args.defense_type in {"gamma", "jaccard", "homophily"}:
        return f"./final_result/data/defense/{args.dataset}_{args.defense_type}.csv"
    if args.defense_type in {"gnnguard", "mfd", "sybilrank"}:
        return f"./final_result/data/defense/{args.defense_type}_{args.dataset}.csv"
    if args.attack_method == "tdgia":
        return f"./final_result/data/tdgia/{args.dataset}.csv"
    return f"./final_result/data/overall/{args.dataset}.csv"

def write_csv_row(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.isfile(path)
    try:
        import fcntl
        with open(path, "a+", newline="", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists or f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            fcntl.flock(f, fcntl.LOCK_UN)
    except Exception:
        with open(path, "a+", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists or f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

@measure_runtime
def main():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("-r", "--repeats", type=int, default=10)
    parser.add_argument("--output-path", type=str, default=None)

    group_dataset = parser.add_argument_group("dataset")
    group_dataset.add_argument("-d", "--dataset", type=str, default="cora",
                               choices=["cora", "pubmed", "facebook", "lastfm"])
    group_dataset.add_argument("--data-dir", type=str, default="./datasets")
    group_dataset.add_argument("--data-range", type=float, nargs=2, default=(0, 1))
    group_dataset.add_argument("--val-ratio", type=float, default=.25)
    group_dataset.add_argument("--test-ratio", type=float, default=.25)

    group_model = parser.add_argument_group("model")
    group_model.add_argument("--model", type=str, default="sage", choices=["gcn", "sage", "sage-max", "gat"])
    group_model.add_argument("--hidden-dim", type=int, default=16)
    group_model.add_argument("--dropout", type=float, default=0.0)
    group_model.add_argument("-kx", "--x-steps", type=int, default=0)
    group_model.add_argument("-ky", "--y-steps", type=int, default=0)
    group_model.add_argument("--forward", dest="forward_correction", action="store_true")

    group_trainer = parser.add_argument_group("trainer")
    group_trainer.add_argument("--optimizer", type=str, default="adam")
    group_trainer.add_argument("--max-epochs", type=int, default=500)
    group_trainer.add_argument("--learning-rate", type=float, default=0.01)
    group_trainer.add_argument("--weight-decay", type=float, default=0.0)
    group_trainer.add_argument("--patience", type=int, default=0)

    group_perturb = parser.add_argument_group("perturb")
    group_perturb.add_argument("-m", "--mechanism", type=str, default="mbm")
    group_perturb.add_argument("-ex", "--x-eps", type=float, default=float("inf"))
    group_perturb.add_argument("-ey", "--y-eps", type=float, default=float("inf"))

    group_expr = parser.add_argument_group("experiment")
    group_expr.add_argument("-s", "--seed", type=int, default=12345)
    group_expr.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    group_expr.add_argument("--intermediate-data-root", default="intermediate_data")

    group_attack = parser.add_argument_group("attack")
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
    group_attack.add_argument("--observe-prob", type=float, default=1.0)
    group_attack.add_argument("--mean-noise-c", type=float, default=0.0)

    group_defense = parser.add_argument_group("defense")
    group_defense.add_argument("--defense-type", type=str, default="none",
                               choices=["none", "gamma", "jaccard", "homophily", "gnnguard", "mfd", "sybilrank"])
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

    group_tdgia = parser.add_argument_group("TDGIA")
    group_tdgia.add_argument("--tdgia-surrogate-epochs", type=int, default=300)
    group_tdgia.add_argument("--tdgia-feature-epochs", type=int, default=200)
    group_tdgia.add_argument("--tdgia-lr", type=float, default=0.01)
    group_tdgia.add_argument("--tdgia-step-rate", type=float, default=0.2)
    group_tdgia.add_argument("--tdgia-surrogate-hidden-dim", type=int, default=16)

    args = parser.parse_args()
    args.defense_type = normalize_defense_type(args.defense_type)

    all_base, all_atk, all_def = [], [], []
    all_tpr, all_fpr = [], []
    all_mfd_suspicious_nodes, all_mfd_hot_tokens, all_mfd_hot_pairs = [], [], []
    all_sybilrank_suspicious_nodes = []
    last_result = {}
    entrypoint = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attack_defense.py")

    progbar = tqdm(range(args.repeats), desc="Progress")
    for i in progbar:
        current_seed = args.seed + i
        cmd = [sys.executable, entrypoint, "--seed", str(current_seed)]
        for arg, value in vars(args).items():
            if arg in {"repeats", "seed", "output_path"}:
                continue
            append_arg(cmd, arg, value)

        print(colored_text(f"\nRep {i + 1}/{args.repeats} (Seed {current_seed})", "green"))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")

        res_line = None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if "RESULTS_JSON:" in line:
                res_line = line.strip()
        proc.wait()

        if not res_line:
            continue

        js = json.loads(res_line.split("RESULTS_JSON:", 1)[1])
        last_result = js
        b = js.get("baseline_acc")
        a = js.get("attack_acc")
        d = js.get("defense_acc")
        tpr = js.get("defense_tpr", 0.0)
        fpr = js.get("defense_fpr", 0.0)

        if b is not None:
            all_base.append(b)
        if isinstance(a, (int, float)):
            all_atk.append(a)
        if isinstance(d, (int, float)):
            all_def.append(d)
        all_tpr.append(tpr)
        all_fpr.append(fpr)

        for key, bucket in [
            ("mfd_suspicious_nodes", all_mfd_suspicious_nodes),
            ("mfd_hot_tokens", all_mfd_hot_tokens),
            ("mfd_hot_pairs", all_mfd_hot_pairs),
            ("sybilrank_suspicious_nodes", all_sybilrank_suspicious_nodes),
        ]:
            if isinstance(js.get(key), (int, float)):
                bucket.append(js[key])

        progbar.set_postfix({
            "Base": f"{b:.2f}" if isinstance(b, (int, float)) else "N/A",
            "Atk": f"{a:.2f}" if isinstance(a, (int, float)) else str(a),
            "Def": f"{d:.2f}" if isinstance(d, (int, float)) else str(d),
        })

    mean_base = np.mean(all_base) if all_base else 0
    ci_base = confidence_interval(all_base)
    mean_atk = np.mean(all_atk) if all_atk else "N/A"
    ci_atk = confidence_interval(all_atk) if all_atk else "N/A"
    mean_def = np.mean(all_def) if all_def else last_result.get("defense_acc", "N/A")
    ci_def = confidence_interval(all_def) if all_def else "N/A"
    m_tpr = np.mean(all_tpr) if all_tpr else 0.0
    m_fpr = np.mean(all_fpr) if all_fpr else 0.0
    recovery_rate = "N/A"
    if isinstance(mean_atk, (int, float, np.floating)) and isinstance(mean_def, (int, float, np.floating)):
        drop = mean_base - mean_atk
        if drop > 0.001:
            recovery_rate = (mean_def - mean_atk) / drop

    print(colored_text("\n\n--- Aggregating Results ---", "purple"))
    print(colored_text(f"Base: {mean_base:.2f} +/- {ci_base:.2f}", "yellow"))
    if args.attack_enabled:
        print(colored_text(f"Atk:  {mean_atk} +/- {ci_atk}", "red"))
        print(colored_text(f"Def:  {mean_def} +/- {ci_def}", "green"))

    log_entry = {
        "dataset": args.dataset,
        "model": args.model,
        "mechanism": args.mechanism,
        "x_eps": args.x_eps,
        "y_eps": args.y_eps,
        "x_steps": args.x_steps,
        "y_steps": args.y_steps,
        "attack_enabled": args.attack_enabled,
        "attack_method": args.attack_method if args.attack_enabled else "N/A",
        "attack_type": args.attack_type if args.attack_enabled else "N/A",
        "target_selection": args.target_selection if args.attack_enabled else "N/A",
        "poison_strategy": args.poison_strategy if args.attack_enabled else "N/A",
        "label_popularity": args.label_popularity if args.attack_enabled else "N/A",
        "edge_strategy": args.edge_strategy if args.attack_enabled else "N/A",
        "direct_target_fanout": args.direct_target_fanout if args.attack_enabled else "N/A",
        "influence_ratio": args.influence_ratio if args.attack_enabled else "N/A",
        "k_edges": args.k_edges if args.attack_enabled else "N/A",
        "z_value": args.attack_z if args.attack_enabled and args.poison_strategy == "maximal-difference-based" else "N/A",
        "reject_prob": args.reject_prob if args.attack_enabled else "N/A",
        "mean_noise_c": args.mean_noise_c if args.attack_enabled else "N/A",
        "observe_prob": args.observe_prob if args.attack_enabled else "N/A",
        "defense_type": args.defense_type if args.attack_enabled else "N/A",
        "defense_param": args.defense_param if args.attack_enabled else "N/A",
        "defense_tpr": m_tpr if args.attack_enabled else "N/A",
        "defense_fpr": m_fpr if args.attack_enabled else "N/A",
        "tdgia_surrogate_epochs": args.tdgia_surrogate_epochs,
        "tdgia_feature_epochs": args.tdgia_feature_epochs,
        "tdgia_lr": args.tdgia_lr,
        "tdgia_step_rate": args.tdgia_step_rate,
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
        "mfd_suspicious_nodes": np.mean(all_mfd_suspicious_nodes) if all_mfd_suspicious_nodes else "N/A",
        "mfd_hot_tokens": np.mean(all_mfd_hot_tokens) if all_mfd_hot_tokens else "N/A",
        "mfd_hot_pairs": np.mean(all_mfd_hot_pairs) if all_mfd_hot_pairs else "N/A",
        "sybilrank_filter_ratio": (
            args.sybilrank_filter_ratio if args.defense_type == "sybilrank" and args.sybilrank_filter_ratio is not None
            else args.defense_param if args.defense_type == "sybilrank"
            else "N/A"
        ),
        "sybilrank_seed_ratio": args.sybilrank_seed_ratio if args.defense_type == "sybilrank" else "N/A",
        "sybilrank_propagation_steps": args.sybilrank_propagation_steps if args.defense_type == "sybilrank" else "N/A",
        "sybilrank_suspicious_nodes": np.mean(all_sybilrank_suspicious_nodes) if all_sybilrank_suspicious_nodes else "N/A",
        "fake_train_mask": last_result.get("fake_train_mask", "N/A"),
        "fake_label_mode": last_result.get("fake_label_mode", "N/A"),
        "num_fake_nodes": last_result.get("num_fake_nodes", "N/A"),
        "num_fake_edges": last_result.get("num_fake_edges", "N/A"),
        "baseline_acc": mean_base,
        "baseline_ci": ci_base,
        "attack_acc": mean_atk,
        "attack_ci": ci_atk,
        "defense_acc": mean_def,
        "defense_ci": ci_def,
        "recovery_rate": recovery_rate,
        "repeats": args.repeats,
        "stealth_quantile": args.attack_stealth_quantile,
    }

    path = args.output_path or default_output_path(args)
    write_csv_row(path, log_entry)
    print(colored_text(f"Logged results to {path}", "purple"))

if __name__ == "__main__":
    main()
