import argparse
import itertools
import os
import sys

from tqdm import tqdm

ATTACK_METHODS = ["sigma"]
METHOD_ATTACK_TYPES = {
    "sigma": "output",
}
DATASETS = ["cora"]
MODELS = ["gcn"]
MECHANISMS = ["mbm"]
X_EPS_VALUES = [1]
Y_EPS_VALUES = [1]
INFLUENCE_RATIOS = [0.1]
X_STEPS_VALUES = [8]

DEFENSE_SETTINGS = [
    ("none", 0.0),

]

TARGET_SELECTIONS = ["high-influence"]
POISON_STRATEGIES = ["maximal-difference-based"]
LABEL_POPULARITIES = ["popular"]
EDGE_STRATEGIES = ["0-hop"]
# FANOUT_EDGE_STRATEGIES = {"1-hop-x-to-1", "1-hop-1-to-1"}
# DIRECT_TARGET_FANOUTS = [1]
STEALTH_QUANTILES = [0]
ATTACK_Z_VALUES = ["1/8"]
REJECT_PROBS = [0.0]
MEAN_NOISE_C = [0.0]
OBSERVE_PROBS = [1.0]

# GNNGUARD_PRUNE_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
# MFD_FILTER_RATIOS = [0.1]
# MFD_Z_THRESHOLDS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
# SYBILRANK_FILTER_RATIOS = [0.05, 0.1, 0.15]
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

FIXED_PARAMS = {
    "hidden_dim": 16,
    "dropout": 0.0,
    "y_steps": 8,
    "optimizer": "adam",
    "max_epochs": 300,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "patience": 0,
    "seed": 12345,
    "repeats": 10,
    "device": "cpu",
    "attack_m": -1,
    "intermediate_data_root": "intermediate_data",
    "tdgia_surrogate_epochs": 300,
    "tdgia_feature_epochs": 200,
    "tdgia_lr": 0.01,
    "tdgia_step_rate": 0.2,
    "tdgia_surrogate_hidden_dim": 16,
    "gnnguard_memory_init": 0.5,
    "gnnguard_guard_kprop": False,
    "mfd_min_support": 3,
    "mfd_pair_weight": 1.0,
    "mfd_tol": 1e-6,
    "sybilrank_seed_ratio": 0.05,
    "sybilrank_propagation_steps": 20,
    "sybilrank_seed": 12345,
}

K_EDGES_MAP = {
    "cora": 2,
    "pubmed": 2,
    "facebook": 8,
    "lastfm": 4,
}

def append_arg(cmd_parts, key, value):
    flag = f"--{key.replace('_', '-')}"
    if isinstance(value, bool):
        if value:
            cmd_parts.append(flag)
    elif isinstance(value, (list, tuple)):
        cmd_parts.append(flag)
        cmd_parts.extend([str(v) for v in value])
    else:
        cmd_parts.append(flag)
        cmd_parts.append(str(value))

def mechanism_data_range(mechanism):
    if mechanism in {"pm", "sr"}:
        return [-1, 1]
    return [0, 1]

def should_skip(attack_method, mechanism, defense_type):
    if attack_method == "tdgia" and defense_type != "none":
        return True
    if defense_type == "mfd" and mechanism != "mbm":
        return True
    return False

def output_path(dataset, attack_method, defense_type):
    if defense_type in {"gamma", "jaccard", "homophily"}:
        return f"final_result/data/defense/{dataset}_{defense_type}.csv"
    if defense_type in {"gnnguard", "mfd", "sybilrank"}:
        return f"final_result/data/defense/{defense_type}_{dataset}.csv"
    if attack_method == "tdgia":
        return f"final_result/data/tdgia/{dataset}.csv"
    return f"final_result/data/overall/{dataset}.csv"

def defense_specific_options(defense_type, defense_param):
    if defense_type == "gnnguard":
        for threshold in GNNGUARD_PRUNE_THRESHOLDS:
            yield {"gnnguard_prune_threshold": threshold}
    elif defense_type == "mfd":
        for filter_ratio in MFD_FILTER_RATIOS:
            for z_threshold in MFD_Z_THRESHOLDS:
                yield {
                    "mfd_filter_ratio": filter_ratio,
                    "mfd_z_threshold": z_threshold,
                }
    elif defense_type == "sybilrank":
        for filter_ratio in SYBILRANK_FILTER_RATIOS:
            yield {"sybilrank_filter_ratio": filter_ratio}
    else:
        yield {}

def generate_scripts(output_queue_dir, python_executable):
    if not os.path.isabs(output_queue_dir):
        output_queue_dir = os.path.join(PROJECT_ROOT, output_queue_dir)
    os.makedirs(output_queue_dir, exist_ok=True)

    base_combinations = itertools.product(
        ATTACK_METHODS,
        DATASETS,
        MODELS,
        MECHANISMS,
        X_EPS_VALUES,
        Y_EPS_VALUES,
        INFLUENCE_RATIOS,
        X_STEPS_VALUES,
        TARGET_SELECTIONS,
        POISON_STRATEGIES,
        LABEL_POPULARITIES,
        EDGE_STRATEGIES,
        STEALTH_QUANTILES,
        ATTACK_Z_VALUES,
        REJECT_PROBS,
        MEAN_NOISE_C,
        OBSERVE_PROBS,
        DEFENSE_SETTINGS,
    )

    jobs = []
    for combo in base_combinations:
        (
            attack_method,
            dataset,
            model,
            mechanism,
            x_eps,
            y_eps,
            influence_ratio,
            x_steps,
            target_selection,
            poison_strategy,
            label_popularity,
            edge_strategy,
            stealth_quantile,
            attack_z,
            reject_prob,
            mean_noise_c,
            observe_prob,
            defense_setting,
        ) = combo
        defense_type, defense_param = defense_setting
        if should_skip(attack_method, mechanism, defense_type):
            continue
        if attack_method == "tdgia" and edge_strategy != "1-hop-x-to-1":
            continue

        fanout_options = DIRECT_TARGET_FANOUTS
        if attack_method != "sigma" or edge_strategy not in FANOUT_EDGE_STRATEGIES:
            fanout_options = [1]

        for direct_target_fanout in fanout_options:
            for defense_options in defense_specific_options(defense_type, defense_param):
                jobs.append((
                    attack_method,
                    dataset,
                    model,
                    mechanism,
                    x_eps,
                    y_eps,
                    influence_ratio,
                    x_steps,
                    target_selection,
                    poison_strategy,
                    label_popularity,
                    edge_strategy,
                    direct_target_fanout,
                    stealth_quantile,
                    attack_z,
                    reject_prob,
                    mean_noise_c,
                    observe_prob,
                    defense_type,
                    defense_param,
                    defense_options,
                ))

    print(f"Generating {len(jobs)} job scripts in {output_queue_dir}...")
    count = 0
    for job in tqdm(jobs, total=len(jobs)):
        (
            attack_method,
            dataset,
            model,
            mechanism,
            x_eps,
            y_eps,
            influence_ratio,
            x_steps,
            target_selection,
            poison_strategy,
            label_popularity,
            edge_strategy,
            direct_target_fanout,
            stealth_quantile,
            attack_z,
            reject_prob,
            mean_noise_c,
            observe_prob,
            defense_type,
            defense_param,
            defense_options,
        ) = job
        attack_type = METHOD_ATTACK_TYPES[attack_method]
        current_k_edges = K_EDGES_MAP.get(dataset, 2)

        cmd_parts = [python_executable, "run_exp.py"]
        for key, value in FIXED_PARAMS.items():
            if key.startswith("gnnguard_") and defense_type != "gnnguard":
                continue
            if key.startswith("mfd_") and defense_type != "mfd":
                continue
            if key.startswith("sybilrank_") and defense_type != "sybilrank":
                continue
            append_arg(cmd_parts, key, value)

        for key, value in {
            "attack_method": attack_method,
            "attack_type": attack_type,
            "target_selection": target_selection,
            "poison_strategy": poison_strategy,
            "label_popularity": label_popularity,
            "dataset": dataset,
            "model": model,
            "mechanism": mechanism,
            "x_eps": x_eps,
            "y_eps": y_eps,
            "data_range": mechanism_data_range(mechanism),
            "k_edges": current_k_edges,
            "influence_ratio": influence_ratio,
            "x_steps": x_steps,
            "edge_strategy": edge_strategy,
            "direct_target_fanout": direct_target_fanout,
            "attack_stealth_quantile": stealth_quantile,
            "attack_z": attack_z,
            "reject_prob": reject_prob,
            "mean_noise_c": mean_noise_c,
            "observe_prob": observe_prob,
            "defense_type": defense_type,
            "defense_param": defense_param,
            "output_path": output_path(dataset, attack_method, defense_type),
        }.items():
            append_arg(cmd_parts, key, value)

        for key, value in defense_options.items():
            append_arg(cmd_parts, key, value)

        if "--attack-enabled" not in cmd_parts:
            cmd_parts.append("--attack-enabled")

        script_filename_parts = [
            f"method_{attack_method}",
            f"atk_{attack_type}",
            f"ds_{dataset}",
            f"mod_{model}",
            f"mech_{mechanism}",
            f"xe_{x_eps}",
            f"ye_{y_eps}",
            f"ir_{influence_ratio}",
            f"ke_{current_k_edges}",
            f"xs_{x_steps}",
            f"ts_{target_selection.replace('-', '_')}",
            f"es_{edge_strategy.replace('-', '_')}",
            f"dtf_{direct_target_fanout}",
            f"def_{defense_type}_{defense_param}",
        ]
        for key, value in defense_options.items():
            script_filename_parts.append(f"{key}_{value}".replace("-", "_"))

        script_filename = "__".join(script_filename_parts) + ".sh"
        script_filepath = os.path.join(output_queue_dir, script_filename)
        with open(script_filepath, "w", encoding="utf-8") as f:
            f.write("#!/bin/bash\n")
            f.write("export OMP_NUM_THREADS=1\n")
            f.write("export MKL_NUM_THREADS=1\n")
            f.write("export OPENBLAS_NUM_THREADS=1\n")
            f.write("SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n")
            f.write("PROJECT_ROOT=\"$(cd \"$SCRIPT_DIR/../../..\" && pwd)\"\n")
            f.write("cd \"$PROJECT_ROOT\" || exit 1\n")
            f.write("echo \"Working directory: $(pwd)\"\n")
            f.write(f"echo \"Using Python: {python_executable}\"\n")
            f.write("echo \"Starting experiment...\"\n")
            f.write(" ".join(cmd_parts) + "\n")
            f.write("echo \"Experiment finished with exit code: $?\"\n")
        count += 1

    print(f"\nSuccessfully generated {count} job scripts.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SIGMA / TDGIA job scripts.")
    parser.add_argument("--output-queue-dir", type=str, default="lib_job/jobs/queue")
    parser.add_argument("--python-executable", type=str, default="python")
    args = parser.parse_args()
    generate_scripts(args.output_queue_dir, args.python_executable)
