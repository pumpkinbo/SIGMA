# Poisoning Attacks Against Local Differential Privacy Protocols for Graph Neural Networks

This repository contains the implementation of our fine-grained attack **_SIGMA_**.


## Requirements

```
python >= 3.9
numpy >= 1.23.0
pandas >= 2.3.1
torch >= 1.13.1
torch_geometric >= 1.7.0
torch_scatter >= 2.1.1
torch_sparse >= 0.6.17
```


## Contents

- `attacker_defender.py`: Core implementation of the **SIGMA** attack framework.
- `tdgia_attacker.py`: Implementation of the **TDGIA** baseline attack.
- `attack_defense.py` & `run_exp.py`: The main entry points for running experiments.
- `gen_script.py`: Helper script to generate batch experiment shell scripts based on parameter grids.
- `job_manager.py`: A task manager to execute the generated shell scripts with memory protection.
- `gnnguard.py`: Implementation of the **GNNGuard** defense.
- `mfd_defense.py`: Implementation of the **MFD** defense.
- `models.py`, `trainer.py`: GNN architectures and training logic.
- `mechanisms.py`, `transforms.py`: LDP mechanisms and perturbation transforms.


## Datasets

The datasets used in our experiments are publicly available.
- Cora & Pubmed: https://github.com/kimiyoung/planetoid/tree/master/data
- LastFM & Facebook: https://github.com/benedekrozemberczki/karateclub/tree/master/dataset/node_level


## Running

We provide an automated workflow to generate and execute experiments across various settings.

1. Adjust the parameters in `gen_script.py` as needed.
2. Generate the job scripts: ``python gen_script.py``
3. Use `job_manager.py` to execute the generated scripts. ``python job_manager.py --script_dir ./lib_job/jobs``


## Arguments

Below is a list of key arguments used in **SIGMA**.

### General Settings

| Argument  | Description | Options |
|-----------|-------------|---------|
| --dataset | Dataset to use | cora, pubmed, facebook, lastfm |
| --model | GNN Architecture | gcn, sage, gat |
| --device | Computation device | cuda, cpu |
| --repeats | Number of experiment repetitions | Default: 10 |

### LDP Settings

| Argument  | Description | Options |
|-----------|-------------|---------|
| --mechanism | LDP Mechanism for features | mbm, pm, sr |
| --x-eps | Privacy budget for features ($\varepsilon_x$) | Float |
| --y-eps | Privacy budget for labels ($\varepsilon_y$) | Float |
| --x-steps / --y-steps | KProp denoising steps | Integer |

### Attack Settings

To enable attacks, include `--attack-enabled`.

| Argument | Description | Options |
|----------|-------------|---------|
| --attack-method | Attack method | sigma, tdgia |
| --target-selection | Strategy to select target nodes | high-influence, random, low-influence, high-betweenness |
| --influence-ratio | Ratio of target nodes/fake nodes ($\eta$) | Float |
| --poison-strategy | Feature synthesis strategy | maximal-difference-based, random-index-based |
| --attack-z | Candidate dimension set size ($z$) | String |
| --edge-strategy | Malicious edge injection strategy | 0-hop, 1-hop-1-to-1, 1-hop-x-to-1 |
| --k-edges | Edge quota per fake node ($b$) | Integer |
| --label-popularity | Malicious label assignment | popular, random, unpopular |

### Defense Settings

| Argument | Description | Options |
|----------|-------------|---------|
| --defense-type | Defense mechanism | none, jaccard, homophily, gnnguard, mfd |
| --defense-param | Defense threshold/parameter | Float |
| --gnnguard-prune-threshold | GNNGuard pruning threshold | Float |
| --mfd-filter-ratio | MFD filtering ratio | Float |
| --mfd-z-threshold | MFD z-score threshold | Float |


## Acknowledgements

This work is built upon the [open-source implementation](https://github.com/sisaman/LPGNN) of the paper **[Locally Private Graph Neural Networks](https://dl.acm.org/doi/10.1145/3460120.3484565)** (ACM CCS '21)

