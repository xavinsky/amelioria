#!/usr/bin/env bash
# Élagage sur grosse infra.
#   Élagage structuré + distillation (Minitron) : l'élagage prend des minutes, la distillation des jours multi-nœuds
set -euo pipefail
cd "$(dirname "$0")/../.."

sbatch commun/infra/slurm_multinoeud.sbatch 16-elagage commun/infra/accelerate_fsdp.yaml

# NVIDIA TensorRT Model Optimizer (modelopt) : élagage Minitron (profondeur/largeur/têtes) + distillation dans NeMo.
