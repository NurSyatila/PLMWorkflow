# PLMWorkflow

# Benchmarking Protein Language Model Utilization Strategies for Protein Prediction

This repository provides workflows for benchmarking supervised learning strategies for protein sequence-based regression tasks. The implemented approaches range from classical machine learning (ML) using amino acid descriptors to frozen protein language model (PLM) embeddings, full PLM fine-tuning, and parameter-efficient fine-tuning using Low-Rank Adaptation (LoRA).

Protein language models learn contextual representations of protein sequences from large sequence datasets. Depending on their training objective and architecture, PLMs can capture sequence patterns and contextual information relevant to protein structure and function. These learned representations can be used as fixed features for downstream ML models or adapted directly to supervised prediction tasks through fine-tuning.

The repository implements four main modelling strategies:

1. Supervised Learning with Amino Acid Descriptors (SL-AAFeat)
    Classical ML models are trained using handcrafted amino acid descriptors that encode physicochemical, biochemical, or structural properties. Single descriptors and pairwise descriptor combinations can be evaluated. SL-AAFeat serves as a computationally efficient baseline for comparison with PLM-based approaches.
2. Supervised Learning with PLM Embeddings (SL-Embed)
    Pre-trained PLMs are used as frozen feature extractors. Residue-level representations are converted into fixed-length protein representations using pooling strategies such as average, max, or sum pooling. The resulting embeddings are then used as input features for supervised ML models.
3. Full Fine-Tuning (FT-Full)
    All trainable parameters of a pre-trained PLM are updated for a labelled downstream prediction task. Full fine-tuning provides maximum flexibility for task-specific adaptation but generally requires greater computational resources.
4. LoRA Fine-Tuning (FT-LoRA)
    Low-Rank Adaptation (LoRA) is a parameter-efficient fine-tuning strategy that introduces trainable low-rank updates into selected model layers while keeping the original pre-trained weights frozen. This substantially reduces the number of trainable parameters compared with full fine-tuning.

## Repository Structure

The repository contains scripts, example datasets, and Jupyter notebooks for protein sequence modelling and regression tasks.

## Jupyter Notebooks

* ML-Beginners.ipynb — Step-by-step introduction to ML using a GFP dataset, scikit-learn, and GridSearchCV.
* SL-AAFeat.ipynb — Supervised learning using amino acid descriptors.
* SL-Embed.ipynb — Supervised learning using frozen PLM embeddings.
* ANN-SV.ipynb — Supervised prediction using PLM embeddings and a simple artificial neural network.
* FT-SV.ipynb — Supervised PLM fine-tuning using FT-Full and FT-LoRA.

The main scripts and datasets are available in the scripts/ and data/ directories, respectively.

⸻

## Installation

### Option 1: Create a Conda Environment

A dedicated environment is recommended to minimize dependency conflicts.

```
conda create -n mlearn python=3.12
conda activate mlearn
```

To remove an existing environment with the same name:
```
conda env remove -n mlearn -y
```

Option 2: Create the Environment from the YAML File
```
conda env create -f mlearn.yml
conda activate mlearn
```
Install and Launch JupyterLab to run the notebook
```
conda install -c conda-forge jupyterlab
jupyter-lab
```

JupyterLab will normally open in the default web browser. Alternatively, the notebooks can be run using Google Colab.

⸻

## Workflows

### 1. ML-Beginners: Introductory Machine Learning Workflow

This workflow provides a step-by-step introduction to ML using GFP mutant data.

#### Datasets:

* data/umetsu/Umetsu_GFP.csv
* data/umetsu/Umetsu_GFP_T-scale_pred.csv

The workflow includes:

1. Data loading and preprocessing
2. Model selection (ms)
3. Model construction (mc)
4. Model prediction (mp)

Available modes are ms, mc, mp, or workflow to run the complete pipeline.

Available amino acid descriptors include blosum_indices, fasgai_vectors, ms_whim_scores, protfp_descriptors, st_scales, t_scales, vhse_scale, and z_scales.

Example
```
python scripts/GFP_practice.py \
    -mode workflow \
    -i data/umetsu/Umetsu_GFP.csv \
    -p data/umetsu/Umetsu_GFP_T-scale_pred.csv \
    -o results/GFP_practice_gpr \
    -feature t_scales \
    -model gpr
```
⸻

### 2. SL-AAFeat: Supervised Learning with Amino Acid Descriptors

This workflow generates sequence-level amino acid features and trains supervised ML models.

Example dataset: data/example/fluorescence.csv

The input file should contain sequence and target columns.

#### Step 1: Generate Amino Acid Features
```
python scripts/get_aafeat.py \
    -i data/example/fluorescence.csv \
    -o data/example/ms_whim_scores.csv \
    -f ms_whim_scores \
    -seqcol sequence \
    -ycol label
```
#### Step 2: Train with Default Hyperparameters
```
python scripts/slearn.py \
    -mode default \
    -i data/example/ms_whim_scores.csv \
    -o results/aafeat_ms_whim_scores_default
```
#### Step 3: Perform Hyperparameter Optimization
```
python scripts/slearn.py \
    -mode optim \
    -i data/example/ms_whim_scores.csv \
    -o results/aafeat_ms_whim_scores_optim \
    -nt 5
```
⸻

### 3. SL-Embed: Supervised Learning with Frozen PLM Embeddings

This workflow extracts PLM embeddings and uses them as input features for supervised ML models.

Three pooling strategies are supported:

* mean
* max
* sum

#### Step 1: Extract PLM Embeddings
```
python scripts/get_embed.py \
    -i data/example/fluorescence.csv \
    -o data/example/embed_esm2_t6_8M_UR50D_mean.csv \
    -cp facebook/esm2_t6_8M_UR50D \
    -p mean
```

#### Step 2: Train with Default Hyperparameters
```
python scripts/slearn.py \
    -mode default \
    -i data/example/embed_esm2_t6_8M_UR50D_mean.csv \
    -o results/embed_esm2_t6_8M_UR50D_mean_default
```

#### Step 3: Perform Hyperparameter Optimization
```
python scripts/slearn.py \
    -mode optim \
    -i data/example/embed_esm2_t6_8M_UR50D_mean.csv \
    -o results/embed_esm2_t6_8M_UR50D_mean_optim \
    -nt 5
```
⸻

### 4. PLM Fine-Tuning

The fine-tuning workflow supports supervised learning and masked language modelling objectives, depending on the selected mode.

For supervised regression tasks, two adaptation strategies are available:

* FT-Full: Full-model fine-tuning
* FT-LoRA: LoRA-based parameter-efficient fine-tuning

The workflow includes:

1. Model and tokenizer loading
2. Dataset preprocessing
3. Model training
4. Hyperparameter optimization
5. Model evaluation

#### FT-Full with Default Hyperparameters
```
python scripts/finetune.py \
    -mode sv \
    -default \
    -f True \
    -i data/example/fluorescence.csv \
    -o results/ft_esm2_t6_8M_UR50D_full_default \
    -cp facebook/esm2_t6_8M_UR50D
```

#### FT-Full with Hyperparameter Optimization
```
python scripts/finetune.py \
    -mode sv \
    -optim \
    -f True \
    -i data/example/fluorescence.csv \
    -o results/ft_esm2_t6_8M_UR50D_full_optim \
    -cp facebook/esm2_t6_8M_UR50D \
    -nt1 3 \
    -nt2 3
```

#### FT-LoRA with Default Hyperparameters
```
python scripts/finetune.py \
    -mode sv \
    -default \
    -f False \
    -i data/example/fluorescence.csv \
    -o results/ft_esm2_t6_8M_UR50D_lora_default \
    -cp facebook/esm2_t6_8M_UR50D
```

#### FT-LoRA with Hyperparameter Optimization
```
python scripts/finetune.py \
    -mode sv \
    -optim \
    -f False \
    -i data/example/fluorescence.csv \
    -o results/ft_esm2_t6_8M_UR50D_lora_optim \
    -cp facebook/esm2_t6_8M_UR50D \
    -nt1 3 \
    -nt2 3
```
⸻

## Data and Code Availability

The scripts and example data required to reproduce the workflows are provided in the scripts/ and data/ directories. Required Python dependencies can be installed using the provided Conda environment file or according to the instructions in the corresponding notebooks.

## Scope

This repository is intended as a practical resource for comparing protein sequence modelling strategies across different levels of computational complexity. The workflows support evaluation of classical amino acid descriptor-based ML, frozen PLM embeddings, full fine-tuning, and LoRA-based parameter-efficient fine-tuning for supervised protein prediction tasks.
