# Bayesian Neural Networks with Physics-Based Priors for Robust Battery Health Assessment

This repository provides the official implementation of the paper:

> **Bayesian Neural Networks with Physics-Based Priors for Robust Battery Health Assessment**  
> [Jokin Alcibar, Aitor Aguirre-Ortuzar, Ekhi Zugasti, Chetan Kulkarni, Juan Fernandez, and Jose I. Aizpurua,
]  
> Submitted in *IEEE Transactions on Neural Networks and Learning Systems*

## 🧠 Overview

The paper proposes a novel Bayesian Convolutional Neural Network (BCNN) architecture that integrates **physics-based priors** derived from electrochemical battery simulations. These priors are used to regularize the BNN via **Variational Inference** and improve both the **predictive performance** and **uncertainty quantification** in State-of-Health (SOH) estimation of lithium-ion batteries.

Our method combines:
- Aleatoric and epistemic uncertainty modeling
- Physics-informed prior transfer from simulated electrochemical data
- Embeds prior knowledge via **KL divergence regularization**

## 📁 Repository Structure

- `main.py`: Main pipeline implementing the **proposed method** using physics-based priors.
- `main_benchmark_IP.py`: Benchmark pipeline using **informative priors** based on monotonic degradation assumptions.
- `main_benchmark_PC.py`: Benchmark pipeline using **posterior regularization** constraints to enforce physical knowledge during training.
- `main_physics_priors.py`: Script used to **compute and generate the physics-based priors** from the electrochemical simulations. These priors are then used in `main.py`.

## 📊 Datasets

The experimental evaluation uses public datasets from NASA's Prognostics Center of Excellence:

    NASA Battery Data Set (B0005–B0018)

    NASA Random Walk Battery Data Set (RW13–RW20)

## 🚀 Instructions for `run.sh`

To execute the experiments, you need to specify the correct `script_name` in the `run.sh` file to choose between the different available scripts:

- Set `script_name="main.py"` to run the **proposed method** with physics-based priors
- Set `script_name="main_benchmark_IP.py"` to run the **informative priors benchmark**
- Set `script_name="main_benchmark_PC.py"` to run the **posterior constraints benchmark**
- Set `script_name="main_physics_priors.py"` to generate the physics-based priors from electrochemical simulations

Make sure to update the `script_name` variable in `run.sh` according to the experiment you want to perform.

## ⚙️ Instructions within Code to Change Prior Selection

In each `main.py` file, there is a **model_training section** where you can configure the hyperparameters for your experiments. Within this section, you will find a `prior` parameter that allows you to select the type of prior distribution to use.

You can choose between the following prior options:
- `"physics"`: Uses physics-based priors derived from electrochemical simulations
- `"isotropic"`: Uses isotropic (spherical) Gaussian priors
- `"laplace"`: Uses Laplace priors for sparsity-inducing regularization

To change the prior selection, simply modify the `prior` parameter in the model_training section of the respective `main.py` file.

## 📈 Results

The experimental results are organized in two main directories inside `/results`:

### `figs/`
Contains **visual results** including:
- SOH prediction plots
- Uncertainty quantification visualizations
- Training loss curves
- Comparative performance charts

### `tables/`
Contains **numerical results** including:
- Performance metrics (RMSE, MAE, etc.)
- Uncertainty calibration statistics
- Comparative analysis tables
- Statistical significance tests

[//]: # (## 📜 Citation)

[//]: # ()
[//]: # (If you use this code or ideas from the paper, please cite it as:)

[//]: # ()
[//]: # (@article{,)

[//]: # (  title={Bayesian Neural Networks with Physics-Based Priors for Robust Battery Health Assessment},)

[//]: # (  author={...},)

[//]: # (  journal={},)

[//]: # (  year={2025})

[//]: # (})