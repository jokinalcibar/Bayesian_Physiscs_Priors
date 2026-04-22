# Configuration Management
# Add configurations for managing paths, model parameters, and experiment setups here

# URI for accessing MLflow tracking server where experiments are logged
remote_server_uri = "./results/mlruns"

# Name to register trained model under in MLflow or similar system
registered_model_name = "Compute_Physics_Priors"
registered_final_model_name = "Physics_Guided_BCNN"
registered_final_model_name_Juan_review = "Physics_Guided_BCNN_Juan"
registered_benchmark_1_model_name = "Benchmark_Physics_Constraint"
registered_benchmark_1_model_name_Juan_review = "Benchmark_Physics_Constraint_Juan"
registered_benchmark_2_model_name = "Benchmark_Informative_Prior"
registered_benchmark_2_model_name_Juan_review = "Benchmark_Informative_Prior_Juan"

# Name for the MLflow run, used for logging purposes
mlflow_run_name = "Training_seed_58"
# mlflow_final_run_name = "B0006 posterior pred check physics"
mlflow_final_run_name = "wenzhou_01"

# Path for the dataset used in the project
simulation_dataset_path = "./data/raw/battery_simulations_dataset.csv"
Const_fine_tuning_dataset_path = "./data/raw/const_real_dataset.xlsx"
RW_fine_tuning_dataset_path = "./data/raw/rw_real_dataset.xlsx"
wenzhou_cell_dataset_path = "./data/raw/wenzhou_cell_dataset.csv"
wenzhou_pack_dataset_path = "./data/raw/wenzhou_pack_dataset.csv"

# Path for the dataset processed
processed_simulation_data_path = "./data/processed/processed_dataset.xlsx"
processed_cte_real_data_path = "./data/processed/processed_cte_real_dataset.xlsx"
processed_rw_real_data_path = "./data/processed/processed_rw_real_dataset_10_Cycle.xlsx"
processed_wenzhou_cell_data_path = "./data/processed/processed_wenzhou_cell_dataset.xlsx"
processed_wenzhou_pack_data_path = "./data/processed/processed_wenzhou_pack_dataset.xlsx"

##################################################################################
####################### Physics-Priors Results ###################################
##################################################################################

# model artifact paths
checkpoint_path = "./results/physics-priors/model_artifact/Checkpoints/aging_capacity.ckpt"
ckpt_path = "./results/physics-priors/model_artifact/Checkpoints"
history_path = "./results/physics-priors/model_artifact/History/training_history.pkl"
his_path = "./results/physics-priors/model_artifact/History"
data_path = "./results/physics-priors/model_artifact/Data"
models_path = "./results/physics-priors/model_artifact/Model"

# Path to save output images from analyses or model results
img_path = "./results/physics-priors/experiment/img"

# Path to store various result files
results_path = "./results/physics-priors/experiment"
model_artifacts_path = "./results/physics-priors/model_artifact"


##################################################################################
########################### Final Results ########################################
##################################################################################

# model artifact paths
checkpoint_path_final = "./results/final/model_artifact/Checkpoints/aging_capacity.ckpt"
ckpt_path_final = "./results/final/model_artifact/Checkpoints"
history_path_final = "./results/final/model_artifact/History/training_history.pkl"
his_path_final = "./results/final/model_artifact/History"
data_path_final = "./results/final/model_artifact/Data"
models_path_final = "./results/final/model_artifact/Model"

# Path to save output images from analyses or model results
img_path_final = "./results/final/experiment/img"

# Path to store various result files
results_path_final = "./results/final/experiment"
model_artifacts_path_final = "./results/final/model_artifact"
