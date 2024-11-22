#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/23/24 at 09:37:58

@author: jalcibar
"""
# !/usr/bin/env python3
# -*- coding: utf-8 -*-

# mlflow ui --backend-store-uri "./Code/results/mlruns"
# mlflow gc --backend-store-uri "./Code/results/mlruns"

import logging
import os
import time

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

import configs.config as cfg
from src.data.preprocess import *
from src.evaluation.metrics import *
from src.evaluation.plots import *
from src.models.BCNN import BCNN
from src.models.BCNN_physics_priors import BCNN_VI_FO
# from src.models.Benchmark_pinn import BayesianPINN
# from src.models.Benchmark_pinn_v2 import BPINN
from src.models.Benchmark_BCNN_physics_constraint_v2 import BayesPINN
from src.utils.file_processing import delete_all_files
from src.utils.mlflow import find_best_run_for_experiment

tfd = tfp.distributions
tfpl = tfp.layers


class Pipeline:
    def __init__(self, training):
        self.logger = logging.getLogger(__name__)
        self.train = training
        self.dataset = None
        self.data_padded = None
        self.train_battery_ids = None
        self.test_battery_id = None
        self.train_df = None
        self.test_df = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.params = None
        self.pred_model = None
        self.prior_pred = None
        self.prior_model = None
        self.prior_weights_biases = None
        self.posterior_weights_bias = None
        self.history = None
        self.losses = None
        self.predictions = None
        self.df_pred = None
        self.acc = None
        self.cal = None
        self.sharp = None
        self.score = None
        self.training_time = None
        self.testing_time = None

        # self.features = ["current_battery", "voltage_battery", "temp_battery", "time"]
        # self.target = "capacity"
        #
        # self.train_battery_ids = ['B0005', 'B0018', 'B0007', 'B0006']
        # self.train_battery_ids = ['B0005', 'B0018', 'B0006']
        # self.test_battery_id = ['B0007']

        self.features = ["current", "voltage", "temperature", "cycle"]
        self.target = "capacity"

        # self.train_battery_ids = ["RW13", 'RW14', 'RW15', "RW16", "RW17", 'RW18', "RW19", "RW20"]
        self.train_battery_ids = ["RW13", "RW14", "RW15", 'RW16', "RW17", 'RW18', "RW19", "RW20"]
        self.test_battery_id = ["RW16"]

        # self.features = ["i", "v", "t", "time"]
        # self.target = "qMobile"

    def load_data(self, proccesing=True):
        self.logger.info("Loading data...")
        if proccesing:
            self.dataset = pd.read_csv(cfg.processed_rw_real_data_path)
            self.dataset = self.dataset[['relativeTime', 'current', 'voltage', 'temperature', 'id', 'cycle', 'capacity']]
            self.dataset = self.dataset.rename(columns={'relativeTime': 'time'})
        else:
            pass

    def preprocessing(self, proccesing=True):
        self.logger.info("preprocessing data...")

        if proccesing:
            # 1. Padding --> Apply the padding function to each cycle
            self.data_padded = self.dataset.groupby(['id', 'cycle']).apply(pad_id_cycle, self.dataset).reset_index(
                drop=True)
            # self.data_padded.save in path cfg.processed_data_path
            self.data_padded.to_csv(cfg.processed_rw_real_data_path, index=False)
        else:
            self.data_padded = pd.read_csv(cfg.processed_rw_real_data_path)

    def split_data(self, split=True):
        print("Train test split...")

        rw18_mask = (pipeline.data_padded["id"] == 'RW18')
        pipeline.data_padded = pipeline.data_padded[~(rw18_mask & (pipeline.data_padded['cycle'] < 130))]

        # Filter data for training and testing sets
        pipeline.train_df = pipeline.data_padded[pipeline.data_padded['id'].isin(pipeline.train_battery_ids)]
        pipeline.train_df.reset_index(inplace=True, drop=True)
        pipeline.test_df = pipeline.data_padded[pipeline.data_padded['id'].isin(pipeline.test_battery_id)]
        # pipeline.test_df = pipeline.data_padded[pipeline.data_padded['id'] == pipeline.test_battery_id]
        pipeline.test_df.reset_index(inplace=True, drop=True)

        if split:
            # Select features, split and reshape
            pipeline.X_train, pipeline.y_train = reshape_data(pipeline.train_df, ['id', 'cycle'], pipeline.features, pipeline.target)
            pipeline.X_test, pipeline.y_test = reshape_data(pipeline.test_df, ['id', 'cycle'], pipeline.features, pipeline.target)

            # Normalize values
            pipeline.X_train, pipeline.X_test = normalize_data(pipeline.X_train, pipeline.X_test)
            # pipeline.y_train, pipeline.y_test = normalize_y_data(pipeline.y_train, pipeline.y_test)

            #  Save train and test data for mlflow
            np.save(os.path.join(cfg.data_path_final, "X_train.npy"), self.X_train)
            np.save(os.path.join(cfg.data_path_final, "X_test.npy"), self.X_test)
            np.save(os.path.join(cfg.data_path_final, "y_train.npy"), self.y_train)
            np.save(os.path.join(cfg.data_path_final, "y_test.npy"), self.y_test)

        else:
            # Load data
            self.X_train = np.load(os.path.join(cfg.data_path_final, "X_train.npy"))
            self.X_test = np.load(os.path.join(cfg.data_path_final, "X_test.npy"))
            self.y_train = np.load(os.path.join(cfg.data_path_final, "y_train.npy"))
            self.y_test = np.load(os.path.join(cfg.data_path_final, "y_test.npy"))

    # def load_data(self, proccesing=True):
    #     self.logger.info("Loading data...")
    #     if proccesing:
    #         self.dataset = pd.read_csv(cfg.simulation_dataset_path)
    #     else:
    #         pass
    #
    # def preprocessing(self, proccesing=True):
    #     self.logger.info("Preprocessing data...")
    #
    #     if proccesing:
    #         # 1. Convert qMobile from coulomb to Ah. 1 Ah --> 3600 coulomb
    #         print("Capacity transformation")
    #         self.dataset["qMobile"] = self.dataset["qMobile"] / 3600
    #         # 2. Convert time column in int
    #         print("Time to integer")
    #         self.dataset["time"] = self.dataset["time"].astype(int)
    #         # 3. Padding --> Apply the padding function to each cycle
    #         print("Padding")
    #         self.data_padded = self.dataset.groupby(['cycle']).apply(pad_cycle, self.dataset).reset_index(
    #             drop=True)
    #         # self.data_padded.save in path cfg.processed_data_path
    #         self.data_padded.to_csv(cfg.processed_simulation_data_path, index=False)
    #     else:
    #         self.data_padded = pd.read_csv(cfg.processed_simulation_data_path)
    #
    # def split_data(self, split=True, seed=42):
    #     self.logger.info("Splitting data...")
    #
    #     selector = BatterySelector(seed=seed)
    #     selector.select_batteries()
    #     # print(selector)
    #
    #     self.train_battery_ids = selector.train_battery_ids
    #     self.test_battery_id = selector.test_battery_ids
    #
    #     # Filter data for training and testing sets
    #     self.train_df = self.data_padded[self.data_padded['Load_Profile'].isin(self.train_battery_ids)]
    #     self.train_df.reset_index(inplace=True, drop=True)
    #     self.test_df = self.data_padded[self.data_padded['Load_Profile'].isin(self.test_battery_id)]
    #     self.test_df.reset_index(inplace=True, drop=True)
    #
    #     if split:
    #         # Select features, split and reshape
    #         self.X_train, self.y_train = reshape_data(self.train_df, ['cycle'], self.features, self.target)
    #         self.X_test, self.y_test = reshape_data(self.test_df, ['cycle'], self.features, self.target)
    #
    #         # Normalize values
    #         self.X_train, self.X_test = normalize_data(self.X_train, self.X_test)
    #
    #         #  Save train and test data for mlflow
    #         np.save(os.path.join(cfg.data_path, "X_train.npy"), self.X_train)
    #         np.save(os.path.join(cfg.data_path, "X_test.npy"), self.X_test)
    #         np.save(os.path.join(cfg.data_path, "y_train.npy"), self.y_train)
    #         np.save(os.path.join(cfg.data_path, "y_test.npy"), self.y_test)
    #     else:
    #         # Load data
    #         self.X_train = np.load(os.path.join(cfg.data_path, "X_train.npy"))
    #         self.X_test = np.load(os.path.join(cfg.data_path, "X_test.npy"))
    #         self.y_train = np.load(os.path.join(cfg.data_path, "y_train.npy"))
    #         self.y_test = np.load(os.path.join(cfg.data_path, "y_test.npy"))

    def model_training(self, prior_predictive_check=False, benchmark_model=False):
        self.logger.info("Training BCNN with Variational Inference --> Flipout")

        self.params = {"filter_1D": 8, "filter_2D": 8, "filter_3D": 16,
                       "Kernel_size_1D": 1, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
                       "padding": "same", "Initializer": "GlorotUniform",
                       "Dropout_1D": 0.1, "Dropout_2D": 0.1, "Dropout_3D": 0,
                       "FC_layer1": 16, "FC_layer2": 8, "epochs": 500, "batch_size": 8, "optimizer": "Adam",
                       "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "weight_decay": 1e-6,
                       "loss": "gaussian_nll", "mc_inference": 100, "lambda_elbo": 1.0, "lambda_phy": 5.0
                       }

        # Start timing
        if benchmark_model:
            # self.pred_model = BayesianPINN(X_train=self.X_train, params=self.params, alpha=1, beta=1, rho=0)
            self.pred_model = BayesPINN(X_train=self.X_train, params=self.params)
            # self.pred_model = BPINN(X_train=self.X_train, params=self.params)

            start_time = time.time()
            self.history = self.pred_model.train_model(X_train=self.X_train, Y_train=self.y_train,
                                                       check_path=cfg.checkpoint_path_final,
                                                       history_path=cfg.history_path_final)

            end_time = time.time()
            self.training_time = end_time - start_time  # Training time in seconds
            self.logger.info(f"Training completed in {self.training_time:.2f} seconds.")
            self.posterior_weights_bias = pipeline.pred_model.get_weights_biases()

        else:
            # Physics-based model initialization
            self.prior_model = BCNN_VI_FO(X_train=self.X_train, params=self.params)

            # Find best physics-based model
            exp_id = mlflow.get_experiment_by_name('Compute_Physics_Priors')
            best_run_id, best_test_loss = find_best_run_for_experiment(exp_id=exp_id.experiment_id,
                                                                       metric="test_nll",
                                                                       asc_desc="ASC")
            # Load physics-based model and get priors
            artifact_uri = client.get_run(best_run_id).info.artifact_uri
            weights_uri = os.path.join(artifact_uri, "model_artifact/Checkpoints/aging_capacity.ckpt")
            self.prior_model.model.load_weights(weights_uri)
            self.prior_weights_biases = self.prior_model.get_weights_biases()

            # create priors
            self.pred_model = BCNN(X_train=self.X_train, weights_biases=self.prior_weights_biases, params=self.params)

            if not prior_predictive_check:
                start_time = time.time()
                self.history = self.pred_model.train_model(X_train=self.X_train, Y_train=self.y_train,
                                                           check_path=cfg.checkpoint_path_final,
                                                           history_path=cfg.history_path_final)
                end_time = time.time()
                self.training_time = end_time - start_time  # Training time in seconds
                self.logger.info(f"Training completed in {self.training_time:.2f} seconds.")
                self.posterior_weights_bias = pipeline.pred_model.get_weights_biases()

    def model_evaluation(self):
        self.logger.info("Evaluating model...")

        # Delete results path images to save the new ones
        delete_all_files(cfg.results_path_final)
        start_time = time.time()
        pipeline.predictions = pipeline.pred_model.evaluate_model(pipeline.X_test,
                                                                  mc_iterations=pipeline.params["mc_inference"])

        # pipeline.predictions = pipeline.pred_model.evaluate_model(pipeline.X_test)
        end_time = time.time()
        self.testing_time = end_time - start_time  # Testing time in seconds

        pipeline.df_pred = pd.DataFrame(pipeline.predictions)

        id_counts = pipeline.test_df.groupby('id')['cycle'].nunique()
        pipeline.df_pred['Battery'] = np.concatenate([np.repeat(id, count) for id, count in id_counts.items()])
        # pipeline.df_pred['Battery'] = pipeline.test_df['id'].unique()[0]
        pipeline.df_pred['Cycle'] = np.concatenate(pipeline.test_df.groupby('id')['cycle'].unique().values)
        # self.df_pred['Load_Profile'] = np.repeat(self.test_df['Load_Profile'].unique(), 60)
        # self.df_pred['Ageing_Profile'] = np.tile(self.test_df['Ageing_Profile'].unique(), 10)
        pipeline.df_pred['Actual'] = np.squeeze(pipeline.y_test)

        # columns = ['Battery', 'Cycle'] + list(pipeline.predictions.keys()) + ['Actual']
        # pipeline.df_pred = pipeline.df_pred[columns]

        self.logger.info(f"Evaluation completed in {self.testing_time:.2f} seconds.")

    def get_metrics(self, prior_predictive_check=False):
        self.logger.info("Getting metrics...")

        # Get different metrics
        self.acc, self.cal, self.sharp, self.score = get_prob_metrics_cap_final(pipeline.df_pred)

        # Plot training history
        if not prior_predictive_check:
            plot_history(pipeline.history, cfg.img_path_final)
            # Single posterior distribution
            plot_single_posterior(pipeline.posterior_weights_bias[1][0].flatten()[14], pipeline.posterior_weights_bias[1][1].flatten()[14],
                                  results_path=cfg.img_path_final)
            # plot_single_prior(pipeline.prior_weights_biases[1][0].flatten()[14], pipeline.prior_weights_biases[1][1].flatten()[14],
            #                   results_path=cfg.img_path_final)
            # plot_prior_posterior_distributions(pipeline.prior_weights_biases[1][0].flatten()[14], pipeline.prior_weights_biases[1][1].flatten()[14],
            #                                    pipeline.posterior_weights_bias[1][0].flatten()[14], pipeline.posterior_weights_bias[1][1].flatten()[14],
            #                                    results_path=cfg.img_path_final)
            # Posterior distribution of means and stds
            plot_weight_distributions(pipeline.posterior_weights_bias[1][0].flatten(), pipeline.posterior_weights_bias[1][1].flatten(),
                                      results_path=cfg.img_path_final)

            # Posterior pred check
            self.pred_model.posterior_predictive_check(self.X_test, self.y_test, 100)

        else:
            self.pred_model.prior_predictive_check(self.X_test, self.y_test, 100)

        # Generate and save images for each set of metrics
        metrics_image(pipeline.acc, cfg.results_path_final + "/accuracy_metrics.png")
        metrics_image(pipeline.cal, cfg.results_path_final + "/calibration_metrics.png")
        metrics_image(pipeline.sharp, cfg.results_path_final + "/sharpness_metrics.png")
        metrics_image(pipeline.score, cfg.results_path_final + "/score_metrics.png")

        # Functions applicable to all prob_metric_models
        total_uncertainty_cap_final(pipeline.df_pred, cfg.img_path_final)
        model_cal_sharp(pipeline.df_pred, cfg.img_path_final)

        # Aleatoric and Epistemic Uncertainty for each profile
        uncertainty_pred_cap_final(pipeline.df_pred, cfg.img_path_final)

        # Calibration
        plot_calibration_with_uncertainty(pipeline.df_pred, results_path=cfg.img_path_final)

        # Residual analysis
        plot_residual_diagnostics(pipeline.df_pred, results_path=cfg.img_path_final)

        # def cap_final(df_pred, img_path):
        #     batt_name = df_pred['Battery'][0]
        #     pal = sns.color_palette()
        #     fig, ax = plt.subplots(figsize=(10, 6))
        #     ax.tick_params(labelsize=12)
        #     ax.set_ylabel("Capacity (Ah)", fontsize=16)
        #     ax.set_xlabel("Cycles", fontsize=16)
        #     plt.title(f'Degradation of Measured Capacity {batt_name}')
        #     plt.plot(df_pred["Cycle"], df_pred["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
        #     plt.plot(df_pred["Cycle"], df_pred["Predictions"], linestyle='-', alpha=0.8, label='Expected Value')
        #     plt.grid(axis='y', linestyle='--', alpha=0.7)
        #     ax.legend(loc='best')
        #     # plt.show()
        #     fig.savefig(f"{img_path}/Capacity_fade_{batt_name}.png")
        #     # fig.savefig(f"{img_path}")
        #     plt.close(fig)
        #
        # cap_final(pipeline.df_pred, cfg.img_path_final)

    # def get_metrics(self, prior_predictive_check=False):
    #     self.logger.info("Getting metrics...")
    #
    #     self.pred_model.prior_predictive_check(self.X_test, self.y_test, 100)
    #
    #     # Get different metrics
    #     self.acc, self.cal, self.sharp, self.score = get_prob_metrics_cap(self.df_pred)
    #
    #     if prior_predictive_check == False:
    #         # Plot training history
    #         plot_history(self.history, cfg.img_path_final)
    #
    #     # Generate and save images for each set of metrics
    #     metrics_image(self.acc, cfg.results_path_final + "/accuracy_metrics.png")
    #     metrics_image(self.cal, cfg.results_path_final + "/calibration_metrics.png")
    #     metrics_image(self.sharp, cfg.results_path_final + "/sharpness_metrics.png")
    #     metrics_image(self.score, cfg.results_path_final + "/score_metrics.png")
    #
    #     # Functions applicable to all prob_metric_models
    #     total_uncertainty_cap(self.df_pred, cfg.img_path_final)
    #     model_cal_sharp(self.df_pred, cfg.img_path_final)
    #
    #     # Aleatoric and Epistemic Uncertainty for each profile
    #     uncertainty_pred_cap(self.df_pred, cfg.img_path_final)

    def mlflow_save_params_metrics(self, prior_predictive_check=False):
        self.logger.info("Saving params...")

        # Log parameters
        mlflow.log_param("features", self.features)
        mlflow.log_param("target", self.target)
        mlflow.log_params(self.params)

        # Log metric
        mlflow.log_metric(f"test_mae", self.acc['mae'].values[0])
        mlflow.log_metric(f"test_mse", self.acc['mse'].values[0])
        mlflow.log_metric(f"test_crps", self.score['crps'].values[0])
        mlflow.log_metric(f"test_nll", self.score['nll'].values[0])

        # Log training and testing times
        if not prior_predictive_check:
            mlflow.log_metric("training_time", self.training_time)
        mlflow.log_metric("testing_time", self.testing_time)

    def mlflow_save_artifacts(self):
        self.logger.info("Saving additional artifacts...")
        # Log Results
        mlflow.log_artifact(f"{cfg.results_path_final}")
        # Log Models
        mlflow.log_artifact(f"{cfg.model_artifacts_path_final}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    # set the tracking uri to log runs on a tracking server
    mlflow.set_tracking_uri(cfg.remote_server_uri)
    # Initi Mlflow client
    client = MlflowClient()

    # If the project does not exists, it creates a new one
    try:
        # Creates a new experiment
        experiment_id = client.create_experiment(cfg.registered_final_model_name)
    # If the project already exists, it is taken the project id
    except MlflowException:
        # Retrieves the experiment id from the already created project
        experiment_id = client.get_experiment_by_name(cfg.registered_final_model_name).experiment_id

    train = True

    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{cfg.mlflow_final_run_name}"):
        pipeline = Pipeline(train)
        pipeline.load_data(proccesing=False)
        pipeline.preprocessing(proccesing=False)
        pipeline.split_data(split=True)
        pipeline.model_training(prior_predictive_check=False, benchmark_model=False)
        pipeline.model_evaluation()
        pipeline.get_metrics(prior_predictive_check=False)
        pipeline.mlflow_save_params_metrics(prior_predictive_check=False)
        pipeline.mlflow_save_artifacts()
