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
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

import configs.config as cfg
from src.data.preprocess import pad_cycle, reshape_data, normalize_data, BatterySelector
from src.evaluation.metrics import get_prob_metrics_cap
from src.evaluation.plots import metrics_image, plot_history, total_uncertainty_cap, uncertainty_pred_cap, \
    model_cal_sharp
from src.models.BCNN_physics_priors import BCNN_VI_FO
from src.utils.file_processing import delete_all_files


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

        self.features = ["i", "v", "t", "time"]
        self.target = "qMobile"

    def load_data(self, proccesing=True):
        self.logger.info("Loading data...")
        if proccesing:
            self.dataset = pd.read_csv(cfg.dataset_path)
        else:
            pass

    def preprocessing(self, proccesing=True):
        self.logger.info("Preprocessing data...")

        if proccesing:
            # 1. Convert qMobile from coulomb to Ah. 1 Ah --> 3600 coulomb
            print("Capacity transformation")
            self.dataset["qMobile"] = self.dataset["qMobile"]/3600
            # 2. Convert time column in int
            print("Time to integer")
            self.dataset["time"] = self.dataset["time"].astype(int)
            # 3. Padding --> Apply the padding function to each cycle
            print("Padding")
            self.data_padded = self.dataset.groupby(['cycle']).apply(pad_cycle, self.dataset).reset_index(
                drop=True)
            # self.data_padded.save in path cfg.processed_data_path
            self.data_padded.to_csv(cfg.processed_data_path, index=False)
        else:
            self.data_padded = pd.read_csv(cfg.processed_data_path)

    def split_data(self, split=True, seed=42):
        self.logger.info("Splitting data...")

        selector = BatterySelector(seed=seed)
        selector.select_batteries()
        # print(selector)

        self.train_battery_ids = selector.train_battery_ids
        self.test_battery_id = selector.test_battery_ids

        # Filter data for training and testing sets
        self.train_df = self.data_padded[self.data_padded['Load_Profile'].isin(self.train_battery_ids)]
        self.train_df.reset_index(inplace=True, drop=True)
        self.test_df = self.data_padded[self.data_padded['Load_Profile'].isin(self.test_battery_id)]
        self.test_df.reset_index(inplace=True, drop=True)

        if split:
            # Select features, split and reshape
            self.X_train, self.y_train = reshape_data(self.train_df, ['cycle'], self.features, self.target)
            self.X_test, self.y_test = reshape_data(self.test_df, ['cycle'], self.features, self.target)

            # Normalize values
            self.X_train, self.X_test = normalize_data(self.X_train, self.X_test)
        else:
            pass
    def save_data(self, split=True):
        if split:
            #  Save train and test data for mlflow
            np.save(os.path.join(cfg.data_path, "X_train.npy"), self.X_train)
            np.save(os.path.join(cfg.data_path, "X_test.npy"), self.X_test)
            np.save(os.path.join(cfg.data_path, "y_train.npy"), self.y_train)
            np.save(os.path.join(cfg.data_path, "y_test.npy"), self.y_test)
        else:
            # Load data
            self.X_train = np.load(os.path.join(cfg.data_path, "X_train.npy"))
            self.X_test = np.load(os.path.join(cfg.data_path, "X_test.npy"))
            self.y_train = np.load(os.path.join(cfg.data_path, "y_train.npy"))
            self.y_test = np.load(os.path.join(cfg.data_path, "y_test.npy"))

    def model_training(self):
        self.logger.info("Training BCNN with Variational Inference --> Flipout")

        self.params = {"filter_1D": 8, "filter_2D": 8, "filter_3D": 16,
                       "Kernel_size_1D": 1, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
                       "padding": "same", "Initializer": "GlorotUniform",
                       "Dropout_1D": 0.1, "Dropout_2D": 0.1, "Dropout_3D": 0,
                       "FC_layer1": 16, "FC_layer2": 8, "epochs": 200, "batch_size": 16, "optimizer": "Adam",
                       "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "weight_decay": 1e-6,
                       "loss": "gaussian_nll", "mc_inference": 100
                       }

        # Start timing
        start_time = time.time()
        self.pred_model = BCNN_VI_FO(X_train=self.X_train, params=self.params)

        self.history = self.pred_model.train_model(X_train=self.X_train, Y_train=self.y_train,
                                                   check_path=cfg.checkpoint_path,
                                                   history_path=cfg.history_path)

        # End timing
        end_time = time.time()
        self.training_time = end_time - start_time  # Training time in seconds
        self.logger.info(f"Training completed in {self.training_time:.2f} seconds.")

    def model_evaluation(self):
        self.logger.info("Evaluating model...")

        # Delete results path images to save the new ones
        delete_all_files(cfg.results_path)
        start_time = time.time()
        self.predictions = self.pred_model.evaluate_model(self.X_test,
                                                          mc_iterations=self.params["mc_inference"])
        end_time = time.time()
        self.testing_time = end_time - start_time  # Testing time in seconds

        self.df_pred = pd.DataFrame(self.predictions)
        # self.df_pred['Battery'] = self.test_df['id'].unique()[0]
        # self.df_pred['Cycle'] = self.test_df['cycle'].unique()
        self.df_pred['Load_Profile'] = np.repeat(self.test_df['Load_Profile'].unique(), 60)
        self.df_pred['Ageing_Profile'] = np.tile(self.test_df['Ageing_Profile'].unique(), 10)
        self.df_pred['Actual'] = np.squeeze(self.y_test)
        #
        # columns = ['Battery', 'Cycle'] + list(self.predictions.keys()) + ['Actual']
        # self.df_pred = self.df_pred[columns]

        self.logger.info(f"Evaluation completed in {self.testing_time:.2f} seconds.")


    def get_metrics(self):
        self.logger.info("Getting metrics...")

        # Get different metrics
        self.acc, self.cal, self.sharp, self.score = get_prob_metrics_cap(self.df_pred)

        # Plot training history
        plot_history(self.history, cfg.img_path)

        # Generate and save images for each set of metrics
        metrics_image(self.acc, cfg.results_path + "/accuracy_metrics.png")
        metrics_image(self.cal, cfg.results_path + "/calibration_metrics.png")
        metrics_image(self.sharp, cfg.results_path + "/sharpness_metrics.png")
        metrics_image(self.score, cfg.results_path + "/score_metrics.png")

        # Functions applicable to all prob_metric_models
        total_uncertainty_cap(self.df_pred, cfg.img_path)
        model_cal_sharp(self.df_pred, cfg.img_path)

        # Aleatoric and Epistemic Uncertainty for each profile
        uncertainty_pred_cap(self.df_pred, cfg.img_path)

    def mlflow_save_params_metrics(self):
        self.logger.info("Saving params...")

        # Log parameters
        mlflow.log_param("features", self.features)
        mlflow.log_param("target", self.target)
        mlflow.log_params(self.params)

        # Log metric
        mlflow.log_metric(f"test_mae", pipeline.acc['mae'].values[0])
        mlflow.log_metric(f"test_mse", self.acc['mse'].values[0])
        mlflow.log_metric(f"test_crps", self.score['crps'].values[0])
        mlflow.log_metric(f"test_nll", self.score['nll'].values[0])

        # Log training and testing times
        mlflow.log_metric("training_time", self.training_time)
        mlflow.log_metric("testing_time", self.testing_time)

    def mlflow_save_artifacts(self):
        self.logger.info("Saving additional artifacts...")
        # Log Results
        mlflow.log_artifact(f"{cfg.results_path}")
        # Log Models
        mlflow.log_artifact(f"{cfg.model_artifacts_path}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    # set the tracking uri to log runs on a tracking server
    mlflow.set_tracking_uri(cfg.remote_server_uri)
    # Initi Mlflow client
    client = MlflowClient()

    # If the project does not exists, it creates a new one
    try:
        # Creates a new experiment
        experiment_id = client.create_experiment(cfg.registered_model_name)
    # If the project already exists, it is taken the project id
    except MlflowException:
        # Retrieves the experiment id from the already created project
        experiment_id = client.get_experiment_by_name(cfg.registered_model_name).experiment_id

    train = True

    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{cfg.mlflow_run_name}"):
        pipeline = Pipeline(train)
        pipeline.load_data(proccesing=False)
        pipeline.preprocessing(proccesing=False)
        pipeline.split_data(split=False, seed=58)
        pipeline.save_data(split=False)
        pipeline.model_training()
        pipeline.model_evaluation()
        pipeline.get_metrics()
        pipeline.mlflow_save_params_metrics()
        pipeline.mlflow_save_artifacts()


