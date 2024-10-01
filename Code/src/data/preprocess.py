#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 7/18/24 at 09:39:40

@author: jalcibar
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import random


def create_cycle_column(df):
    # Initialize variables
    cycle = 1
    current_load = df['Load_Profile'].iloc[0]
    current_age = df['Ageing_Profile'].iloc[0]
    cycles = []

    # Create a tqdm progress bar
    pbar = tqdm(total=len(df), desc="Processing rows")

    # Iterate through the dataframe
    for _, row in df.iterrows():
        if row['Load_Profile'] != current_load or (row['Ageing_Profile'] != current_age):
            cycle += 1
            current_load = row['Load_Profile']
            current_age = row['Ageing_Profile']
        cycles.append(cycle)

        # Update the progress bar
        pbar.update(1)

    # Close the progress bar
    pbar.close()

    # Add the cycle column to the dataframe
    df['cycle'] = cycles

    return df


# def pad_cycle(group: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Pads each group of data to the length of the longest cycle.
#
#     Args:
#         group (pd.DataFrame): A subgroup of the main dataframe, typically one cycle of data for a specific ID.
#         df (pd.DataFrame): The main dataframe containing all groups, used to determine the maximum cycle length.
#
#     Returns:
#         pd.DataFrame: The input group padded with additional rows to match the longest cycle in the dataframe.
#     """
#     # Determine the maximum cycle length
#     standard_length = df.groupby(['cycle']).size().max()
#     # Calculate the amount of padding needed
#     padding_size = standard_length - group.shape[0]
#     if padding_size > 0:
#         # Replicate the last row for padding
#         last_row = group.iloc[-1:]
#         padding = pd.concat([last_row] * padding_size, ignore_index=True)
#         group = pd.concat([group, padding], ignore_index=True)
#     return group


def pad_cycle(group: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """
    Pads each group of data to the length of the longest cycle.
    For the 'time' column, it increments the value by 1 for each padded row.

    Args:
        group (pd.DataFrame): A subgroup of the main dataframe, typically one cycle of data for a specific ID.
        df (pd.DataFrame): The main dataframe containing all groups, used to determine the maximum cycle length.

    Returns:
        pd.DataFrame: The input group padded with additional rows to match the longest cycle in the dataframe.
    """
    # Determine the maximum cycle length
    standard_length = df.groupby(['cycle']).size().max()
    # Calculate the amount of padding needed
    padding_size = standard_length - group.shape[0]

    if padding_size > 0:
        # Create a copy of the last row for padding
        last_row = group.iloc[-1:].copy()
        padding = pd.concat([last_row] * padding_size, ignore_index=True)

        # Increment the 'time' column for padded rows
        if 'time' in padding.columns:
            last_time = group['time'].iloc[-1]
            padding['time'] = range(last_time + 1, last_time + padding_size + 1)

        group = pd.concat([group, padding], ignore_index=True)

    return group



# def pad_cycle(group: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Pads each group of data to the length of the longest cycle.
#     For the 'time' column, it increments the value by 1 for each padded row.
#     Other columns replicate the last value of the cycle.
#
#     Args:
#         group (pd.DataFrame): A subgroup of the main dataframe, typically one cycle of data for a specific ID.
#         df (pd.DataFrame): The main dataframe containing all groups, used to determine the maximum cycle length.
#
#     Returns:
#         pd.DataFrame: The input group padded with additional rows to match the longest cycle in the dataframe.
#     """
#     # Determine the maximum cycle length across all groups
#     standard_length = df.groupby('cycle').size().max()
#
#     # Calculate the amount of padding needed
#     padding_size = standard_length - group.shape[0]
#
#     if padding_size > 0:
#         # Create a DataFrame with the last row repeated 'padding_size' times
#         last_row = group.iloc[-1]
#         padding = pd.DataFrame([last_row] * padding_size)
#
#         # Adjust the 'time' column in the padding DataFrame
#         last_time = group['time'].iloc[-1]
#         # padding['time'] = range(last_time + 1, last_time + padding_size + 1)
#         padding['time'] = [last_time + i + 1.0 for i in range(padding_size)]
#
#         # Concatenate the original group with the padding
#         group = pd.concat([group, padding], ignore_index=True)
#
#     return group


def reshape_data(df: pd.DataFrame,
                 group_columns: list[str],
                 features: list[str],
                 target: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reshapes data by grouping and then extracting features and target arrays.

    Args:
        df (pd.DataFrame): The original dataframe to be grouped and reshaped.
        group_columns (List[str]): The columns to group by.
        features (List[str]): The list of column names to be used as features.
        target (str): The column name to be used as target.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Tuple of arrays, first of features and second of target.
    """
    # Group the DataFrame by the specified columns
    grouped_df = df.groupby(group_columns)

    feature_array = np.array([group[features].values for _, group in grouped_df])
    target_array = np.array([group[target].iloc[0] for _, group in grouped_df])

    return feature_array, target_array


def normalize_data(X_train: np.ndarray, X_test: np.ndarray) -> (np.ndarray, np.ndarray):
    """Normalize the input data using MinMaxScaler.

    Args:
        X_train: Training data to fit the MinMaxScaler.
        X_test: Test data to be transformed using the fitted scaler.

    Returns:
        np.ndarray, np.ndarray: Normalized versions of X_train and X_test.
    """
    original_shape_train = X_train.shape
    original_shape_test = X_test.shape

    # Reshape arrays to 2D for normalization
    reshaped_train = X_train.reshape(-1, X_train.shape[-1])
    reshaped_test = X_test.reshape(-1, X_test.shape[-1])

    # Fit scaler on training data and transform both train and test data
    scaler = MinMaxScaler()
    normalized_train = scaler.fit_transform(reshaped_train)
    normalized_test = scaler.transform(reshaped_test)

    # Reshape back to original shapes
    return normalized_train.reshape(original_shape_train), normalized_test.reshape(original_shape_test)




class BatterySelector:
    def __init__(self, total_batteries=50, test_percentage=0.2, seed=42):
        self.total_batteries = total_batteries
        self.test_size = int(total_batteries * test_percentage)
        self.train_size = total_batteries - self.test_size
        self.all_battery_ids = list(range(1, total_batteries + 1))
        self.train_battery_ids = []
        self.test_battery_ids = []
        self.seed = seed

        # Set the random seed for reproducibility
        random.seed(self.seed)

    def select_batteries(self):
        # Randomly shuffle the list of all battery IDs
        random.shuffle(self.all_battery_ids)

        # Select test battery IDs
        self.test_battery_ids = self.all_battery_ids[:self.test_size]

        # Select train battery IDs
        self.train_battery_ids = self.all_battery_ids[self.test_size:]

    def __str__(self):
        return (f"BatterySelector(seed={self.seed})\n"
                f"Train battery IDs (first 10): {self.train_battery_ids[:10]}...\n"
                f"Test battery IDs (first 10): {self.test_battery_ids[:10]}...\n"
                f"Number of train batteries: {len(self.train_battery_ids)}\n"
                f"Number of test batteries: {len(self.test_battery_ids)}")



