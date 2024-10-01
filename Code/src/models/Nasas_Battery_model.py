#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/28/24 at 15:10:45

@author: jalcibar
"""
import numpy as np
import pandas as pd
from progpy.models import BatteryElectroChemEOD as Battery
import matplotlib.pyplot as plt
import random

# Set a fixed seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def create_load_profile():
    mean_current = random.uniform(1.8, 2.4)
    std_dev = random.uniform(0.1, 0.3)
    min_current = mean_current - 0.5
    max_current = mean_current + 0.5
    profile = {
        'mean': mean_current,
        'std_dev': std_dev,
        'min': min_current,
        'max': max_current
    }
    return profile


SIMULATION_OPTIONS = {
    'save_freq': 1,
    'dt': 1,
    'threshold_keys': ['EOD'],
    'print': True
}


def main():
    all_simulation_results = []

    NUM_PROFILES = 50

    qMobile_values = np.linspace(7600, 5320, num=60)
    R0_values = np.linspace(0.117215, 0.345215, num=60)

    cycle_counter = 0

    for profile_idx in range(NUM_PROFILES):
        load_profile = create_load_profile()


        def future_load_eqn(t, x=None):
            rng = np.random.RandomState(int(t))
            steps = int(t) + 1
            # random_walk = np.cumsum(np.random.normal(0, load_profile['std_dev'], steps))
            random_walk = np.cumsum(rng.normal(0, load_profile['std_dev'], steps))
            current = load_profile['mean'] + random_walk[-1]
            current = np.clip(current, load_profile['min'], load_profile['max'])
            return BATTERY.InputContainer({'i': current})


        for i, (R0, qMobile) in enumerate(zip(R0_values, qMobile_values)):
            print(f"Profile {profile_idx + 1}, Battery: R0={R0:.6f}, qMobile={qMobile:.5f}")
            BATTERY = Battery(R0=R0, qMobile=qMobile)
            print('------------------------------------------------')
            simulated_result = BATTERY.simulate_to_threshold(future_load_eqn, **SIMULATION_OPTIONS)

            # Create DataFrame for this simulation
            simulation_df = pd.concat([
                simulated_result.inputs.frame,
                simulated_result.outputs.frame,
                simulated_result.states.frame,
                simulated_result.event_states.frame
            ], axis=1)
            simulation_df = simulation_df.reset_index()
            simulation_df = simulation_df.loc[:, ~simulation_df.columns.duplicated(keep='first')]
            cycle_counter += 1
            simulation_df['cycle'] = cycle_counter
            simulation_df['Load_Profile'] = profile_idx + 1
            simulation_df['Ageing_Profile'] = i + 1
            simulation_df['R0'] = R0
            simulation_df['qMobile'] = qMobile

            all_simulation_results.append(simulation_df)


    final_df = pd.concat(all_simulation_results, ignore_index=True)

    # Reorder columns to put identification columns first
    cols = ['cycle', 'Load_Profile', 'Ageing_Profile', 'R0', 'qMobile'] + [col for col in final_df.columns if
                                                                 col not in ['cycle', 'Load_Profile', 'Ageing_Profile', 'R0', 'qMobile' ]]
    final_df = final_df[cols]

    print("Simulation completed. Final DataFrame shape:", final_df.shape)

    return final_df


if __name__ == "__main__":
    df = main()
    # Save the results to a CSV file
    df.to_csv('/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/57 - Journal_2024/Code/data/raw/battery_simulations_dataset.csv', index=False)
    print("Results saved to 'battery_simulations_results.csv'")
