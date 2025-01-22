#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/19/23 at 17:09:25

@author: jalcibar
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import uncertainty_toolbox as uct
from scipy.stats import gaussian_kde
from torch.distributed.pipelining import pipeline
from tqdm import tqdm
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf

# def plot_history(history, save_fig_path):
#     loss = history['loss']
#     val_loss = history['val_loss']
#     elbo_loss = history['elbo']
#     val_loss = history['val_elbo']
#     phy_loss = history['phy_loss']
#     phy_val_loss = history['val_phy_loss']
#     epochs = range(1, len(loss) + 1)
#     # Plotting
#     fig = plt.figure(figsize=(10, 6))
#     plt.plot(epochs, elbo_loss, label='ELBO loss')
#     plt.plot(epochs, phy_loss, label='Physics loss')
#     plt.plot(epochs, loss, label='Total loss')
#     # plt.title('Training and Validation Loss')
#     plt.xlabel('Epochs')
#     plt.ylabel('Loss')
#     plt.legend()
#     fig.savefig(f"{save_fig_path}/training_losses.png")
#     plt.close(fig)


def plot_history(history, save_fig_path):
    loss = history['loss']
    val_loss = history['val_loss']
    epochs = range(1, len(loss) + 1)
    # Plotting
    fig = plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss, label='Training loss')
    plt.plot(epochs, val_loss, label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    fig.savefig(f"{save_fig_path}/training_losses.png")
    plt.close(fig)

def uncertainty_pred_cap_final(df_pred, img_path):
    for batt in tqdm(df_pred['Battery'].unique()):
        df = df_pred[df_pred["Battery"] == batt]
        df.reset_index(inplace=True, drop=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        pal = sns.color_palette()
        ax1.plot(df_pred["Cycle"], df_pred['Actual'], alpha=1, color=pal[1], label='Ground Truth')
        ax1.plot(df_pred["Cycle"], df_pred['Pred_mean'], lw=1, color=pal[7], label='Expected Value')
        ax1.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Aleatoric'],
                         df_pred['Pred_mean'] + df_pred['Aleatoric'],
                         alpha=0.4,
                         zorder=3, color="lightsteelblue", label='Al.')
        ax1.set_ylabel("Capacity (Ah)", fontsize=16)
        ax1.legend(loc='best')
        ax1.set_title('Aleatoric', fontsize=20)
        ax1.tick_params(labelsize=12)
        ax1.grid(False)
        ax2.plot(df_pred["Cycle"], df_pred['Actual'], alpha=1, color=pal[1], label='Ground Truth')
        ax2.plot(df_pred["Cycle"], df_pred['Pred_mean'], lw=1, color=pal[7], label='Expected Value')
        ax2.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Epistemic'],
                         df_pred['Pred_mean'] + df_pred['Epistemic'],
                         alpha=0.3,
                         zorder=3, color=pal[4], label='Ep.')
        ax2.legend(loc='best')
        ax2.set_title('Epistemic', fontsize=20)
        ax2.tick_params(labelsize=12)
        ax2.grid(False)
        # Save plot
        fig.savefig(f"{img_path}/Flight_{batt}_Uncer.png")
        plt.close(fig)


# def uncertainty_pred_cap_final(df_pred, img_path):
#     batt_name = df_pred['Battery'][0]
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
#     pal = sns.color_palette()
#     ax1.plot(df_pred["Cycle"], df_pred['Actual'], alpha=1, color=pal[1], label='Ground Truth')
#     ax1.plot(df_pred["Cycle"], df_pred['Pred_mean'], lw=1, color=pal[7], label='Expected Value')
#     ax1.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Aleatoric'],
#                      df_pred['Pred_mean'] + df_pred['Aleatoric'],
#                      alpha=0.4,
#                      zorder=3, color="lightsteelblue", label='Al.')
#     ax1.set_ylabel("Capacity (Ah)", fontsize=16)
#     ax1.legend(loc='best')
#     ax1.set_title('Aleatoric', fontsize=20)
#     ax1.tick_params(labelsize=12)
#     ax2.plot(df_pred["Cycle"], df_pred['Actual'], alpha=1, color=pal[1], label='Ground Truth')
#     ax2.plot(df_pred["Cycle"], df_pred['Pred_mean'], lw=1, color=pal[7], label='Expected Value')
#     ax2.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Epistemic'],
#                      df_pred['Pred_mean'] + df_pred['Epistemic'],
#                      alpha=0.3,
#                      zorder=3, color=pal[4], label='Ep.')
#     ax2.legend(loc='best')
#     ax2.set_title('Epistemic', fontsize=20)
#     ax2.tick_params(labelsize=12)
#     # plt.show()
#     # Save plot
#     fig.savefig(f"{img_path}/Discharge_Cycle_{batt_name}_Uncer.png")
#     plt.close(fig)


def uncertainty_pred_cap(df_pred, img_path):
    for profile in tqdm(df_pred['Load_Profile'].unique()):
        df = df_pred[df_pred["Load_Profile"] == profile]
        df.reset_index(inplace=True, drop=True)
        batt_name = df['Load_Profile'].unique()[0]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        pal = sns.color_palette()
        ax1.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax1.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Aleatoric'], df['Pred_mean'] + df['Aleatoric'],
                         alpha=0.3,
                         zorder=3, color=pal[0], label='Al.')
        ax1.set_ylabel("Capacity (Ah)", fontsize=16)
        ax1.legend(loc='best')
        ax1.set_title('Aleatoric', fontsize=20)
        ax1.tick_params(labelsize=12)
        ax2.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax2.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax2.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Epistemic'], df['Pred_mean'] + df['Epistemic'],
                         alpha=0.3,
                         zorder=3, color=pal[4], label='Ep.')
        ax2.legend(loc='best')
        ax2.set_title('Epistemic', fontsize=20)
        ax2.tick_params(labelsize=12)
        # Save plot
        fig.savefig(f"{img_path}/Flight_{batt_name}_Uncer.png")
        plt.close(fig)


def prediction_distribution(yhat, mean, img_path):
    yhat_np = yhat.numpy()
    plot = sns.displot(yhat_np, kind="kde", fill=True)
    plot.set_axis_labels(x_var='Predicted Voltage', y_var='Density')
    plot.set_titles(title='Predicted Distribution')
    plt.axvline(mean, color="red")
    plt.savefig(f"{img_path}/pred_distribution.png")
    plt.close()


def total_uncertainty_cap_final(df_pred, img_path):
    for batt in df_pred['Battery'].unique():
        df = df_pred[df_pred["Battery"] == batt]
        pal = sns.color_palette()
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.tick_params(labelsize=12)
        ax.set_ylabel("Capacity (Ah)", fontsize=16)
        ax.set_xlabel("Cycles", fontsize=16)
        plt.title(f'Degradation of Measured Capacity {batt}')
        plt.plot(df_pred["Cycle"], df_pred["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
        plt.plot(df_pred["Cycle"], df_pred["Pred_mean"], linestyle='-', alpha=0.8, label='Expected Value')
        ax.fill_between(df_pred["Cycle"].to_numpy(),
                        df_pred['Pred_mean'] - df_pred['Total_Unc'],
                        df_pred['Pred_mean'] + df_pred['Total_Unc'],
                        color="blue", alpha=0.1, label='Total_Unc')
        # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] - df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
        # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] + df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        ax.legend(loc='best')
        # plt.show()
        fig.savefig(f"{img_path}/Capacity_fade_{batt}_Total_Unc.png")
        # fig.savefig(f"{img_path}")
        plt.close(fig)

# def total_uncertainty_cap_final(df_pred, img_path):
#     batt_name = df_pred['Battery'][0]
#     pal = sns.color_palette()
#     fig, ax = plt.subplots(figsize=(10, 6))
#     ax.tick_params(labelsize=12)
#     ax.set_ylabel("Capacity (Ah)", fontsize=16)
#     ax.set_xlabel("Cycles", fontsize=16)
#     plt.title(f'Degradation of Measured Capacity {batt_name}')
#     plt.plot(df_pred["Cycle"], df_pred["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
#     plt.plot(df_pred["Cycle"], df_pred["Pred_mean"], linestyle='-', alpha=0.8, label='Expected Value')
#     ax.fill_between(df_pred["Cycle"].to_numpy(),
#                     df_pred['Pred_mean'] - df_pred['Total_Unc'],
#                     df_pred['Pred_mean'] + df_pred['Total_Unc'],
#                     color="blue", alpha=0.1, label='Total_Unc')
#     # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] - df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
#     # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] + df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
#     plt.grid(axis='y', linestyle='--', alpha=0.7)
#     ax.legend(loc='best')
#     # plt.show()
#     fig.savefig(f"{img_path}/Capacity_fade_{batt_name}_Total_Unc.png")
#     # fig.savefig(f"{img_path}")
#     plt.close(fig)


def cap_final(df_pred, img_path):
    batt_name = df_pred['Battery'][0]
    pal = sns.color_palette()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.tick_params(labelsize=12)
    ax.set_ylabel("Capacity (Ah)", fontsize=16)
    ax.set_xlabel("Cycles", fontsize=16)
    plt.title(f'Degradation of Measured Capacity {batt_name}')
    plt.plot(df_pred["Cycle"], df_pred["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
    plt.plot(df_pred["Cycle"], df_pred["Pred_mean"], linestyle='-', alpha=0.8, label='Expected Value')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(loc='best')
    # plt.show()
    fig.savefig(f"{img_path}/Capacity_fade_{batt_name}.png")
    # fig.savefig(f"{img_path}")
    plt.close(fig)


def total_uncertainty_cap(df_pred, img_path):
    for profile in df_pred['Load_Profile'].unique():
        df = df_pred[df_pred["Load_Profile"] == profile]
        batt_name = df['Load_Profile'].unique()[0]
        pal = sns.color_palette()
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.tick_params(labelsize=12)
        ax.set_ylabel("Capacity (Ah)", fontsize=16)
        ax.set_xlabel("Cycles", fontsize=16)
        plt.title(f'Degradation of Measured Capacity #{batt_name}')
        plt.plot(df["Ageing_Profile"], df["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
        plt.plot(df["Ageing_Profile"], df["Pred_mean"], linestyle='-', alpha=0.8, label='Expected Value')
        ax.fill_between(df["Ageing_Profile"].to_numpy(),
                        df['Pred_mean'] - df['Total_Unc'],
                        df['Pred_mean'] + df['Total_Unc'],
                        color="blue", alpha=0.1, label='Total_Unc')
        # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] - df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
        # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] + df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        ax.legend(loc='best')
        # plt.show()
        fig.savefig(f"{img_path}/Capacity_fade_{batt_name}_Total_Unc.png")
        # fig.savefig(f"{img_path}")
        plt.close(fig)


def metrics_image(df_metrics, results_path):
    cell_values = np.array([[round(x, 4) if isinstance(x, float) else x for x in row] for row in df_metrics.values])
    fig, ax = plt.subplots(figsize=(8, 10))  # Adjust the figsize as needed
    ax.axis('off')
    table = ax.table(cellText=cell_values, colLabels=df_metrics.columns, loc='center',
                     cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.2)  # Adjust scaling as needed for table appearance
    # Save plot
    fig.savefig(f"{results_path}")
    plt.close(fig)


def model_cal_sharp(df_pred, results_path):
    # Assuming uct.viz.set_style() sets the desired style for both subplots
    uct.viz.update_rc('figure.dpi', 130)
    uct.viz.update_rc('text.usetex', False)

    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.7, 4.29))

    uct.viz.plot_calibration(df_pred["Pred_mean"].values[::], df_pred["Total_Unc"].values[::],
                             df_pred["Actual"].values[::], ax=ax1)
    ax1.set_title('Model Calibration')

    uct.viz.plot_sharpness(df_pred["Total_Unc"].values[::], ax=ax2, n_subset=20)
    ax2.set_title('Model Sharpness')

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(f"{results_path}/model_cal_sharp.png")
    plt.close(fig)


def plot_single_posterior(mean, std, n_samples=10000, figsize=(10, 6), results_path=None):
    """
       Plot the posterior distribution of a single weight from a Bayesian Neural Network.

       Args:
           mean (float): Mean value of the weight
           std (float): Standard deviation of the weight
           n_samples (int, optional): Number of samples to generate. Defaults to 10000.
           figsize (tuple, optional): Figure size (width, height). Defaults to (10, 6).
           save_path (str, optional): Path to save the plot. If None, plot is not saved.
       """
    std = abs(std)
    # Generate samples from this distribution
    samples = np.random.normal(mean, std, n_samples)

    # Create the plot
    plt.figure(figsize=figsize)
    sns.set_style("whitegrid")

    # Plot the distribution
    sns.kdeplot(data=samples, fill=True)

    plt.title(f'Weight Posterior Distribution (μ={mean:.4f}, σ={std:.4f})')
    plt.xlabel('Weight Value')
    plt.ylabel('Density')

    # Add vertical lines
    plt.axvline(mean, color='red', linestyle='--', label='Mean')
    plt.axvline(mean + std, color='green', linestyle=':', label='±1 std')
    plt.axvline(mean - std, color='green', linestyle=':')

    plt.legend()
    plt.tight_layout()

    # Save the plot if path is provided
    if results_path:
        plt.savefig(f"{results_path}/posterior_distribution.png")
        plt.close()
    else:
        plt.show()
        plt.close()


def plot_single_prior(mean, std, n_samples=10000, figsize=(10, 6), results_path=None):
    """
       Plot the posterior distribution of a single weight from a Bayesian Neural Network.

       Args:
           mean (float): Mean value of the weight
           std (float): Standard deviation of the weight
           n_samples (int, optional): Number of samples to generate. Defaults to 10000.
           figsize (tuple, optional): Figure size (width, height). Defaults to (10, 6).
           save_path (str, optional): Path to save the plot. If None, plot is not saved.
       """
    # Ensure std is positive
    std = abs(std)
    # Generate samples from this distribution
    samples = np.random.normal(mean, std, n_samples)

    # Create the plot
    plt.figure(figsize=figsize)
    sns.set_style("whitegrid")

    # Plot the distribution
    sns.kdeplot(data=samples, fill=True)

    plt.title(f'Weight Posterior Distribution (μ={mean:.4f}, σ={std:.4f})')
    plt.xlabel('Weight Value')
    plt.ylabel('Density')

    # Add vertical lines
    plt.axvline(mean, color='red', linestyle='--', label='Mean')
    plt.axvline(mean + std, color='green', linestyle=':', label='±1 std')
    plt.axvline(mean - std, color='green', linestyle=':')

    plt.legend()
    plt.tight_layout()

    # Save the plot if path is provided
    if results_path:
        plt.savefig(f"{results_path}/prior_distribution.png")
        plt.close()
    else:
        plt.show()
        plt.close()


def plot_weight_distributions(weights_mean, weights_std, figsize=(10, 6), results_path=None):
    """
    Plot the distributions of weights means and standard deviations from a Bayesian Neural Network.

    Args:
        weights_mean (np.array): Array of weight means
        weights_std (np.array): Array of weight standard deviations
        figsize (tuple, optional): Figure size (width, height). Defaults to (10, 6).
        save_path (str, optional): Path to save the plot. If None, plot is not saved.
    """

    plt.figure(figsize=figsize)
    sns.set_style("whitegrid")
    sns.kdeplot(data=weights_mean, label='Weight means', fill=True)
    sns.kdeplot(data=weights_std, label='Weight stds', fill=True)
    plt.title('Weight Posterior Distributions')
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.legend()

    plt.tight_layout()

    # Save the plot if path is provided
    if results_path:
        plt.savefig(f"{results_path}/posterior_distributions_means_std.png")
        plt.close()
    else:
        plt.show()
        plt.close()


def plot_prior_posterior_distributions(weights_mean_prior, weights_std_prior,
                                       weights_mean_post, weights_std_post,
                                       figsize=(12, 8), n_samples=10000,
                                       results_path=None):
    """
    Plot the distributions of weights means and standard deviations from a Bayesian Neural Network
    with enhanced styling and clarity.

    Args:
        weights_mean_prior (float): Prior weight mean
        weights_std_prior (float): Prior weight standard deviation
        weights_mean_post (float): Posterior weight mean
        weights_std_post (float): Posterior weight standard deviation
        figsize (tuple): Figure size (width, height)
        n_samples (int): Number of samples for distribution
        results_path (str, optional): Path to save the plot
    """
    # Create figure with white background
    fig, ax = plt.subplots(figsize=figsize, dpi=100, facecolor='white')
    ax.set_facecolor('white')

    # Generate samples
    prior_std = abs(weights_std_prior)
    posterior_std = abs(weights_std_post)
    samples_prior = np.random.normal(weights_mean_prior, prior_std, n_samples)
    samples_posterior = np.random.normal(weights_mean_post, posterior_std, n_samples)

    # Set the style for seaborn plots
    sns.set_style("whitegrid", {
        'axes.grid': True,
        'grid.color': '.8',
        'grid.linestyle': '--',
        'axes.edgecolor': '.8',
        'axes.linewidth': 1
    })

    # Plot distributions with custom colors and styles
    sns.kdeplot(data=samples_prior,
                label='Prior Distribution',
                color='#2980b9',  # Darker blue
                fill=True,
                alpha=0.4,
                linewidth=2.5)

    sns.kdeplot(data=samples_posterior,
                label='Posterior Distribution',
                color='#c0392b',  # Darker red
                fill=True,
                alpha=0.4,
                linewidth=2.5)

    # Customize the plot
    # plt.title('Weight Prior-Posterior Distributions',
    #           fontsize=16,
    #           pad=20,
    #           fontweight='bold')

    plt.xlabel('Weight Value', fontsize=16, labelpad=10)
    plt.ylabel('Density', fontsize=16, labelpad=10)

    # Customize grid
    ax.grid(True, linestyle='--', alpha=0.5, color='gray')
    ax.set_axisbelow(True)

    # Customize legend
    legend = plt.legend(
                        fontsize=14,
                        loc='upper right',
                        frameon=True,
                        facecolor='white',
                        edgecolor='lightgray',
                        framealpha=1)
    legend.get_frame().set_linewidth(1.0)

    # Add statistical information with better formatting
    stats_text = (f'Prior: μ={weights_mean_prior:.3f}, σ={weights_std_prior:.3f}\n'
                  f'Posterior: μ={weights_mean_post:.3f}, σ={weights_std_post:.3f}')
    plt.text(0.02, 0.98, stats_text,
             transform=ax.transAxes,
             fontsize=14,
             verticalalignment='top',
             bbox=dict(facecolor='white',
                       alpha=0.9,
                       edgecolor='lightgray',
                       boxstyle='round,pad=0.5'))

    # Set axis limits with some padding
    x_min = min(samples_prior.min(), samples_posterior.min())
    x_max = max(samples_prior.max(), samples_posterior.max())
    padding = (x_max - x_min) * 0.1
    plt.xlim(x_min - padding, x_max + padding)

    # Customize spines
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color('black')

    # Customize ticks
    ax.tick_params(axis='both', which='major', labelsize=14)

    # Adjust layout
    plt.tight_layout()

    # Save or show the plot
    if results_path:
        plt.savefig(f"{results_path}/prior_posterior_distribution.png",
                    bbox_inches='tight',
                    dpi=300,
                    facecolor='white',
                    edgecolor='none')
        plt.close()
    else:
        plt.show()


#
# def plot_calibration_with_uncertainty(df, figsize=(12, 8), results_path=None):
#     """
#     Create a calibration plot with uncertainty visualization and error histogram.
#
#     Parameters:
#     -----------
#     df : pandas.DataFrame
#         DataFrame containing columns: 'actual', 'Pred_mean', 'Total_Unc'
#     figsize : tuple, optional
#         Figure size (width, height)
#
#     Returns:
#     --------
#     fig : matplotlib.figure.Figure
#         The complete figure object
#     """
#     # Create figure with two subplots
#     fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
#                                    gridspec_kw={'height_ratios': [3, 1]},
#                                    constrained_layout=True)
#
#     # Calculate density for coloring
#     xy = np.vstack([df['Actual'], df['Pred_mean']])
#     z = gaussian_kde(xy)(xy)
#
#     # Normalize density values to match color scale
#     z_normalized = (z - z.min()) / (z.max() - z.min()) * 1.8 + 0.4
#
#     # Main scatter plot
#     scatter = ax1.scatter(df['Actual'], df['Pred_mean'],
#                           c=z_normalized,
#                           cmap='OrRd',
#                           alpha=0.6,
#                           s=30)
#
#     # Add error bars (in light blue)
#     ax1.vlines(df['Actual'],
#                df['Pred_mean'] - df['Total_Unc'],
#                df['Pred_mean'] + df['Total_Unc'],
#                color='blue', alpha=0.1)
#
#     # Add perfect prediction line
#     min_val, max_val = 1.2, 2.0
#     ax1.plot([min_val, max_val], [min_val, max_val], 'r-', linewidth=1)
#
#     # Main plot styling
#     ax1.set_xlabel('Real capacity (Ah)', fontsize=20)
#     ax1.set_ylabel('Estimated capacity (Ah)', fontsize=20)
#     ax1.grid(True, linestyle='--', alpha=0.3)
#     ax1.set_xlim(min_val, max_val)
#     ax1.set_ylim(1.0, 2.2)
#     ax1.tick_params(labelsize=14)
#
#     # Add colorbar
#     cbar = plt.colorbar(scatter, ax=ax1)
#     cbar.set_label('Increasing Density', fontsize=20)
#
#     # Calculate percentage error
#     percentage_error = ((df['Pred_mean'] - df['Actual']) / df['Actual']) * 100
#
#     # Create error histogram
#     sns.histplot(data=percentage_error,
#                  bins=30,
#                  color='grey',
#                  ax=ax2)
#
#     ax2.set_xlabel('Percentage error (%)', fontsize=20)
#     ax2.set_ylabel('Count', fontsize=20)
#     ax2.set_xlim(-40, 60)
#     ax2.tick_params(labelsize=14)
#
#     # plt.tight_layout()
#
#     # Save the plot if path is provided
#     if results_path:
#         plt.savefig(f"{results_path}/calibration.png")
#         plt.close()
#     else:
#         plt.show()
#         plt.close()

def plot_calibration_with_uncertainty(df, figsize=(12, 8), results_path=None):
    """
    Create a calibration plot with uncertainty visualization and error histogram.

    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing columns: 'actual', 'Pred_mean', 'Total_Unc'
    figsize : tuple, optional
        Figure size (width, height)

    Returns:
    --------
    fig : matplotlib.figure.Figure
        The complete figure object
    """
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                   gridspec_kw={'height_ratios': [3, 1]},
                                   constrained_layout=True)

    # Calculate density for coloring
    xy = np.vstack([df['Actual'], df['Pred_mean']])
    z = gaussian_kde(xy)(xy)

    # Normalize density values to match color scale
    z_normalized = (z - z.min()) / (z.max() - z.min()) * 1.8 + 0.4

    # Main scatter plot
    scatter = ax1.scatter(df['Actual'], df['Pred_mean'],
                          c=z_normalized,
                          cmap='OrRd',
                          alpha=0.6,
                          s=30)

    # Add error bars (in light blue)
    ax1.vlines(df['Actual'],
               df['Pred_mean'] - df['Total_Unc'],
               df['Pred_mean'] + df['Total_Unc'],
               color='blue', alpha=0.1)

    # Add perfect prediction line
    min_val, max_val = 1.2, 2.0
    ax1.plot([min_val, max_val], [min_val, max_val], 'r-', linewidth=1)

    # Set axis line width for top plot
    for spine in ax1.spines.values():
        spine.set_linewidth(2)  # Adjust this value to change axis width
        spine.set_color('black')

    # Main plot styling
    ax1.set_xlabel('Real capacity (Ah)', fontsize=20)
    ax1.set_ylabel('Estimated capacity (Ah)', fontsize=20)
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.set_xlim(min_val, max_val)
    ax1.set_ylim(1.0, 2.2)
    ax1.tick_params(labelsize=14, width=2, colors='black')  # Added width parameter for tick marks

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label('Increasing Density', fontsize=20)
    cbar.ax.spines['left'].set_linewidth(2)  # Set colorbar border width
    cbar.ax.spines['left'].set_color('black')

    # Make colorbar ticks black
    cbar.ax.yaxis.set_tick_params(colors='black')
    cbar.ax.yaxis.label.set_color('black')

    # Calculate percentage error
    percentage_error = ((df['Pred_mean'] - df['Actual']) / df['Actual']) * 100

    # Create error histogram
    sns.histplot(data=percentage_error,
                 bins=30,
                 color='gray',
                 ax=ax2)


    # Set axis line width for bottom plot
    for spine in ax2.spines.values():
        spine.set_linewidth(2)  # Adjust this value to change axis width
        spine.set_color('black')  # Set axis color to black


    ax2.set_xlabel('Percentage error (%)', fontsize=20)
    ax2.set_ylabel('Count', fontsize=20)
    ax2.set_xlim(-40, 60)
    ax2.tick_params(labelsize=14, width=2, colors='black')  # Added width parameter for tick marks

    # Save the plot if path is provided
    if results_path:
        plt.savefig(f"{results_path}/calibration.png")
        plt.close()
    else:
        plt.show()
        plt.close()



def plot_residual_diagnostics(df, figsize=(12, 10), results_path=None):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)

    residuals = df['Pred_mean'] - df['Actual']

    # 1. Normal Probability Plot (Original version)
    stats.probplot(residuals, dist="norm", plot=ax1)
    ax1.set_xlabel("Theoretical quantiles", fontsize=14)
    ax1.set_ylabel("Residuals", fontsize=14)
    ax1.set_title("Normal Probability Plot", fontweight='bold', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.7)


    # 2. Residuals vs Fits
    # standardized_residuals = (residuals - np.mean(residuals)) / np.std(residuals)
    ax2.scatter(df["Pred_mean"], residuals, color='blue', alpha=0.6)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax2.set_xlabel("Fits", fontsize=14)
    ax2.set_ylabel("Residuals", fontsize=14)
    ax2.set_title("Residuals vs. Fits", fontweight='bold', fontsize=14)
    ax2.grid(True, linestyle='--', alpha=0.7)

    # # 3. Residuals Histogram
    # ax3.hist(residuals, bins=8, color='blue', alpha=0.7, edgecolor='black')
    # ax3.set_xlabel("Residuals", fontsize=14)
    # ax3.set_ylabel("Frequency", fontsize=14)
    # # sns.kdeplot(residuals, color="black", ax=ax3)
    # sns.kdeplot(residuals, color="black", ax=ax3, fill=True, bw_adjust=0.5)
    # ax3.set_title("Residuals Histogram", fontweight='bold', fontsize=14)

    # 3. Residuals Histogram with KDE plot
    ax3.hist(residuals, bins=8, color='blue', alpha=0.7, edgecolor='black')
    ax3.set_xlabel("Residuals", fontsize=14)
    ax3.set_ylabel("Frequency", fontsize=14)
    ax3.set_title("Residuals Histogram", fontweight='bold', fontsize=14)

    # Manually calculate KDE
    kde = gaussian_kde(residuals, bw_method=0.4)  # Adjust bandwidth as needed
    x_vals = np.linspace(min(residuals), max(residuals), 100)
    ax3.plot(x_vals, kde(x_vals) * len(residuals) * (x_vals[1] - x_vals[0]), color="black")
    # ax3.plot(x_vals, kde(x_vals) , color="black")

    # 4. Residuals vs Run Order
    run_order = np.arange(1, len(residuals) + 1)
    ax4.plot(run_order, residuals, 'b-', marker='o', markersize=4)
    ax4.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax4.set_xlabel("Run Order", fontsize=14)
    ax4.set_ylabel("Residuals", fontsize=14)
    ax4.set_title("Residuals vs. Run Order", fontweight='bold', fontsize=14)
    ax4.grid(True, linestyle='--', alpha=0.7)

    # Adjust layout
    plt.tight_layout()

    # Save or show the plot
    if results_path:
        plt.savefig(f"{results_path}/residual_analysis.png",
                    bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()





