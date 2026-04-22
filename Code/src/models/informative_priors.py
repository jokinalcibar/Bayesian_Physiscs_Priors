import matplotlib.pyplot as plt

from Code.src.Prior.priors import *
from Code.src.data.preprocess import *

tfd = tfp.distributions
tfpl = tfp.layers


class InformativePrior(tf.keras.Model):
    def __init__(self, X_train, params):
        super().__init__()
        self.input_shp = X_train.shape[1:]
        self.params = params
        self.history = None
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.elbo_tracker = tf.keras.metrics.Mean(name="elbo")
        self.phy_tracker = tf.keras.metrics.Mean(name='phy_loss')

        kl_divergence_fn = lambda q, p, _: tfd.kl_divergence(q, p) / X_train.shape[0]

        self.conv1d = tfpl.Convolution1DReparameterization(
            input_shape=self.input_shp,
            filters=params["filter_1D"],
            kernel_size=params["Kernel_size_1D"],
            activation=params["activation"],
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            bias_divergence_fn=kl_divergence_fn,
        )
        # self.conv1d = tf.keras.layers.Conv1D(
        #     input_shape=self.input_shp,
        #     filters=params["filter_1D"],
        #     kernel_size=params["Kernel_size_1D"],
        #     activation=params["activation"]
        # )

        self.global_avg = tf.keras.layers.GlobalAveragePooling1D()
        self.flatten = tf.keras.layers.Flatten()

        self.dense1 = tfpl.DenseReparameterization(
            units=params["FC_layer1"],  # Outputting mean and variance
            activation=params["activation"],
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.dense2 = tfpl.DenseReparameterization(
            units=2,
            activation=None,
            kernel_prior_fn=isotropic_gaussian_prior,
            kernel_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            kernel_divergence_fn=kl_divergence_fn,
            bias_prior_fn=isotropic_gaussian_prior,
            bias_posterior_fn=isotropic_posterior_fn(scale=1e-2),
            bias_divergence_fn=kl_divergence_fn,
        )

        self.distribution_lambda = tfpl.DistributionLambda(
            lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])
            ))

        self.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.params["learning_rate"]))

    def call(self, inputs, training=None, mask=None):
        x = self.conv1d(inputs)
        x = self.global_avg(x)
        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dense2(x)
        return self.distribution_lambda(x)

    def unpack_x_y_sample_weight(self, data):

        if isinstance(data, list):
            data = tuple(data)
        if not isinstance(data, tuple):
            return (data, None, None)
        elif len(data) == 1:
            return (data[0], None, None)
        elif len(data) == 2:
            return (data[0], data[1], None)
        elif len(data) == 3:
            return (data[0], data[1], data[2])
        else:
            error_msg = (
                "Data is expected to be in format `x`, `(x,)`, `(x, y)`, "
                "or `(x, y, sample_weight)`, found: {}"
            ).format(data)
            raise ValueError(error_msg)

    def train_step(self, data):
        x, y, sample_weight = self.unpack_x_y_sample_weight(data)

        # Run forward pass.
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(x, y, y_pred, sample_weight)

        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return self.compute_metrics(x, y, y_pred, sample_weight)

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):

        # KL Divergence
        kl_loss = sum(self.losses)

        # Compute φ (domain knowledge loss)
        capacity_mean = tf.squeeze(y_pred.mean())
        # tf.print("Capacity mean:", capacity_mean)
        cycles = tf.cast(x[:, 0, -1], tf.float32)
        # tf.print("cycles:", cycles)
        phi_loss = self.compute_monotonic_penalty(capacity_mean, cycles)

        # Total loss
        total_loss = phi_loss / (2 * self.params["tau"] ** 2) + kl_loss

        self.loss_tracker.update_state(total_loss)

        return total_loss

    @property
    def metrics(self):
        return [self.loss_tracker]

    @staticmethod
    def compute_monotonic_penalty(capacity_mean, cycles):
        """Compute monotonic degradation penalty"""
        capacity_pairs = tf.stack([capacity_mean[:-1], capacity_mean[1:]], axis=1)
        cycle_pairs = tf.stack([cycles[:-1], cycles[1:]], axis=1)

        capacity_diffs = capacity_pairs[:, 1] - capacity_pairs[:, 0]
        cycle_diffs = cycle_pairs[:, 1] - cycle_pairs[:, 0]

        valid_pairs = tf.greater(cycle_diffs, 0)
        # tf.print("valid_pairs:", valid_pairs)
        penalties = tf.where(valid_pairs,
                             tf.nn.relu(capacity_diffs),
                             tf.zeros_like(capacity_diffs))
        # tf.print("Individual penalties:", penalties)

        return tf.reduce_mean(penalties)

    def train_informative_priors(self, X_train, Y_train):
        print('** Fiting models for {} epochs **'.format(self.params["epochs"]))
        self.history = self.fit(
            X_train,
            Y_train,
            batch_size=self.params["batch_size"],
            epochs=self.params["epochs_prior"],
            # callbacks=callbacks,
            validation_split=0.2,
            shuffle='batch',
            verbose=True)

        return self.history.history

    def get_all_posteriors(self):
        """Get all layer posteriors after training using layer iteration"""
        posteriors = {}

        for layer in self.layers:
            if isinstance(layer, (tfpl.DenseReparameterization,
                                  tfpl.Convolution1DReparameterization)):
                layer_name = layer.name
                posteriors[f'{layer_name}_kernel'] = layer.kernel_posterior
                posteriors[f'{layer_name}_bias'] = layer.bias_posterior

        return posteriors
#
#
# # %%
# data_padded = pd.read_csv(
#     "/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/PhD Documents/50 - Projects/57 - Journal_2024/Code/data/processed/processed_rw_real_dataset_10_Cycle.xlsx")
#
# features = ["current", "voltage", "temperature", "cycle"]
# target = "capacity"
# train_battery_ids = ["RW13", 'RW14', 'RW15', "RW16", "RW17", 'RW18', "RW19", "RW20"]
# test_battery_id = ["RW13"]
#
# rw18_mask = (data_padded["id"] == 'RW18')
# data_padded = data_padded[~(rw18_mask & (data_padded['cycle'] < 130))]
#
# # Filter data for training and testing sets
# train_df = data_padded[data_padded['id'].isin(train_battery_ids)]
# train_df.reset_index(inplace=True, drop=True)
# test_df = data_padded[data_padded['id'].isin(test_battery_id)]
# test_df.reset_index(inplace=True, drop=True)
#
# # Select features, split and reshape
# X_train, y_train = reshape_data(train_df, ['id', 'cycle'], features, target)
# X_test, y_test = reshape_data(test_df, ['id', 'cycle'], features, target)
#
# # Normalize values
# X_train, X_test = normalize_data(X_train, X_test)
# # y_train, y_test = normalize_y_data(y_train, y_test)
#
#
# # Params
# params = {"filter_1D": 8, "filter_2D": 8, "filter_3D": 16,
#           "Kernel_size_1D": 1, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
#           "padding": "same", "Initializer": "GlorotUniform",
#           "Dropout_1D": 0.1, "Dropout_2D": 0.1, "Dropout_3D": 0,
#           "FC_layer1": 16, "FC_layer2": 8, "epochs_prior": 20, "epochs": 500, "batch_size": 8, "optimizer": "Adam",
#           "activation": "relu", "learning_rate": 0.01, "betas": (0.8, 0.99), "weight_decay": 1e-6,
#           "loss": "gaussian_nll", "mc_inference": 100, "lambda_elbo": 1.0, "lambda_phy": 5.0, "tau": 1
#           }
#
# # Create model
# pred_model = InformativePrior(X_train, params)
#
# history = pred_model.train_informative_priors(X_train=X_train, Y_train=y_train)
#
# informative_priors = pred_model.get_all_posteriors()
#
#
# for layer_name, posterior in informative_priors.items():
#     print(posterior)
#
# conv_kernel_prior = list(informative_priors.items())[0][1]
# conv_bias_prior = list(informative_priors.items())[1][1]
# dense1_kernel_prior = list(informative_priors.items())[2][1]
# dense1_bias_prior = list(informative_priors.items())[3][1]
# dense2_kernel_prior = list(informative_priors.items())[4][1]
# dense2_bias_prior = list(informative_priors.items())[5][1]
#
#
#
# # %% Get posterior distributions and plot
# #################################Prior#############################
# # Prior For conv1d layer
# conv_kernel_prior = pred_model.conv1d.kernel_prior
# conv_bias_prior = pred_model.conv1d.bias_prior
#
# # Prior For dense1 layer
# dense1_kernel_prior = pred_model.dense1.kernel_prior
# dense1_bias_prior = pred_model.dense1.bias_prior
#
# # Prior For dense2 layer
# dense2_kernel_prior = pred_model.dense2.kernel_prior
# dense2_bias_prior = pred_model.dense2.bias_prior
#
# #################################Posterior#########################
# # Posterior For conv1d layer
# conv_kernel_posterior = pred_model.conv1d.kernel_posterior
# conv_bias_posterior = pred_model.conv1d.bias_posterior
#
# # Posterior For dense1 layer
# dense1_kernel_posterior = pred_model.dense1.kernel_posterior
# dense1_bias_posterior = pred_model.dense1.bias_posterior
#
# # Posterior For dense2 layer
# dense2_kernel_posterior = pred_model.dense2.kernel_posterior
# dense2_bias_posterior = pred_model.dense2.bias_posterior
#
# ####### Plot prior #######
#
# specific_weight_prior = pred_model.conv1d.kernel_prior
# specific_mean_1 = specific_weight_prior.mean().numpy().flatten()[0]  # flatten to 1D
# specific_std_1 = specific_weight_prior.stddev().numpy().flatten()[0]
#
# samples = specific_weight_prior.sample(1000).numpy().flatten()
#
# plt.figure(figsize=(8, 6))
# plt.hist(samples, bins=50, density=True)
# plt.axvline(specific_mean_1, color='r', linestyle='--', label='Mean')
# plt.fill_between([specific_mean_1 - specific_std_1, specific_mean_1 + specific_std_1],
#                  plt.ylim()[0], plt.ylim()[1],
#                  alpha=0.2, color='r', label='±1 std')
# plt.title('Prior Distribution of Weight 1')
# plt.xlabel('Weight Value')
# plt.ylabel('Density')
# plt.legend()
# plt.show()
#
# ####### Plot posterior #######
#
# specific_weight_posterior = pred_model.conv1d.kernel_posterior
# specific_mean_1 = specific_weight_posterior.mean().numpy().flatten()[0]  # flatten to 1D
# specific_std_1 = specific_weight_posterior.stddev().numpy().flatten()[0]
#
# samples = specific_weight_posterior.sample(1000).numpy().flatten()
#
# plt.figure(figsize=(8, 6))
# plt.hist(samples, bins=50, density=True)
# plt.axvline(specific_mean_1, color='r', linestyle='--', label='Mean')
# plt.fill_between([specific_mean_1 - specific_std_1, specific_mean_1 + specific_std_1],
#                  plt.ylim()[0], plt.ylim()[1],
#                  alpha=0.2, color='r', label='±1 std')
# plt.title('Posterior Distribution of Weight 1')
# plt.xlabel('Weight Value')
# plt.ylabel('Density')
# plt.legend()
# plt.show()
#
#
# def make_informative_prior_fn(trained_posterior):
#     def prior_fn(dtype, shape, name, trainable, add_variable_fn):
#         return trained_posterior
#
#     return prior_fn
#
#
# make_informative_prior_fn(conv_kernel_posterior)
