import sys
#FIX: this. re structuring the project
sys.path.insert(1, '..')

from gerumo import *
import argparse
import os
from os.path import join
import numpy as np
from scipy.stats import norm
import pandas as pd
from tensorflow.keras.models import load_model, Model
import tensorflow_probability as tfp
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.use('Agg')

os.environ['XLA_FLAGS'] = '--xla_gpu_cuda_data_dir=/usr/lib/cuda'

def variance_report(y, mu, var, n_bins=10):
    y, mu, var = map(np.asarray, (y, mu, var))
    sigma = np.sqrt(var)
    z = (y - mu) / sigma
    edges = np.linspace(0, 1, n_bins + 1)
    p_hat = np.histogram(norm.cdf(z), bins=edges)[0] / len(z)
    return {
        "rmse": np.sqrt(np.mean((y - mu) ** 2)),
        "z_mean": z.mean(), "z_std": z.std(),
        "cov68": np.mean(np.abs(z) < 1), "cov95": np.mean(np.abs(z) < 1.96),
        "mean_sigma": sigma.mean(),
        "ece": np.sum((p_hat - np.diff(edges)) ** 2),
        "nll": np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * z ** 2),
        "crps": np.mean(sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))),
    }

def sigma_vs_error(y, mu, var, n_bins=10):
    """Pares (sigma predicho, RMSE real) por bin de sigma. Ideal: sobre la diagonal."""
    y, mu, var = map(np.asarray, (y, mu, var))
    idx = np.digitize(var, np.quantile(var, np.linspace(0, 1, n_bins + 1))[1:-1])
    return [(np.sqrt(var[idx == b].mean()), np.sqrt(np.mean((y - mu)[idx == b] ** 2)))
            for b in range(n_bins)]


ANGULAR_TARGETS = ("az",)   # residuals of these targets are wrapped to (-pi, pi]
MIN_EVENTS = 50             # minimum number of events needed to evaluate a variance estimate
COMMON_EVENTS = True        # evaluate every variance source on the same events (valid for all of them)

def corrected_truth(y, mu, target):
    """y' = mu + residual, with the residual wrapped for angular targets, so that variance_report(y', mu, var)
    sees the real angular error (az is periodic)."""
    y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    if target in ANGULAR_TARGETS:
        return mu + (y - mu + np.pi) % (2 * np.pi) - np.pi
    return y


def telescope_variances(frame, stereo, target, t_index, telescopes, n_obs, active):
    """Candidate variances of the estimate of each telescope type, {source: array (n_events, n_telescopes)}.
        stereo     : spread between observations (latent covariance), as returned by the assembler
        stereo/N   : the same divided by the number of observations (variance of the mean)
        aleatoric  : from the sigma head (needs the aleatoric_variance_* columns of evaluate)
        aleatoric+stereo
    """
    stereo_v = np.asarray(stereo, dtype=float)[:, :, t_index]
    sources = {
        "stereo": stereo_v,
        "stereo/N": np.where(active, stereo_v / np.where(active, n_obs, 1), 0.0),
    }
    columns = [f"aleatoric_variance_{telescope}_{target}" for telescope in telescopes]
    if all(column in frame.columns for column in columns):
        aleatoric_v = np.column_stack([frame[column].to_numpy(dtype=float) for column in columns])
        sources["aleatoric"] = aleatoric_v
        sources["aleatoric+stereo"] = aleatoric_v + stereo_v
    else:
        print(f"WARNING: no aleatoric_variance_* columns for target {target}, only stereoscopic sources are evaluated")
    return sources


def combine_inverse_variance(var_t, active):
    """Variance of the inverse-variance weighted mean of independent estimates: 1 / sum(1 / v_t)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(active, 1.0 / var_t, 0.0)
        return 1.0 / precision.sum(axis=1)


def combine_intensity(var_t, active, intensity):
    """Variance of the intensity weighted mean of independent estimates: sum(w_t^2 v_t), w_t = I_t / sum(I)."""
    intensity = np.where(active, np.asarray(intensity, dtype=float), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = intensity / intensity.sum(axis=1, keepdims=True)
        return np.where(active, w ** 2 * var_t, 0.0).sum(axis=1)



if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate models.")
    ap.add_argument("-a", "--assembler", type=str, default=None, 
                    help="Assembler configuration file with variance ponderation.")
    ap.add_argument("-o", "--output", type=str, default=None, 
                        help="output folder")
    
    args = vars(ap.parse_args())
    assembler_config = args["assembler"]
    if assembler_config == None:
        raise ValueError("Missing assembler config path.")
    output_folder = args["output"]

    # Load configuration and models
    config, assembler = load_assembler_from_configuration(
        assembler_config, assemblers=ASSEMBLERS
    )

    target_mode = config["target_mode"]
    assembler_constructor = ASSEMBLERS[config["assembler_constructor"]]
    target_mode_config = get_target_mode_config(config, target_mode)
    point_estimation_mode = config.get("point_estimation_mode", "expected_value")
    telescopes = {t:m for t,m in config["telescopes"].items() if m is not None}

    if config["assembler_mode"] == "variance_weighting":
        assembler_var = assembler
        assembler_int = assembler_constructor(
                    targets=config["targets"], 
                    assembler_mode="intensity_weighting",
                    target_shapes=target_mode_config["target_shapes"],
                    target_domains=target_mode_config["target_domains"],
                    target_resolutions=target_mode_config["target_resolutions"],
                    point_estimation_mode=point_estimation_mode
            )
        for telescope, experiment_or_model_path in telescopes.items():
            assembler_int.load_model(telescope, experiment_or_model_path)
    elif config["assembler_mode"] == "intensity_weighting":
        assembler_int = assembler
        assembler_var = assembler_int = assembler_constructor(
                    targets=config["targets"], 
                    assembler_mode="variance_weighting",
                    target_shapes=target_mode_config["target_shapes"],
                    target_domains=target_mode_config["target_domains"],
                    target_resolutions=target_mode_config["target_resolutions"],
                    point_estimation_mode=point_estimation_mode
            )
        for telescope, experiment_or_model_path in telescopes.items():
            assembler_var.load_model(telescope, experiment_or_model_path)
    else:
        raise ValueError("Invalid assembler mode. Only intensity_weighting and variance_weighting are implemented.")

    if output_folder == None:
        output_folder = config["output_folder"]
    
    # Load configuration dataset
    test_ = load_dataset_from_assembler_configuration(
        assembler_config
    )
    (test_generator, test_dataset) = test_
    


    target_mode_config = get_target_mode_config(config)
    print("Test dataset")
    describe_dataset(test_dataset)

    assembler_evaluation_var = assembler_var.evaluate(test_generator, return_predictions=True)
    results_var = assembler_evaluation_var[0]
    predictions_var = assembler_evaluation_var[1]
    variances_var = np.asarray(assembler_evaluation_var[2])
    intensity_var = assembler_evaluation_var[3]

    assembler_evaluation_int = assembler_int.evaluate(test_generator, return_predictions=True)
    results_int = assembler_evaluation_int[0]
    predictions_int = assembler_evaluation_int[1]
    variances_int = np.asarray(assembler_evaluation_int[2])
    intensity_int = assembler_evaluation_int[3]

    if config["assembler_constructor"] == "cnn_det_heteroscedastic":
        variances_var = variances_var[0]
        variances_int = variances_int[0]

    if not results_int["event_id"].equals(results_var["event_id"]):
        raise ValueError("Error maintaining dataset cohesion")

    number_of_activated_telescopes = results_var["number_of_observations"].to_numpy()
    number_of_activated_telescopes = np.array([np.array(x_i) for x_i in number_of_activated_telescopes])
    if len(config["targets"]) > 1:
        target_unit = "[rad]"
        target_unit_2 = "[rad\u00b2]"
    else:
        target_unit = "[log10energy(TeV)]"
        target_unit_2 = "[log10energy(TeV)\u00b2]"

    results_intensity = pd.DataFrame()
    results_variance = pd.DataFrame()
    #results_average = pd.DataFrame()
    for t_index, target in enumerate(config["targets"]):
        results_prediction_intensity = None
        results_prediction_variance = None
        #results_prediction_average = None
        total_intensity = None
        added_inverted_variance = None
        total_activated_telescopes = None
        for tel_index, telescope in enumerate(assembler.telescopes):
            weighted_prediction_intensity = (results_int[f"pred_{telescope}_{target}"] * intensity_int[:, tel_index])
            weighted_prediction_variance = (results_var[f"pred_{telescope}_{target}"] * 1 / variances_var[:,tel_index,t_index])
            #average_prediction = (results[f"pred_{telescope}_{target}"] * number_of_activated_telescopes[:,tel_index])
            if results_prediction_intensity is None:
                results_prediction_intensity = weighted_prediction_intensity
                results_prediction_variance = weighted_prediction_variance
                #results_prediction_average = average_prediction
                total_intensity = intensity_int[:,tel_index].copy()
                added_inverted_variance = 1 / variances_var[:,tel_index,t_index]
                total_activated_telescopes = number_of_activated_telescopes[:,tel_index].copy()
            else:
                results_prediction_intensity += weighted_prediction_intensity
                results_prediction_variance += weighted_prediction_variance
                #results_prediction_average += average_prediction
                total_intensity += intensity_int[:,tel_index]
                added_inverted_variance += 1 / variances_var[:,tel_index,t_index]
                total_activated_telescopes += number_of_activated_telescopes[:,tel_index]
        results_intensity[f"prediction_{target}"] = results_prediction_intensity / total_intensity
        results_variance[f"prediction_{target}"] = results_prediction_variance / added_inverted_variance
        #results_average[f"prediction_{target}"] = results_prediction_average / total_activated_telescopes

    error_intensity = []
    error_variance = []
    #error_average = []
    
    for i, target in enumerate(config["targets"]):
        error_intensity.append(np.abs(results_intensity[f"prediction_{target}"] - results_var[f"true_{target}"]))
        error_variance.append(np.abs(results_variance[f"prediction_{target}"] - results_var[f"true_{target}"]))
        #error_average.append(np.abs(results_average[f"prediction_{target}"] - results_var[f"true_{target}"]))

    MSE_intensity = []
    MSE_variance = []
    #MSE_average = []

    for i, target in enumerate(config["targets"]):

        MSE_intensity.append(sum(error_intensity[i]**2)/len(error_intensity[i]))
        MSE_variance.append(sum(error_variance[i]**2)/len(error_variance[i]))
        #MSE_average.append(sum(error_average[i]**2)/len(error_average[i]))


    n_targets = len(config["targets"])
    # Create Figure and axis
    name = config["model_name"]
    os.makedirs(output_folder,exist_ok=True)

#Error comparison plot

    fig, axs = plt.subplots(1, n_targets, figsize=(n_targets*8.5 ,8))
    plt.suptitle(f"Error for {name} whith Variance and Intensity Ponderation")

    for i, target in enumerate(config["targets"]):
        if n_targets > 1:
            sub = axs[i]
        else:
            sub = axs

        x = error_intensity[i]
        y = error_variance[i]

        max_value_x = np.max(x)
        max_value_y = np.max(y)
        max_value = np.max([max_value_x, max_value_y])

        proportion = y > x
        proportion = proportion.sum()
        proportion = proportion / len(x)

        sub.scatter(x = x, y = y)
        sub.set_title("Error for {0} with Proportion of {1:%} Higher Variance than Intensity Error".format(target,proportion))
        sub.set_xlabel(f"Intensity ponderation error {target_unit}")
        sub.set_ylabel(f"Variance ponderation error {target_unit}")
        sub.plot([0, max_value], [0, max_value], "--")

    plt.savefig(join(output_folder, f"error comparisson {name}.png"))
    plt.close()

#Bar plot with MSE

    bars = []
    bars += [("MSE intensity", MSE_intensity), ("MSE variance", MSE_variance)]
    width = 0.2
    x = np.arange(n_targets)
    fig, axs = plt.subplots(layout="constrained")
    axs.set_title(f"Mean Square Error for {name}")
    for k, (label, values) in enumerate(bars):
        axs.bar(x + (k - (len(bars) - 1) / 2) * width, values, width, label=label)

    axs.set_ylabel(f"Mean square error {target_unit_2}")
    axs.set_xticks(x,config["targets"])
    axs.set_xlabel("Targets")
    axs.legend()
    plt.savefig(join(output_folder, f"MSE comparisson {name}.png"))
    plt.close()

#Predicted v/s true values plot

    panels = []
    #if has_average:
    #    panels.append(("average", results_average, MSE_average, "Averaged"))
    panels.append(("intensity", results_intensity, MSE_intensity, "Weighted by Intensity"))
    panels.append(("variance", results_variance, MSE_variance, "Weighted by Variance"))
    
    fig, axs = plt.subplots(len(panels), n_targets, figsize=(n_targets*8.5, 8*len(panels)), squeeze=False)
    plt.suptitle(f"Predicted values comparison for each assembly method for {name}")

    for i, target in enumerate(config["targets"]):
        true_targets = results_var[f"true_{target}"]
        min_val = np.min(true_targets)
        max_val = np.max(true_targets)
        
        for row, (label, frame, mse, title) in enumerate(panels):
            sub = axs[row, i]
            sub.scatter(true_targets, frame[f"prediction_{target}"])
            sub.plot([min_val, max_val], [min_val, max_val], "--")
            sub.set_xlabel(f"True {target} values {target_unit}")
            sub.set_ylabel(f"Predicted {label} assembly {target} values {target_unit}")
            sub.set_title("Predicted Values {0} v/s True Targets with {1:.4e} MSE".format(title, mse[i]))

    plt.savefig(join(output_folder, f"predicted values comparisson {name}.png"))
    plt.close()

    if config["assembler_constructor"] == "cnn_det_heteroscedastic":
        print("\nVariance quality evaluation")
        targets = config["targets"]
        telescopes = assembler.telescopes
        active = number_of_activated_telescopes > 0              # (events, telescopes)
        methods = {
            "variance weighting": {"frame": results_var, "stereo": variances_var,
                                   "intensity": None, "predictions": results_variance},
            "intensity weighting": {"frame": results_int, "stereo": variances_int,
                                    "intensity": np.asarray(intensity_int, dtype=float), "predictions": results_intensity},
        }
    
        # ---- metrics: one row per (target, assembly method, variance source)
        rows = []
        curves = {}
        for t_index, target in enumerate(targets):
            y_true = results_var[f"true_{target}"].to_numpy(dtype=float)
            for method, m in methods.items():
                mu = m["predictions"][f"prediction_{target}"].to_numpy(dtype=float)
                y_eff = corrected_truth(y_true, mu, target)
                sources = telescope_variances(m["frame"], m["stereo"], target, t_index, telescopes,
                                              number_of_activated_telescopes, active)
                estimates = {}
                for source, var_t in sources.items():
                    if method == "variance weighting":
                        estimates[source] = combine_inverse_variance(var_t, active)
                    else:
                        estimates[source] = combine_intensity(var_t, active, m["intensity"])
    
                base = np.isfinite(mu) & np.isfinite(y_eff)
                valid_by_source = {s: base & np.isfinite(v) & (v > 0) for s, v in estimates.items()}
                common = np.logical_and.reduce(list(valid_by_source.values()))
                for source, var in estimates.items():
                    valid = common if COMMON_EVENTS else valid_by_source[source]
                    if valid.sum() < MIN_EVENTS:
                        print(f"  skipped {target} / {method} / {source}: only {valid.sum()} valid events")
                        continue
                    report = variance_report(y_eff[valid], mu[valid], var[valid])
                    rows.append({"target": target, "method": method, "source": source,
                                 "n_events": int(valid.sum()), "n_valid_source": int(valid_by_source[source].sum()),
                                 "n_total": len(mu), **report})
                    curves[(target, method, source)] = {
                        "z": (y_eff[valid] - mu[valid]) / np.sqrt(var[valid]),
                        "pairs": np.array(sigma_vs_error(y_eff[valid], mu[valid], var[valid])),
                    }
    
        if len(rows) == 0:
            print("No variance estimate could be evaluated (not enough valid events).")
        else:
            quality = pd.DataFrame(rows)
            quality.to_csv(join(output_folder, f"variance quality {name}.csv"), index=False)
            print(quality.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    
            method_names = list(methods)
            source_names = list(dict.fromkeys(quality["source"]))
            colors = {s: f"C{i}" for i, s in enumerate(source_names)}
    
    #Predicted sigma v/s observed error plot (calibration by sigma bins)
    
            fig, axs = plt.subplots(len(method_names), n_targets, squeeze=False,
                                    figsize=(n_targets*7, len(method_names)*6.5))
            plt.suptitle(f"Predicted standard deviation v/s observed RMSE for {name}")
            for r, method in enumerate(method_names):
                for c_, target in enumerate(targets):
                    ax = axs[r, c_]
                    low, high = np.inf, 0.0
                    for source in source_names:
                        curve = curves.get((target, method, source))
                        if curve is None:
                            continue
                        pairs = curve["pairs"]
                        ax.plot(pairs[:, 0], pairs[:, 1], "o-", color=colors[source], label=source)
                        low, high = min(low, np.nanmin(pairs)), max(high, np.nanmax(pairs))
                    if np.isfinite(low) and high > 0:
                        ax.plot([low, high], [low, high], "k--", label="ideal")
                    ax.set_xscale("log")
                    ax.set_yscale("log")
                    ax.set_xlabel(f"Predicted standard deviation {target_unit}")
                    ax.set_ylabel(f"Observed RMSE {target_unit}")
                    ax.set_title(f"{target} - {method}")
                    ax.legend()
            plt.savefig(join(output_folder, f"sigma vs error {name}.png"))
            plt.close()
    
    #Standardized residuals (z-score) histograms plot
    
            bins = np.linspace(-5, 5, 51)
            bin_width = bins[1] - bins[0]
            grid = np.linspace(-5, 5, 400)
            fig, axs = plt.subplots(len(method_names), n_targets, squeeze=False,
                                    figsize=(n_targets*7, len(method_names)*6))
            plt.suptitle(f"Standardized residuals (y - mu) / sigma for {name}")
            for r, method in enumerate(method_names):
                for c_, target in enumerate(targets):
                    ax = axs[r, c_]
                    for source in source_names:
                        curve = curves.get((target, method, source))
                        if curve is None:
                            continue
                        z = curve["z"]
                        z_in = z[np.abs(z) <= 5]
                        ax.hist(z_in, bins=bins, weights=np.full(len(z_in), 1.0 / (len(z) * bin_width)),
                                histtype="step", color=colors[source],
                                label="{0} (std={1:.2f})".format(source, z.std()))
                    ax.plot(grid, norm.pdf(grid), "k--", label="N(0, 1)")
                    ax.set_xlabel("z = (true - predicted) / sigma")
                    ax.set_ylabel("Density")
                    ax.set_title(f"{target} - {method}")
                    ax.legend()
            plt.savefig(join(output_folder, f"z-score histograms {name}.png"))
            plt.close()
    
    #Variance quality metrics plot
    
            metrics = [("z_std", 1.0, "z standard deviation (ideal: 1)"),
                       ("cov68", 0.68, "coverage of +-1 sigma (ideal: 0.68)"),
                       ("ece", None, "ECE (lower is better)"),
                       ("crps", None, "CRPS (lower is better)")]
            fig, axs = plt.subplots(len(metrics), n_targets, squeeze=False,
                                    figsize=(n_targets*7, len(metrics)*4))
            plt.suptitle(f"Variance quality metrics for {name}")
            width = 0.8 / len(method_names)
            x = np.arange(len(source_names))
            for r, (metric, reference, label) in enumerate(metrics):
                for c_, target in enumerate(targets):
                    ax = axs[r, c_]
                    for k, method in enumerate(method_names):
                        sub = quality[(quality["target"] == target) & (quality["method"] == method)].set_index("source")
                        values = [sub[metric].get(s, np.nan) for s in source_names]
                        ax.bar(x + (k - (len(method_names) - 1) / 2) * width, values, width, label=method)
                    if reference is not None:
                        ax.axhline(reference, color="k", linestyle="--")
                    ax.set_xticks(x, source_names, rotation=20)
                    ax.set_ylabel(label)
                    ax.set_title(target)
                    if r == 0 and c_ == 0:
                        ax.legend()
            plt.savefig(join(output_folder, f"variance metrics {name}.png"))
            plt.close()
