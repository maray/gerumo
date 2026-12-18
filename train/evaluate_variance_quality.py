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
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.use('Agg')

os.environ['XLA_FLAGS'] = '--xla_gpu_cuda_data_dir=/usr/lib/cuda'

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

    if output_folder == None:
        output_folder = config["output_folder"]
    os.makedirs(output_folder, exist_ok=True)

    assembler_variance_results = pd.DataFrame()
    targets = config["targets"]
    n_targets = len(config["targets"])
    name = config["model_name"]
    telescopes = assembler.models.keys()

    results = {}
    
    for telescope in telescopes:
        _dataset = load_dataset_from_assembler_configuration(assembler_config, telescopes=[telescope])
        (telescope_dataset_generator, telescope_dataset) = _dataset
        print(f"Dataset {telescope}")
        describe_dataset(telescope_dataset)

        variance_results = assembler.evaluate_variance(telescope_dataset_generator, telescope)
        (var_analysis, z_results) = variance_results
        results[telescope] = z_results
        assembler_variance_results = pd.concat([assembler_variance_results, var_analysis],axis=1)

    keys = pd.DataFrame()
    keys["keys"] = {
        "target": "target",
        "telescope" : "telescope",
        "model": "model constructor",
        "rmse": "rmse",
        "z_mean": "z mean",
        "z_std": "z std",
        "cov68": "cov68",
        "cov95": "cov95",
        "mean_sigma":
        "sigma mean",
        "ece": "ece",
        "nll": "nll",
        "crps": "crps",
    }
    dataframe_for_print = pd.concat([keys, assembler_variance_results], axis=1)
    print(dataframe_for_print.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    dataframe_for_print.to_csv(join(output_folder, f"variance evaluation results for {name} assembler.csv"), index=False)

    #Predicted sigma v/s observed error plot

    fig, axs = plt.subplots(n_targets, squeeze=False,
                            figsize=(7, n_targets*6.5))
    plt.suptitle(f"Predicted standard deviation v/s observed RMSE for\n{name} {telescope}")
    if len(config["targets"]) > 1:
        target_unit = "[rad]"
        target_unit_2 = "[rad\u00b2]"
    else:
        target_unit = "[log10energy(TeV)]"
        target_unit_2 = "[log10energy(TeV)\u00b2]"

    for c, target in enumerate(targets):
        ax = axs[c,0]
        low, high = np.inf, 0.0
        for telescope , z_results in results.items():
            curve = z_results.get(target)
            pairs = np.asarray(curve["pairs"])
            ax.plot(pairs[:, 0], pairs[:, 1], "o-", label=telescope)
            low, high = min(low, np.nanmin(pairs)), max(high, np.nanmax(pairs))
        if np.isfinite(low) and high > 0:
            ax.plot([low, high], [low, high], "k--", label="ideal")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"Predicted standard deviation {target_unit}")
        ax.set_ylabel(f"Observed RMSE {target_unit}")
        ax.set_title(target)
        ax.legend()
    plt.savefig(join(output_folder, f"sigma vs error {name}.png"))
    plt.close()

    #z score plot

    bins = np.linspace(-5, 5, 51)
    bin_width = bins[1] - bins[0]
    grid = np.linspace(-5, 5, 400)
    fig, axs = plt.subplots(n_targets, squeeze=False,
                            figsize=(7, n_targets*6))
    plt.suptitle(f"Standardized residuals (y - mu) / sigma for {name}")

    for c, target in enumerate(targets):
        ax = axs[c,0]
        for telescope, z_results in results.items():
            curve = z_results.get(target)
            z = np.asarray(curve["z"])
            z_in = z[np.abs(z) <= 5]
            ax.hist(z_in, bins=bins, weights=np.full(len(z_in), 1.0 / (len(z) * bin_width)),
                    histtype="step",label="{0} (mean={1:.2f}, std={1:.2f})".format(telescope, assembler_variance_results[(telescope, target)]["z_mean"],
                                                                                    assembler_variance_results[(telescope, target)]["z_std"]))
        ax.plot(grid, norm.pdf(grid), "k--", label="N(0, 1)")
        ax.set_xlabel("z = (true - predicted) / sigma")
        ax.set_ylabel("Density")
        ax.set_title(target)
        ax.legend()
    plt.savefig(join(output_folder, f"z-score histograms {name}.png"))
    plt.close()

    #Variance quality metrics

    metrics = [("z_std", 1.0, "z standard deviation (ideal: 1)"),
               ("cov68", 0.68, "coverage of +-1 sigma (ideal: 0.68)"),
               ("ece", None, "ECE (lower is better)"),
               ("crps", None, "CRPS (lower is better)")]
    fig, axs = plt.subplots(len(metrics), n_targets, squeeze=False,
                            figsize=(n_targets*7, len(metrics)*4))
    plt.suptitle(f"Variance quality metrics for {name}")
    width = 0.8 / len(telescopes)
    x = np.arange(len(results))
    bar_colors = ['tab:red', 'tab:blue']
    for r, (metric, reference, label) in enumerate(metrics):
        for c_, target in enumerate(targets):
            ax = axs[r, c_]
            values = [assembler_variance_results[(s, target)][metric] for s in telescopes]
            ax.bar(list(telescopes), values, width, label=list(telescopes), color=bar_colors[0:len(telescopes)])
            if reference is not None:
                ax.axhline(reference, color="k", linestyle="--")
            #ax.set_xticks(x, telescopes, rotation=20)
            ax.set_ylabel(label)
            ax.set_title(target)
            if r == 0 and c_ == 0:
                ax.legend()
    plt.savefig(join(output_folder, f"variance metrics {name}.png"))
    plt.close()