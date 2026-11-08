from matplotlib import pyplot as plt
import numpy as np


class Generator:
    def __init__(self, device, cfg):
        self.device = device
        self.cfg = cfg

    def compute_ece(self, probs, labels, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bins[:-1]
        bin_uppers = bins[1:]

        ece = 0.0
        accuracies = []
        confidences = []

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probs >= bin_lower) & (probs < bin_upper)
            prop_in_bin = in_bin.float().mean().item()

            if prop_in_bin > 0:
                accuracy_in_bin = labels[in_bin].float().mean().item()
                avg_confidence_in_bin = probs[in_bin].mean().item()

                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                accuracies.append(accuracy_in_bin)
                confidences.append(avg_confidence_in_bin)
            else:
                accuracies.append(0)
                confidences.append(0)

        return ece, accuracies, confidences, bins

    def plot_ece_histogram(self, accs, probs, bins, fpath=None, is_log_local=False):
        fig_path = fpath if fpath is not None else self.cfg.exp_folder / "visualization" / "calibration"
        fig_path.mkdir(parents=True, exist_ok=True)

        bin_centers = 0.5 * (bins[:-1] + bins[1:])

        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        plt.bar(
            bin_centers,
            accs,
            width=0.1,
            edgecolor="black",
            alpha=0.7,
            label="Accuracy",
        )
        plt.plot(
            bin_centers,
            probs,
            marker="o",
            linestyle="-",
            color="red",
            label="Confidence",
        )

        plt.xlabel("Confidence")
        plt.ylabel("Accuracy")
        plt.grid(True)

        plt.tight_layout()
        ax.set_aspect("equal")
        if is_log_local:
            plt.savefig(
                fpath / "ece_histogram.png",
                dpi=300,
            )
            plt.close(fig)
        else:
            return fig
