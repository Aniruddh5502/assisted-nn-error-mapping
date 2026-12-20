"""
GP error-surrogate training.

One GP head per target error (6 independent GPs) fitted jointly in a single
batched exact-GP model (gpytorch), with an RBF kernel (ARD) + linear mean.
This mirrors the assisted_nn ErrorMapper setup so the head-to-head is fair:
- train data   : assisted_nn error_mapper_training.csv (569 rows)
- val data     : assisted_nn error_mapper_val.csv (190 rows, used for
                 model selection like assisted_nn's best-val checkpointing)
- test data    : assisted_nn test_df.csv (190 rows, identical held-out set)

Training protocol:
- fixed seed 41, full-batch Adam on the exact-GP marginal likelihood
  (lr 0.1, 500 epochs). The budget is set for MLL convergence: reusing
  assisted_nn's 40-step MLP budget leaves the GP hyperparameters at
  their initialization (noise ~ 0.3 vs error variance ~ 0.005) and
  badly underfits. See README for the fairness note.
- best-epoch state by validation MSE kept (checkpointed to model/),
  the same model-selection rule as assisted_nn's ErrorMapperTrainer.
"""
import torch
import gpytorch
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from gaussian_process.utils.paths import GP_WEIGHTS_PATH, PLOTS_DIR
from gaussian_process.utils.data_loader import TARGET_COLS, expand_for_outputs

console = Console()


class GPErrorSurrogate(gpytorch.models.ExactGP):
    """Batched exact GP over the 6 target-error outputs.

    train_x: (6, N, 4)  train_e: (6, N)
    """

    def __init__(self, train_x, train_e, likelihood):
        super().__init__(train_x, train_e, likelihood)
        n_outputs = train_e.shape[0]
        self.mean_module = gpytorch.means.LinearMean(input_size=train_x.shape[-1],
                                                     batch_shape=torch.Size([n_outputs]))
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(batch_shape=torch.Size([n_outputs]),
                                       ard_num_dims=train_x.shape[-1]),
            batch_shape=torch.Size([n_outputs]),
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class GPTrainer:
    """Trains the GP error surrogate, mirrors the assisted_nn training protocol."""

    def __init__(self,
                 train_x: torch.Tensor,
                 train_e: torch.Tensor,
                 val_x: torch.Tensor,
                 val_e: torch.Tensor,
                 learning_rate: float = 0.1,
                 epochs: int = 200,
                 device: str = "cpu",
                 seed: int = 41,
                 save_path=GP_WEIGHTS_PATH):
        assert train_x.dtype == torch.float64 and train_e.dtype == torch.float64
        assert val_x.dtype == torch.float64 and val_e.dtype == torch.float64
        self.epochs = epochs
        self._lr = learning_rate
        self.device = device
        self.seed = seed
        self.save_path = save_path
        self.console = Console()

        # determinism
        torch.manual_seed(self.seed)

        n_outputs = train_e.shape[0]
        # batched exact GP: one GP per output -> inputs expanded to (6, N, 4)
        self.train_x = expand_for_outputs(train_x, n_outputs)
        self.train_e = train_e
        self.val_x = expand_for_outputs(val_x, n_outputs)
        self.val_e = val_e

        self.likelihood = gpytorch.likelihoods.GaussianLikelihood(
            batch_shape=torch.Size([n_outputs]))
        # ExactGP stores (train_x, train_e) as its training pairs; both must
        # carry the batch dim so model(self.train_x) matches during fitting.
        self.model = GPErrorSurrogate(self.train_x, self.train_e, self.likelihood).to(device)

        # exact GP fitting in float64 for numerical stability
        self.model.double()
        self.likelihood.double()

        # ExactGP registers the likelihood as a submodule, so
        # model.parameters() already covers the noise terms.
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

        self.train_loss: list = []     # sum of per-output negative MLL per epoch
        self.val_mse: list = []        # val MSE of posterior mean (error space)
        self.best_val_mse = float("inf")
        self.best_state = None

    # ------------------------------------------------------------------
    def fit_epoch(self) -> float:
        """One epoch of MLL optimization over all training points (full-batch)."""
        self.model.train()
        self.likelihood.train()
        self.optimizer.zero_grad()
        output = self.model(self.train_x)
        loss = -self.mll(output, self.train_e)   # (6,) per-output nll -> scalar sum
        loss = loss.sum()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def _val_mse(self) -> float:
        """MSE between GP posterior mean and actual errors on the val split."""
        self.model.eval()
        self.likelihood.eval()
        preds = self.likelihood(self.model(self.val_x)).mean  # (6, M)
        return torch.mean((preds - self.val_e) ** 2).item()

    def train(self) -> dict:
        console.print(f"\n[#56B4E9]Starting GP training "
                      f"({self.epochs} epochs, Adam lr={self._lr}).[/]")
        for epoch in range(1, self.epochs + 1):
            train_loss = self.fit_epoch()
            val_mse = self._val_mse()

            self.train_loss.append(train_loss)
            self.val_mse.append(val_mse)

            # keep the best epoch by validation MSE (checkpointing analogue)
            if val_mse < self.best_val_mse:
                self.best_val_mse = val_mse
                self.best_state = {
                    "model": self.model.state_dict(),
                    "likelihood": self.likelihood.state_dict(),
                    "epoch": epoch,
                }
                self._save()

            if epoch == 1 or epoch % 20 == 0 or epoch == self.epochs:
                console.print(
                    f"  Epoch {epoch:4d} | Train Loss {train_loss:9.3f} | "
                    f"Val MSE {val_mse:.6f}")

        self.console.print(f"\n[bold]GP best val MSE: {self.best_val_mse:.6f} "
                           f"(epoch {self.best_state['epoch']})[/]")
        self._load_best()
        return {"train_loss": self.train_loss, "val_mse": self.val_mse}

    def _save(self):
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.best_state, self.save_path)

    def _load_best(self):
        state = torch.load(self.save_path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.likelihood.load_state_dict(state["likelihood"])
        self.best_state = state

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_split(self, x: torch.Tensor, e: torch.Tensor,
                       split_name: str = "") -> dict:
        """Per-target MAE/RMSE of GP posterior mean vs actual error (sanity report)."""
        if x.dim() == 2:
            x = expand_for_outputs(x, e.shape[0])
        self.model.eval()
        self.likelihood.eval()
        preds = self.likelihood(self.model(x)).mean.numpy()   # (6, M)
        true = e.numpy()
        err = preds - true
        abs_err = np.abs(err)

        stats = {
            "MAE": abs_err.mean(axis=1),
            "RMSE": np.sqrt((err ** 2).mean(axis=1)),
            "nMAE": abs_err.mean(axis=1) / (true.std(axis=1) + 1e-12),
        }
        df = pd.DataFrame(stats, index=TARGET_COLS).T
        baseline_mae = np.abs(true - true.mean(axis=1, keepdims=True)).mean(axis=1)
        df.loc["mean_baseline_MAE"] = baseline_mae
        df.loc["beats_baseline"] = df.loc["MAE"] < baseline_mae

        table = Table(title=f"GP {split_name} Error Report")
        table.add_column("Metric", justify="left")
        for t in TARGET_COLS:
            table.add_column(t, justify="right")
        for metric in df.index:
            row = [metric] + [f"{v:.4f}" for v in df.loc[metric].values]
            table.add_row(*row)
        self.console.print(table)
        return {"preds": preds, "true": true, "df": df}

    @torch.no_grad()
    def hyperparameters_table(self) -> pd.DataFrame:
        """Fitted kernel hyperparameters per output (post constraint transform)."""
        lengthscales = self.model.covar_module.base_kernel.lengthscale.numpy()  # (6, 1, 4) or (6, 4)
        outputscale = self.model.covar_module.outputscale.numpy().reshape(-1)   # (6,)
        noise = self.likelihood.noise.numpy().reshape(-1)                       # (6,)
        rows = []
        for i, t in enumerate(TARGET_COLS):
            ls = lengthscales[i].reshape(-1)
            rows.append({
                "target": t,
                "ls_beam_width": ls[0],
                "ls_beam_length": ls[1],
                "ls_fillet_radius": ls[2],
                "ls_beam_height": ls[3],
                "outputscale": outputscale[i],
                "noise": noise[i],
            })
        return pd.DataFrame(rows)


if __name__ == "__main__":
    from gaussian_process.utils.data_loader import load_experiment_data
    from gaussian_process.src.plots import plot_training_curves

    data = load_experiment_data()
    trainer = GPTrainer(data["train"]["X"], data["train"]["E"],
                        data["val"]["X"], data["val"]["E"])
    history = trainer.train()
    plot_training_curves(history["train_loss"], history["val_mse"])
    trainer.evaluate_split(data["val"]["X"], data["val"]["E"], split_name="Val")
    print(trainer.hyperparameters_table())
