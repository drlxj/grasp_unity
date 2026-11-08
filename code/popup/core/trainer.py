import logging
from collections import defaultdict

import torch
import torch.optim as optim
import tqdm
import wandb
from matplotlib import pyplot as plt

from .evaluation import evaluate
from .losses import GraspLoss


class Trainer:
    """Trains the model, validating and saving a checkpoint after every epoch."""

    def __init__(self, model, device, train_loader, val_loader, cfg):
        self.model = model.to(device)
        self.device = device
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.checkpoints_folder = cfg.checkpoints_folder
        self.checkpoints_folder.mkdir(exist_ok=True)
        self.figures_folder = cfg.exp_folder / "visualization" / "calibration"

        self.optimizer = optim.Adam(self.model.parameters(), lr=cfg.lr, betas=(0.5, 0.99), weight_decay=cfg.weight_decay)
        if cfg.lr_scheduler == "multistep":
            self.lr_scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer, **cfg.lr_scheduler_params)
        elif cfg.lr_scheduler == "step":
            self.lr_scheduler = optim.lr_scheduler.StepLR(self.optimizer, **cfg.lr_scheduler_params)
        else:
            self.lr_scheduler = None

        self.loss_fn = GraspLoss(cfg.loss_weights)

    def train_step(self, batch, epoch):
        self.model.train()
        inputs = self.model.get_inputs(batch, self.device)
        output = self.model(inputs)
        loss, losses = self.loss_fn(self.model, output["obj_logit"], batch["label"].to(self.device))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return losses

    def validate(self, epoch):
        log, figures = evaluate(self.model, self.val_loader, self.device, self.loss_fn)
        log["epoch"] = epoch
        self.figures_folder.mkdir(parents=True, exist_ok=True)
        figures["threshold_plot"].savefig(self.figures_folder / "threshold_plot.png", dpi=300)
        return log, figures

    def train_model(self, epochs):
        start = self.load_checkpoint()

        for epoch in tqdm.tqdm(range(start, epochs), ncols=80):
            train_log = defaultdict(float)
            bar = tqdm.tqdm(self.train_loader, total=len(self.train_loader), ncols=80, leave=False)
            for batch in bar:
                losses = self.train_step(batch, epoch)
                bar.set_description("Loss: {:.3f}".format(losses["total"]))
                for k, v in losses.items():
                    train_log[k] += v

            train_log = {f"TRAIN_{k}": v / len(self.train_loader) for k, v in train_log.items()}
            train_log["epoch"] = epoch

            self.save_checkpoint(epoch)

            val_log, figures = self.validate(epoch)
            train_log.update(val_log)
            self.model.train()

            if wandb.run is not None:
                images = {name: wandb.Image(fig, caption=name) for name, fig in figures.items()}
                wandb.log({**train_log, **images})
            for fig in figures.values():
                plt.close(fig)

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

    def save_checkpoint(self, epoch):
        path = self.checkpoints_folder / f'epoch_{epoch:04d}.tar'
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
        }, path)

    def load_checkpoint(self):
        """Restores model, optimizer and scheduler from cfg.checkpoint_path; returns the epoch to train next."""
        if self.cfg.checkpoint_path is None:
            return 0
        logging.info(f'Loaded checkpoint from: {self.cfg.checkpoint_path}')
        # weights_only=False: checkpoints from before the tomlkit fix hold a tomlkit learning rate
        checkpoint = torch.load(self.cfg.checkpoint_path, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        scheduler_state_dict = checkpoint.get("scheduler_state_dict", None)
        if self.lr_scheduler is not None and scheduler_state_dict is not None:
            self.lr_scheduler.load_state_dict(scheduler_state_dict)
        # the checkpoint is saved after its epoch finished, so training goes on with the next one
        return checkpoint['epoch'] + 1
