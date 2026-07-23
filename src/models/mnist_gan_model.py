from typing import Union, Dict, Any, Tuple, Optional

import wandb
import torch
import torch.nn as nn
from torch import Tensor
from pytorch_lightning import LightningModule


class MNISTGANModel(LightningModule):
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()

        self.generator = generator
        self.discriminator = discriminator
        self.adversarial_loss = torch.nn.MSELoss()

    def forward(self, z, labels) -> Tensor:
        return self.generator(z, labels)

    def configure_optimizers(self):
        opt_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=self.hparams.lr,
            betas=(self.hparams.b1, self.hparams.b2),
        )
        opt_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=self.hparams.lr,
            betas=(self.hparams.b1, self.hparams.b2)
        )
        return [opt_g, opt_d], []

    def training_step(self, batch, batch_idx, optimizer_idx) -> Union[Tensor, Dict[str, Any]]:
        log_dict, loss = self.step(batch, batch_idx, optimizer_idx)
        self.log_dict({"/".join(("train", k)): v for k, v in log_dict.items()})
        return loss

    def validation_step(self, batch, batch_idx) -> Union[Tensor, Dict[str, Any], None]:
        log_dict, loss = self.step(batch, batch_idx)
        self.log_dict({"/".join(("val", k)): v for k, v in log_dict.items()})
        return None

    def test_step(self, batch, batch_idx) -> Union[Tensor, Dict[str, Any], None]:
        log_dict, loss = self.step(batch, batch_idx)
        self.log_dict({"/".join(("test", k)): v for k, v in log_dict.items()})
        return None
 
    def step(self, batch, batch_idx, optimizer_idx=None) -> Tuple[Dict[str, Tensor], Optional[Tensor]]:
        # When training with pytorch lightning, because we defined 2 optimizers in
        # the `configure_optimizers` function above, we use the `optimizer_idx` parameter
        # to keep a track of which network is being optimised.

        imgs, labels = batch
        batch_size = imgs.shape[0]

        log_dict = {}
        loss = None

        # Adversarial ground truths (Least-Squares GAN / MSE)
        valid = torch.ones(batch_size, 1, device=self.device, dtype=imgs.dtype)
        fake = torch.zeros(batch_size, 1, device=self.device, dtype=imgs.dtype)

        # Noise and labels for generator input
        z = torch.randn(batch_size, self.hparams.latent_dim, device=self.device)
        gen_labels = torch.randint(
            0, self.hparams.n_classes, (batch_size,), device=self.device
        )

        if optimizer_idx == 0 or not self.training:
            # Optimize generator: fool the discriminator
            gen_imgs = self.generator(z, gen_labels)
            g_loss = self.adversarial_loss(
                self.discriminator(gen_imgs, gen_labels), valid
            )
            log_dict["g_loss"] = g_loss
            loss = g_loss

        if optimizer_idx == 1 or not self.training:
            # Optimize discriminator: real -> valid, fake -> fake
            real_loss = self.adversarial_loss(
                self.discriminator(imgs, labels), valid
            )
            gen_imgs = self.generator(z, gen_labels)
            fake_loss = self.adversarial_loss(
                self.discriminator(gen_imgs.detach(), gen_labels), fake
            )
            d_loss = (real_loss + fake_loss) / 2
            log_dict["real_loss"] = real_loss
            log_dict["fake_loss"] = fake_loss
            log_dict["d_loss"] = d_loss
            loss = d_loss

        return log_dict, loss

    def on_epoch_end(self):
        # Log predicted samples to wandb at the end of each epoch
        n = self.hparams.n_classes
        z = torch.randn(n, self.hparams.latent_dim, device=self.device)
        labels = torch.arange(0, n, device=self.device)

        with torch.no_grad():
            gen_imgs = self.generator(z, labels)

        # Undo Normalize([0.5], [0.5]) for visualization
        gen_imgs = ((gen_imgs + 1) / 2).clamp(0, 1).cpu()

        loggers = self.trainer.logger
        if not isinstance(loggers, (list, tuple)):
            loggers = [loggers]

        for logger in loggers:
            if type(logger).__name__ == "WandbLogger":
                logger.experiment.log(
                    {
                        "gen_imgs": [
                            wandb.Image(
                                gen_imgs[i], caption=f"label={labels[i].item()}"
                            )
                            for i in range(n)
                        ]
                    }
                )
