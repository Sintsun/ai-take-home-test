from typing import Union, Dict, Any, Tuple, Optional

import wandb
import torch
import torch.nn as nn
from torch import Tensor
from torchvision.utils import make_grid
from pytorch_lightning import LightningModule


class MNISTGANModel(LightningModule):
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        loss_type: str = "hinge",
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()

        self.generator = generator
        self.discriminator = discriminator
        self.loss_type = loss_type.lower()
        if self.loss_type not in {"mse", "hinge"}:
            raise ValueError(f"Unsupported loss_type={loss_type!r}; use 'mse' or 'hinge'")

        # Fixed noise/labels for comparable samples across epochs (filled in on_fit_start)
        self.sample_z: Optional[Tensor] = None
        self.sample_labels: Optional[Tensor] = None
        self.adversarial_loss = nn.MSELoss()

    def forward(self, z, labels) -> Tensor:
        return self.generator(z, labels)

    def on_fit_start(self) -> None:
        # Fixed noise + labels 0–9 so samples are comparable across epochs
        n = self.hparams.n_classes
        g = torch.Generator(device="cpu")
        g.manual_seed(12345)
        self.sample_z = torch.randn(n, self.hparams.latent_dim, generator=g).to(self.device)
        self.sample_labels = torch.arange(0, n, device=self.device)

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
        # loss_type: "mse" (LSGAN) or "hinge"
        imgs, labels = batch
        batch_size = imgs.shape[0]

        log_dict = {}
        loss = None

        z = torch.randn(batch_size, self.hparams.latent_dim, device=self.device)
        gen_labels = torch.randint(
            0, self.hparams.n_classes, (batch_size,), device=self.device
        )

        if optimizer_idx == 0 or not self.training:
            gen_imgs = self.generator(z, gen_labels)
            validity = self.discriminator(gen_imgs, gen_labels)
            if self.loss_type == "hinge":
                g_loss = -validity.mean()
            else:
                valid = torch.ones_like(validity)
                g_loss = self.adversarial_loss(validity, valid)
            log_dict["g_loss"] = g_loss
            loss = g_loss

        if optimizer_idx == 1 or not self.training:
            gen_imgs = self.generator(z, gen_labels)
            real_validity = self.discriminator(imgs, labels)
            fake_validity = self.discriminator(gen_imgs.detach(), gen_labels)
            if self.loss_type == "hinge":
                real_loss = torch.relu(1.0 - real_validity).mean()
                fake_loss = torch.relu(1.0 + fake_validity).mean()
                d_loss = real_loss + fake_loss
            else:
                valid = torch.ones_like(real_validity)
                fake = torch.zeros_like(fake_validity)
                real_loss = self.adversarial_loss(real_validity, valid)
                fake_loss = self.adversarial_loss(fake_validity, fake)
                d_loss = (real_loss + fake_loss) / 2
            log_dict["real_loss"] = real_loss
            log_dict["fake_loss"] = fake_loss
            log_dict["d_loss"] = d_loss
            loss = d_loss

        return log_dict, loss

    def on_epoch_end(self):
        # Skip val/test/sanity — this hook also fires after those loops in PL 1.5
        if (
            self.trainer.sanity_checking
            or self.trainer.validating
            or self.trainer.testing
            or self.sample_z is None
        ):
            return

        with torch.no_grad():
            gen_imgs = self.generator(self.sample_z, self.sample_labels)

        # Undo Normalize([0.5], [0.5]) for visualization
        gen_imgs = ((gen_imgs + 1) / 2).clamp(0, 1).detach().cpu()

        # Merge labels 0–9 into a grid (e.g. 2 rows × 5) for easier viewing
        grid = make_grid(gen_imgs, nrow=5, padding=2, normalize=False)

        logger = self.logger
        if logger is None:
            return
        if type(logger).__name__ == "LoggerCollection":
            logger = next(
                (lg for lg in logger if type(lg).__name__ == "WandbLogger"), None
            )
        if type(logger).__name__ != "WandbLogger":
            return

        logger.experiment.log(
            {
                "gen_imgs": wandb.Image(
                    grid,
                    caption="labels 0-9 (row-major), fixed noise",
                )
            }
        )
