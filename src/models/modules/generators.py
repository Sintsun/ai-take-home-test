import torch
import torch.nn as nn
import numpy as np


class Generator(nn.Module):
    """Original MLP conditional generator (kept for comparison)."""

    def __init__(
            self,
            n_classes: int,
            latent_dim: int,
            channels: int,
            img_size: int,
    ):
        super().__init__()
        self.img_shape = (channels, img_size, img_size)
        self.label_emb = nn.Embedding(n_classes, n_classes)

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(latent_dim + n_classes, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(self.img_shape))),
            nn.Tanh()
        )

    def forward(self, noise, labels):
        # Concatenate label embedding and image to produce input
        gen_input = torch.cat((self.label_emb(labels), noise), -1)
        img = self.model(gen_input)
        img = img.view(img.size(0), *self.img_shape)
        return img


class ConvGenerator(nn.Module):
    """Conditional DCGAN-style generator (ConvTranspose2d upsampling to img_size)."""

    def __init__(
            self,
            n_classes: int,
            latent_dim: int,
            channels: int,
            img_size: int,
    ):
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError(f"ConvGenerator expects img_size divisible by 16, got {img_size}")

        self.init_size = img_size // 16  # e.g. 32 -> 2
        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.fc = nn.Linear(latent_dim + n_classes, 256 * self.init_size * self.init_size)

        self.conv = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),  # 2 -> 4
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),   # 4 -> 8
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),    # 8 -> 16
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, channels, 4, 2, 1, bias=False),  # 16 -> 32
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        x = torch.cat((self.label_emb(labels), noise), dim=-1)
        x = self.fc(x)
        x = x.view(x.size(0), 256, self.init_size, self.init_size)
        return self.conv(x)
