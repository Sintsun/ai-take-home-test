import torch
import torch.nn as nn
import numpy as np


class Discriminator(nn.Module):
    """Original MLP conditional discriminator (kept for comparison)."""

    def __init__(
            self,
            n_classes: int,
            channels: int,
            img_size: int,
    ):
        super().__init__()
        self.img_shape = (channels, img_size, img_size)
        self.label_embedding = nn.Embedding(n_classes, n_classes)

        self.model = nn.Sequential(
            nn.Linear(n_classes + int(np.prod(self.img_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.Dropout(0.4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.Dropout(0.4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1),
        )

    def forward(self, img, labels):
        # Concatenate label embedding and image to produce input
        d_in = torch.cat((img.view(img.size(0), -1), self.label_embedding(labels)), -1)
        validity = self.model(d_in)
        return validity


class ConvDiscriminator(nn.Module):
    """Conditional CNN discriminator: label projected to a spatial map and concat as a channel."""

    def __init__(
            self,
            n_classes: int,
            channels: int,
            img_size: int,
    ):
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError(f"ConvDiscriminator expects img_size divisible by 16, got {img_size}")

        self.img_size = img_size
        self.label_embedding = nn.Embedding(n_classes, n_classes)
        self.label_to_map = nn.Linear(n_classes, img_size * img_size)

        def disc_block(in_c, out_c, normalize=True):
            layers = [nn.Conv2d(in_c, out_c, 4, 2, 1, bias=not normalize)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        # Downsample x16 then pool to 1x1 (works for 32, and other sizes divisible by 16)
        self.model = nn.Sequential(
            *disc_block(channels + 1, 64, normalize=False),
            *disc_block(64, 128),
            *disc_block(128, 256),
            *disc_block(256, 512),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 1, 1),
        )

    def forward(self, img, labels):
        label_map = self.label_to_map(self.label_embedding(labels))
        label_map = label_map.view(img.size(0), 1, self.img_size, self.img_size)
        x = torch.cat((img, label_map), dim=1)
        validity = self.model(x)
        return validity.view(img.size(0), 1)
