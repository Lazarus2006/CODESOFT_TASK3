import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torchvision.models import resnet101, ResNet101_Weights


class ResNet101Encoder(nn.Module):

    def __init__(self):
        super().__init__()

        weights = ResNet101_Weights.IMAGENET1K_V2
        backbone = resnet101(weights=weights)

        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        self.avgpool = backbone.avgpool
        self.fc = backbone.fc

        self.categories = list(weights.meta["categories"])
        self.transform = weights.transforms()

        self.feature_dim = 2048
        self.num_regions = 49

        for parameter in self.parameters():
            parameter.requires_grad = False

        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def preprocess(self, image: Image.Image) -> torch.Tensor:

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image.")

        image = ImageOps.exif_transpose(image)

        has_alpha = image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        )

        if has_alpha:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba)

        return self.transform(image.convert("RGB"))

    def forward(self, images: torch.Tensor, return_predictions: bool = False):

        with torch.autocast(
            device_type=images.device.type,
            dtype=torch.float16,
            enabled=images.is_cuda
        ):
            feature_maps = self.features(images)

        feature_maps = feature_maps.float()

        channels = feature_maps.shape[1]
        regions = feature_maps.shape[2] * feature_maps.shape[3]

        if channels != self.feature_dim or regions != self.num_regions:
            raise RuntimeError(
                f"Unexpected feature shape: {tuple(feature_maps.shape)}"
            )

        spatial_features = (
            feature_maps
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
        )

        if not return_predictions:
            return spatial_features

        pooled_features = torch.flatten(self.avgpool(feature_maps), 1)

        probabilities = torch.softmax(
            self.fc(pooled_features).float(),
            dim=1
        )

        return spatial_features, probabilities
    