import torch
import torch.nn as nn

from PIL import Image
from torchvision.models import resnet101, ResNet101_Weights


class ResNet101Encoder(nn.Module):

    def __init__(self):
        super().__init__()

        weights = ResNet101_Weights.IMAGENET1K_V2
        backbone = resnet101(weights=weights)

        # Spatial feature extraction.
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

        # Original ImageNet classification components.
        self.avgpool = backbone.avgpool
        self.fc = backbone.fc

        # ImageNet's 1000 class labels.
        self.categories = weights.meta["categories"]

        # Exact preprocessing used by pretrained ResNet101.
        self.transform = weights.transforms()

        self.feature_dim = 2048

        # Freeze the complete pretrained encoder.
        for parameter in self.parameters():
            parameter.requires_grad = False

        self.eval()

    def preprocess(self, image: Image.Image) -> torch.Tensor:

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image.")

        image = image.convert("RGB")

        return self.transform(image)

    def forward(
        self,
        images: torch.Tensor,
        return_predictions: bool = False
    ):

        # Extract the shared convolutional feature maps.
        feature_maps = self.features(images)

        if feature_maps.shape[1:] != (2048, 7, 7):
            raise RuntimeError(
                f"Unexpected feature shape: {feature_maps.shape}"
            )

        # Convert spatial maps into 49 feature vectors.
        spatial_features = (
            feature_maps
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
        )

        # Normal operation: return features for the caption decoder.
        if not return_predictions:
            return spatial_features

        # ImageNet classification using the same feature maps.
        pooled_features = self.avgpool(feature_maps)

        pooled_features = torch.flatten(
            pooled_features,
            start_dim=1
        )

        logits = self.fc(pooled_features)

        probabilities = torch.softmax(
            logits.float(),
            dim=1
        )

        return spatial_features, probabilities