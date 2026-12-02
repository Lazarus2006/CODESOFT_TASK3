from pathlib import Path

import torch
from PIL import Image

from .encoder import ResNet101Encoder
from .decoder import AttentionCaptioner


def get_config_value(config, names, default):

    normalised_config = {
        str(key).lower(): value
        for key, value in config.items()
    }

    for name in names:

        key = name.lower()

        if key in normalised_config:
            return normalised_config[key]

    return default


def get_token_index(
    config,
    word2idx,
    config_names,
    token_names,
    default
):

    config_value = get_config_value(
        config,
        config_names,
        None
    )

    if config_value is not None:
        return int(config_value)

    normalised_vocab = {
        str(word).strip().lower(): int(index)
        for word, index in word2idx.items()
    }

    for token in token_names:

        token = token.strip().lower()

        if token in normalised_vocab:
            return normalised_vocab[token]

    return default


class Captionator:

    def __init__(self, model_path=None, device=None):

        project_root = Path(__file__).resolve().parents[2]

        if model_path is None:
            model_path = (
                project_root
                / "models"
                / "captionator_v2_bundle.pth"
            )

        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model bundle not found: {model_path}"
            )

        if device is None:

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        bundle = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        required_keys = {
            "model_state_dict",
            "word2idx",
            "config"
        }

        missing_keys = required_keys.difference(bundle.keys())

        if missing_keys:
            raise KeyError(
                f"Missing bundle entries: {sorted(missing_keys)}"
            )

        self.word2idx = {
            str(word): int(index)
            for word, index in bundle["word2idx"].items()
        }

        self.idx2word = {
            index: word
            for word, index in self.word2idx.items()
        }

        config = bundle["config"]

        # Special tokens.
        self.pad_idx = get_token_index(
            config,
            self.word2idx,
            ["pad_idx"],
            ["<PAD>"],
            0
        )

        self.start_idx = get_token_index(
            config,
            self.word2idx,
            ["start_idx"],
            ["<START>"],
            1
        )

        self.end_idx = get_token_index(
            config,
            self.word2idx,
            ["end_idx"],
            ["<END>"],
            2
        )

        # Model architecture.
        feature_dim = int(get_config_value(
            config,
            ["feature_dim"],
            2048
        ))

        embedding_dim = int(get_config_value(
            config,
            ["embedding_dim"],
            256
        ))

        hidden_dim = int(get_config_value(
            config,
            ["hidden_dim"],
            512
        ))

        attention_dim = int(get_config_value(
            config,
            ["attention_dim"],
            512
        ))

        dropout = float(get_config_value(
            config,
            ["dropout"],
            0.4
        ))

        self.max_length = int(get_config_value(
            config,
            ["max_length"],
            40
        ))

        # Load ResNet101 encoder.
        self.encoder = ResNet101Encoder().to(self.device)

        # Load attention-LSTM decoder.
        self.decoder = AttentionCaptioner(
            vocab_size=len(self.word2idx),
            pad_idx=self.pad_idx,
            feature_dim=feature_dim,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            attention_dim=attention_dim,
            dropout=dropout
        ).to(self.device)

        # Load trained decoder weights.
        self.decoder.load_state_dict(
            bundle["model_state_dict"],
            strict=True
        )

        self.encoder.eval()
        self.decoder.eval()

        print(f"Captionator loaded on: {self.device}")
        print(f"Vocabulary size: {len(self.word2idx)}")

    def _prepare_image(self, image):

        if isinstance(image, (str, Path)):

            image_path = Path(image).expanduser()

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            with Image.open(image_path) as opened_image:
                image = opened_image.convert("RGB")

        elif isinstance(image, Image.Image):

            image = image.convert("RGB")

        else:

            raise TypeError(
                "Image must be a file path or a PIL Image."
            )

        image_tensor = self.encoder.preprocess(image)

        image_tensor = image_tensor.unsqueeze(0).to(
            self.device
        )

        return image_tensor

    @torch.inference_mode()
    def generate(self, image) -> str:

        image_tensor = self._prepare_image(image)

        features = self.encoder(image_tensor)

        captions = self.decoder.generate(
            features=features,
            idx2word=self.idx2word,
            start_idx=self.start_idx,
            end_idx=self.end_idx,
            pad_idx=self.pad_idx,
            max_length=self.max_length
        )

        return captions[0]

    @torch.inference_mode()
    def analyze(self, image) -> dict:
        """
        Return the generated caption and all ImageNet predictions.
        """

        image_tensor = self._prepare_image(image)

        # Extract shared features and classification probabilities.
        features, probabilities = self.encoder(image_tensor,return_predictions=True)
        captions = self.decoder.generate(features=features,idx2word=self.idx2word,start_idx=self.start_idx,end_idx=self.end_idx,pad_idx=self.pad_idx,max_length=self.max_length)
        scores, indices = torch.topk(probabilities[0],k=10,largest=True,sorted=True)
        predictions = []

        for score, index in zip(scores, indices):
            class_id = index.item()
            confidence = score.item()
            predictions.append({"class_id": class_id,"label": self.encoder.categories[class_id],"score": confidence,"percentage": confidence * 100})

        return {"caption": captions[0],"top_prediction": predictions[0],"predictions": predictions}