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

    config_value = get_config_value(config, config_names, None)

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

    def __init__(self, model_path=None, device=None, beam_size=5):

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
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.beam_size = int(beam_size)

        bundle = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        required_keys = {"model_state_dict", "word2idx", "config"}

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
        self.config = dict(config)
        self.training = dict(bundle.get("training", {}))

        self.pad_idx = get_token_index(
            config, self.word2idx, ["pad_idx"], ["<PAD>"], 0
        )

        self.start_idx = get_token_index(
            config, self.word2idx, ["start_idx"], ["<START>"], 1
        )

        self.end_idx = get_token_index(
            config, self.word2idx, ["end_idx"], ["<END>"], 2
        )

        self.unk_idx = get_token_index(
            config, self.word2idx, ["unk_idx"], ["<UNK>"], None
        )

        feature_dim = int(get_config_value(config, ["feature_dim"], 2048))
        embedding_dim = int(get_config_value(config, ["embedding_dim"], 256))
        hidden_dim = int(get_config_value(config, ["hidden_dim"], 512))
        attention_dim = int(get_config_value(config, ["attention_dim"], 512))
        dropout = float(get_config_value(config, ["dropout"], 0.4))

        self.max_length = int(get_config_value(config, ["max_length"], 40))

        self.encoder = ResNet101Encoder().to(self.device)

        self.decoder = AttentionCaptioner(
            vocab_size=len(self.word2idx),
            pad_idx=self.pad_idx,
            feature_dim=feature_dim,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            attention_dim=attention_dim,
            dropout=dropout
        ).to(self.device)

        self.decoder.load_state_dict(bundle["model_state_dict"], strict=True)

        self.encoder.eval()
        self.decoder.eval()

        print(f"Captionator loaded on: {self.device}")
        print(f"Vocabulary size: {len(self.word2idx)}")

    def info(self) -> dict:

        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        decoder_params = sum(p.numel() for p in self.decoder.parameters())

        details = {
            "Model": "ResNet-101 + Attention LSTM",
            "Encoder": "ResNet-101 (ImageNet V2), frozen, 7x7x2048 features",
            "Decoder": (
                f"Additive attention + LSTM, "
                f"{self.config.get('hidden_dim', 512)} hidden, "
                f"{self.config.get('embedding_dim', 256)} embed"
            ),
            "Vocabulary": (
                f"{len(self.word2idx):,} words "
                f"({self.config.get('dataset', 'Flickr30k')})"
            ),
            "Decoding": (
                f"Beam search, width {self.beam_size}"
                if self.beam_size > 1
                else "Greedy"
            ),
            "Parameters": (
                f"{encoder_params / 1e6:.1f}M encoder, "
                f"{decoder_params / 1e6:.1f}M decoder"
            ),
        }

        if "best_epoch" in self.training and "validation_loss" in self.training:
            details["Training"] = (
                f"best epoch {self.training['best_epoch']}, "
                f"val loss {float(self.training['validation_loss']):.3f}"
            )

        details["Device"] = str(self.device)

        return details

    def _prepare_image(self, image):

        if isinstance(image, (str, Path)):

            image_path = Path(image).expanduser()

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            with Image.open(image_path) as opened_image:
                image_tensor = self.encoder.preprocess(opened_image)

        elif isinstance(image, Image.Image):

            image_tensor = self.encoder.preprocess(image)

        else:

            raise TypeError("Image must be a file path or a PIL Image.")

        return image_tensor.unsqueeze(0).to(self.device)

    @staticmethod
    def _format_caption(words):

        text = " ".join(words).strip()

        if not text:
            return ""

        return text[0].upper() + text[1:] + "."

    def _caption_from_features(self, features, beam_size=None):

        token_ids = self.decoder.beam_search(
            features=features,
            start_idx=self.start_idx,
            end_idx=self.end_idx,
            pad_idx=self.pad_idx,
            unk_idx=self.unk_idx,
            beam_size=beam_size or self.beam_size,
            max_length=self.max_length
        )

        words = [self.idx2word.get(token_id, "") for token_id in token_ids]

        return self._format_caption(words)

    @torch.inference_mode()
    def generate(self, image, beam_size=None) -> str:

        image_tensor = self._prepare_image(image)

        features = self.encoder(image_tensor)

        return self._caption_from_features(features, beam_size)

    @torch.inference_mode()
    def analyze(self, image, beam_size=None, top_k=10) -> dict:

        image_tensor = self._prepare_image(image)

        features, probabilities = self.encoder(
            image_tensor,
            return_predictions=True
        )

        caption = self._caption_from_features(features, beam_size)

        scores, indices = torch.topk(probabilities[0], k=top_k)

        predictions = []

        for score, index in zip(scores.tolist(), indices.tolist()):
            predictions.append({
                "class_id": index,
                "label": self.encoder.categories[index],
                "score": score,
                "percentage": score * 100
            })

        return {
            "caption": caption,
            "top_prediction": predictions[0],
            "predictions": predictions
        }
