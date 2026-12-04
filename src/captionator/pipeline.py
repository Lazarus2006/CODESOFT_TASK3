import json
import os
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration\


try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


class Captionator:
    def __init__(self, model_dir="./"):
        self.model_dir = model_dir
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.float16 if self.device in ["cuda", "mps"] else torch.float32

        self.summary = self._load_training_summary()
        self.processor, self.model = self._load_model_and_processor()

    def _load_training_summary(self):
        summary_path = os.path.join(self.model_dir, "training_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _load_model_and_processor(self):
        base_model_name = self.summary.get("model", "Salesforce/blip-image-captioning-large")
        
        # Load processor from local dir if config exists, else fallback to Hugging Face Hub
        if os.path.exists(os.path.join(self.model_dir, "processor_config.json")):
            processor = BlipProcessor.from_pretrained(self.model_dir)
        else:
            processor = BlipProcessor.from_pretrained(base_model_name)

        # Attempt loading standalone model or base + LoRA adapter
        try:
            model = BlipForConditionalGeneration.from_pretrained(
                self.model_dir,
                torch_dtype=self.dtype
            )
        except Exception:
            model = BlipForConditionalGeneration.from_pretrained(
                base_model_name,
                torch_dtype=self.dtype
            )
            if PEFT_AVAILABLE and os.path.exists(os.path.join(self.model_dir, "adapter_config.json")):
                model = PeftModel.from_pretrained(model, self.model_dir)

        model.to(self.device)
        model.eval()
        return processor, model

    def generate(self, image_path, num_captions=10):
        raw_image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=raw_image, return_tensors="pt").to(self.device, torch.float32 if self.device == "cpu" else self.dtype)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                num_beams=max(num_captions, 10),
                num_return_sequences=num_captions,
                return_dict_in_generate=True,
                output_scores=True,
                max_length=50,
                min_length=5
            )

        sequences = outputs.sequences
        decoded_captions = self.processor.batch_decode(sequences, skip_special_tokens=True)

        if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
            probs = torch.nn.functional.softmax(outputs.sequences_scores, dim=-1).cpu().tolist()
        else:
            probs = [1.0 / len(decoded_captions)] * len(decoded_captions)

        predictions = []
        for caption, prob in zip(decoded_captions, probs):
            clean_caption = caption.strip()
            score = float(prob)
            predictions.append({
                "label": clean_caption,
                "score": score,
                "percentage": score * 100.0
            })

        predictions.sort(key=lambda x: x["score"], reverse=True)
        return predictions

    def info(self):
        base_model = self.summary.get("model", "Salesforce/blip-image-captioning-large")
        training_steps = self.summary.get("training_steps", "N/A")
        val_loss = self.summary.get("best_validation_loss", None)
        formatted_val_loss = f"{val_loss:.4f}" if isinstance(val_loss, (float, int)) else "N/A"

        return {
            "Architecture": "BLIP-Large + LoRA",
            "Base Checkpoint": base_model.split("/")[-1],
            "Training Steps": f"{training_steps:,}" if isinstance(training_steps, int) else str(training_steps),
            "Best Val Loss": formatted_val_loss,
            "Compute Device": self.device.upper(),
            "Precision": "FP16" if self.dtype == torch.float16 else "FP32"
        }