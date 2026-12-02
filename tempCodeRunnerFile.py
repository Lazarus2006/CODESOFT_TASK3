from PIL import Image
from captionator.pipeline import Caption_pipeline  

image_path = "Untitled.png"
image = Image.open(image_path)

pipeline = Caption_pipeline(decoder_weights_path="captionator_bundle.pth", vocab_path="vocab.json")

caption = pipeline.generate(image)
print("Generated Caption:", caption)