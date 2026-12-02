import torch

bundle = torch.load(
    "models/captionator_v2_bundle.pth",
    map_location="cpu",
    weights_only=True
)

print("CONFIGURATION:")
print(bundle["config"])

print("\nSPECIAL TOKENS:")

for word, index in bundle["word2idx"].items():
    if any(token in word.lower() for token in [
        "pad", "start", "end", "sos", "eos", "unk"
    ]):
        print(repr(word), index)