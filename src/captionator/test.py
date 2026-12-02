
from PIL import Image
import torch

from captionator.pipeline import Captionator

captioner = Captionator()

image = Image.open("samples/apple.jpg").convert("RGB")

with torch.inference_mode():
    image_tensor = captioner.encoder.preprocess(image)
    image_tensor = image_tensor.unsqueeze(0).to(captioner.device)

    features = captioner.encoder(image_tensor).float()

    decoder = captioner.decoder

    hidden, cell = decoder.initialise_states(features)

    projected = decoder.attention.encoder_att(features)

    context, attention = decoder.attention(
        features,
        projected,
        hidden[-1]
    )

    start_token = torch.tensor(
        [captioner.start_idx],
        device=captioner.device
    )

    embedding = decoder.embedding(start_token)

    lstm_input = torch.cat(
        [embedding, context],
        dim=1
    ).unsqueeze(1)

    output, (hidden, cell) = decoder.lstm(
        lstm_input,
        (hidden, cell)
    )

    combined = torch.cat(
        [output.squeeze(1), context],
        dim=1
    )

    logits = decoder.fc(combined)

    probabilities = torch.softmax(logits, dim=1)

    scores, indices = probabilities.topk(15, dim=1)

    print("\nTop 15 first-word predictions:\n")

    for score, index in zip(scores[0], indices[0]):
        word = captioner.idx2word[index.item()]
        print(f"{word:<20} {score.item():.5f}")

    print("\nAttention weights:")
    print("Minimum:", attention.min().item())
    print("Maximum:", attention.max().item())
    print("Sum:", attention.sum().item())
