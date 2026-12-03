import argparse
from pathlib import Path

from .pipeline import Captionator


def run_inference(image_path: str | Path, pipeline: Captionator) -> dict:

    image_path = Path(image_path).expanduser()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    result = pipeline.analyze(image_path)

    predictions = result.get("predictions", [])

    if not predictions:
        raise RuntimeError(
            "The model did not return any classification predictions."
        )

    predictions = predictions[:10]

    return {
        "image_path": str(image_path),
        "caption": result["caption"],
        "top_prediction": predictions[0],
        "predictions": predictions
    }


def main():

    parser = argparse.ArgumentParser(
        description="Captionator V2 Image Inference"
    )

    parser.add_argument("image", type=Path, help="Path to the input image.")

    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to the model bundle."
    )

    parser.add_argument(
        "--beam",
        type=int,
        default=5,
        help="Beam width. 1 is greedy decoding."
    )

    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    pipeline = Captionator(model_path=args.model, beam_size=args.beam)

    result = run_inference(
        image_path=args.image,
        pipeline=pipeline
    )

    print("\n" + "=" * 55)
    print("                 CAPTIONATOR V2")
    print("=" * 55)

    print("\nImage:")
    print(result["image_path"])

    print("\nGenerated caption:")
    print(result["caption"])

    top = result["top_prediction"]

    print("\nTop classification:")
    print(f"  {top['label']}")
    print(f"  Confidence: {top['percentage']:.2f}%")

    print("\nTop 10 ImageNet predictions:\n")

    for rank, prediction in enumerate(result["predictions"], start=1):
        print(
            f"{rank:2}. "
            f"{prediction['label']:<35} "
            f"{prediction['percentage']:7.3f}%"
        )

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
