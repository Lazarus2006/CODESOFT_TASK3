
import argparse
from pathlib import Path

from .pipeline import Captionator


def run_inference(
    image_path: str | Path,
    pipeline: Captionator
) -> dict:
    """
    Run image captioning and classification.

    Args:
        image_path: Path to the input image.
        pipeline: An already-loaded Captionator instance.

    Returns:
        {
            "image_path": str,
            "caption": str,
            "top_prediction": dict,
            "predictions": list  # Maximum 10 predictions
        }
    """

    image_path = Path(image_path).expanduser()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Run the model.
    result = pipeline.analyze(image_path)

    predictions = result.get("predictions", [])

    if not predictions:
        raise RuntimeError(
            "The model did not return any classification predictions."
        )

    # Keep only the first 10 predictions.
    predictions = predictions[:10]

    # The first prediction is the highest-confidence prediction.
    top_prediction = predictions[0]

    return {
        "image_path": str(image_path.resolve()),
        "caption": result["caption"],
        "top_prediction": top_prediction,
        "predictions": predictions
    }


def main():

    parser = argparse.ArgumentParser(
        description="Captionator V2 Image Inference"
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the input image."
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to the model bundle."
    )

    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    # Load the model once.
    pipeline = Captionator(
        model_path=args.model
    )

    # Run inference.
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

    for rank, prediction in enumerate(
        result["predictions"],
        start=1
    ):

        print(
            f"{rank:2}. "
            f"{prediction['label']:<35} "
            f"{prediction['percentage']:7.3f}%"
        )

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
