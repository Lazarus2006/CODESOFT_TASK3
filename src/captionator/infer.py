def run_inference(image_path, pipeline):
    predictions = pipeline.generate(image_path, num_captions=10)
    top_caption = predictions[0]["label"] if predictions else "No caption generated."
    
    return {
        "caption": top_caption,
        "predictions": predictions
    }