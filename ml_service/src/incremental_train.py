import sys
import argparse
from tensorflow import keras
import tensorflow as tf
from pathlib import Path
import os

base_path = os.getenv('MODEL_OUTPUT_PATH', '')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incremental training")
    parser.add_argument("--model", type=str, required=True, help="Path to the base .keras model")
    args = parser.parse_args()
    model_path = Path(args.model)

    if not model_path.exists():
        print (f"Model file not found: {model_path}", file=sys.stderr)
        sys.exit(1)

    print (f"Loading base model from {model_path}")
    model = keras.models.load_model(model_path)
    print(f"Model loaded successfully from {model_path}")
    print("Input shape:", model.input_shape)

    try:
        test_data = keras.utils.image_dataset_from_directory(
            '/images/test',
            shuffle=False,
            color_mode='rgb',
            seed=123,
            image_size=(96, 96),
            batch_size=32
        )

        # Inspect a batch of data
        for images, labels in test_data.take(1):
            print(f"Image batch shape: {images.shape}")
            print(f"Labels batch shape: {labels.shape}")
            print(f"Label values: {labels.numpy()}")

        # optimize dataset performance by prefetching
        test_data = test_data.prefetch(buffer_size=tf.data.AUTOTUNE)

    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    test_loss, test_accuracy = model.evaluate(test_data, verbose=2)
    print(f"Test Accuracy: {test_accuracy:.4f}")