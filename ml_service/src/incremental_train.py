import argparse
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from datetime import datetime
import os
import sys

MODEL_OUTPUT_PATH = os.getenv("MODEL_OUTPUT_PATH", "")

def load_datasets(img_size, batch_size):
    #Load training, validation, and test datasets.
    IMG_SIZE = (img_size, img_size)

    train_data = tf.keras.utils.image_dataset_from_directory(
        "/images/train",
        shuffle=True,
        color_mode="rgb",
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=batch_size,
    )

    val_data = tf.keras.utils.image_dataset_from_directory(
        "/images/train",
        shuffle=True,
        color_mode="rgb",
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=batch_size,
    )

    test_data = tf.keras.utils.image_dataset_from_directory(
        "/images/test",
        shuffle=False,
        color_mode="rgb",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=batch_size,
    )

    # Performance optimization
    train_data = train_data.prefetch(tf.data.AUTOTUNE)
    val_data = val_data.prefetch(tf.data.AUTOTUNE)
    test_data = test_data.prefetch(tf.data.AUTOTUNE)

    return train_data, val_data, test_data

def configure_fine_tuning(model, unfreeze_layers):
    # Freeze the entire model
    for layer in model.layers:
        layer.trainable = False

    if unfreeze_layers > 0:
        print(f"Unfreezing last {unfreeze_layers} layers for fine-tuning")
        for layer in model.layers[-unfreeze_layers:]:
            layer.trainable = True

    return model

def incremental_train_model(args):
    print("Incremental Training (Transfer Learning)...")
    print("GPU Available:", tf.config.list_physical_devices("GPU"))

    base_model_path = Path(args.model)
    if not base_model_path.exists():
        print(f"Base model not found: {base_model_path}", file=sys.stderr)
        sys.exit(1)

    #Load pretrained model
    print(f"Loading base model from {base_model_path}")
    model = keras.models.load_model(base_model_path)
    model.summary()

    #Configure freezing / fine-tuning
    model = configure_fine_tuning(model, args.unfreeze_layers)

    #Compile with a *low learning rate*
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Load datasets
    train_data, val_data, test_data = load_datasets(
        args.img_size, args.batch_size
    )

    #Train model
    print("Starting fine-tuning...")
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs,
        verbose=1,
    )

    #Evaluate model
    val_loss, val_acc = model.evaluate(val_data, verbose=2)
    test_loss, test_acc = model.evaluate(test_data, verbose=2)

    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    version = args.version or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(MODEL_OUTPUT_PATH) / f"{version}.keras"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.save(output_path)
    print(f"Incremental model saved to: {output_path}")

    return test_acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incremental (fine-tuning) training using transfer learning")
    parser.add_argument("--model", required=True, help="Path to base .keras model")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--img-size", type=int, required=True)
    parser.add_argument("--version", type=str, required=True)

    parser.add_argument(
        "--unfreeze-layers",
        type=int,
        default=5,
        help="Number of last layers to unfreeze for fine-tuning",
    )

    args = parser.parse_args()
    incremental_train_model(args)
