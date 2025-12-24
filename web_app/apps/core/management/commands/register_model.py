from django.core.management.base import BaseCommand
from apps.core.models import ModelVersion
from django.utils import timezone
from pathlib import Path

class Command(BaseCommand):
    help = "Register an existing pretrained model"

    def add_arguments(self, parser):
        parser.add_argument("--file", required=True)
        parser.add_argument("--version-id", required=True)
        parser.add_argument("--test-accuracy", type=float, required=True)
        parser.add_argument("--image-size", type=int, default=96)
        parser.add_argument("--batch-size", type=int, default=32)
        parser.add_argument("--epochs", type=int, default=0)

    def handle(self, *args, **opts):
        model_file = Path(opts["file"])

        if not model_file.exists():
            self.stderr.write("Model file does not exist")
            return

        ModelVersion.objects.create(
            version_id=opts["version_id"],
            model_file=model_file.name,
            framework="tensorflow",
            training_date=timezone.now(),
            train_dataset_size=0,
            test_dataset_size=0,
            validation_dataset_size=0,
            epochs=opts["epochs"],
            batch_size=opts["batch_size"],
            learning_rate=None,
            image_size=opts["image_size"],
            test_accuracy=opts["test_accuracy"],
            description="Pretrained model",
        )

        self.stdout.write("Model registered successfully")
