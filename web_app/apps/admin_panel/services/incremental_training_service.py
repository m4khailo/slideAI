import os
import uuid
import requests
from datetime import datetime
from django.utils import timezone
from pathlib import Path
from django.conf import settings

from apps.core.models import TrainingRun, ModelVersion, ImageMetadata

# URL for the ML Training API service
ML_TRAINING_API_URL = os.getenv('ML_TRAINING_API_URL', 'http://ml-training:8003')

class IncrementalTrainingService:
    """Service for incremental (fine-tuning) model training."""

    def __init__(self):
        self.api_url = ML_TRAINING_API_URL

    def start_training(self, model: ModelVersion, config: dict, user):

        """Start an incremental training run using an existing base model."""
        run_id = f"incr_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        version_name = f"{model.version_id}_incr"

        base_model_path = Path(settings.MODEL_PATH) / model.model_file
        if not base_model_path.exists():
            raise FileNotFoundError(f"Base model not found: {base_model_path}")

        train_size = ImageMetadata.objects.filter(dataset_type='train').count()
        test_size = ImageMetadata.objects.filter(dataset_type='test').count()

        # if train_size == 0:
        #     raise ValueError(
        #         "Cannot start incremental training: no training images available."
        #     )

        # Prepare API request payload
        api_payload = {
            "base_model": model.model_file,
            "epochs": config["epochs"],
            "batch_size": config["batch_size"],
            "learning_rate": config["learning_rate"],
            "image_size": config["image_size"],
            "version": version_name,
        }

        # Call the ML Training API
        try:
            response = requests.post(
                f"{self.api_url}/incremental-train",
                json=api_payload,
                timeout=30
            )
            response.raise_for_status()
            api_result = response.json()
            job_id = api_result.get('job_id')
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Cannot connect to ML Training API. "
                "Make sure ml-training service is running: docker compose up -d"
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to start incremental training: {e}")

        training_run = TrainingRun.objects.create(
            run_id=run_id,
            status='pending',
            started_by=user,
            config={
                'base_model_version_id': model.version_id,
                'base_model_path': str(base_model_path),
                'epochs': config['epochs'],
                'batch_size': config['batch_size'],
                'learning_rate': config['learning_rate'],
                'image_size': config['image_size'],
                'version_name': version_name,
                'description': config.get('description', ''),
                'train_dataset_size': train_size,
                'test_dataset_size': test_size,
                "api_job_id": job_id,
            },
        )

        return training_run
