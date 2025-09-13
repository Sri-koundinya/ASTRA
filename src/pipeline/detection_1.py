# src/pipeline/detection.py

import os
import io
import json
import logging
from datetime import datetime
from typing import Tuple, Dict, Any, List, Callable
import shutil
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

import config

# --- Module-Level Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Robust Dummy Model for Safe Fallback ---
class DummyAIDetector(torch.nn.Module):
    def forward(self, x):
        return torch.zeros((x.shape[0], 1))

class AuthenticityDetector:
    """
    An enhanced class for detecting digital tampering or AI generation,
    now featuring an adaptive ELA threshold.
    """

    def __init__(self):
        """Initializes the detector with configurable models and adaptive settings."""
        # --- NEW: Adaptive ELA Configuration ---
        self.ela_baseline = getattr(config, 'ELA_BASELINE_SCORE', 8.0)
        self.ela_multiplier = getattr(config, 'ELA_SENSITIVITY_MULTIPLIER', 1)
        
        self.ai_detection_threshold = getattr(config, 'AI_DETECTION_THRESHOLD', 0.80)
        self.quarantine_dir = getattr(config, 'QUARANTINE_DIR', "quarantine/")
        
        os.makedirs(self.quarantine_dir, exist_ok=True)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"AuthenticityDetector using device: {self.device}")

        model_path = getattr(config, 'AI_DETECTOR_MODEL_PATH', None)
        self.ai_detection_model = self._load_ai_detector_model(model_path)
        self.ai_detection_model.to(self.device)
        self.ai_detection_model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.authenticity_checks: List[Callable] = [
            self._perform_adaptive_ela,
            self._check_for_ai_generation
        ]

    def _load_ai_detector_model(self, model_path: str | None) -> torch.nn.Module:
        # ... (implementation remains the same)
        if model_path and os.path.exists(model_path):
            try:
                model = torch.load(model_path, map_location=self.device)
                logger.info(f"Successfully loaded AI detector model from {model_path}")
                return model
            except Exception as e:
                logger.error(f"Failed to load AI detector model from {model_path}: {e}. Using dummy model.")
                return DummyAIDetector()
        else:
            logger.warning("AI_DETECTOR_MODEL_PATH not configured or file not found. AI generation check will be skipped.")
            return DummyAIDetector()

    def run_authenticity_pipeline(self, image_obj: Image.Image, original_path: str) -> Tuple[bool, Dict[str, Any]]:
        # ... (implementation remains the same, it will now call the new ELA method)
        report = {"image_path": os.path.basename(original_path), "checks": {}}
        
        for check_func in self.authenticity_checks:
            check_name = check_func.__name__.replace('_perform_', '').replace('_check_for_', '')
            try:
                is_authentic, check_report = check_func(image_obj)
                report["checks"][check_name] = check_report
                
                if not is_authentic:
                    reason = f"authenticity_rejection: Failed '{check_name}' check."
                    self._quarantine_image(original_path, reason, check_report)
                    logger.warning(f"REJECTED: {os.path.basename(original_path)} - {reason}")
                    return False, report
            except Exception as e:
                reason = f"authenticity_rejection: Unhandled exception in '{check_name}' check."
                logger.critical(f"CRITICAL FAILURE in {check_name} for {original_path}: {e}", exc_info=True)
                self._quarantine_image(original_path, reason, {"error": str(e)})
                return False, report

        report["final_status"] = "AUTHENTICITY_VERIFIED"
        logger.info(f"PASSED: {os.path.basename(original_path)} all authenticity checks.")
        return True, report

    def _perform_adaptive_ela(self, image_obj: Image.Image) -> Tuple[bool, Dict[str, Any]]:
        """
        Performs Error Level Analysis with a dynamic, configurable threshold.
        """
        try:
            with io.BytesIO() as buffer:
                image_obj.save(buffer, 'JPEG', quality=95)
                buffer.seek(0)
                resaved_img = Image.open(buffer)

                original_array = np.array(image_obj.convert('RGB'), dtype=np.int16)
                resaved_array = np.array(resaved_img.convert('RGB'), dtype=np.int16)
            
            diff_array = np.abs(original_array - resaved_array)
            scale = 10
            diff_array = np.clip(diff_array * scale, 0, 255).astype(np.uint8)
            mean_diff = np.mean(diff_array)

            # --- THE FIX IS HERE ---
            # Calculate the dynamic threshold instead of using a fixed value.
            dynamic_threshold = self.ela_baseline * self.ela_multiplier

            if mean_diff > dynamic_threshold:
                return False, {"status": "FAIL", "ela_score": round(mean_diff, 2), "dynamic_threshold": round(dynamic_threshold, 2)}
            
            return True, {"status": "PASS", "ela_score": round(mean_diff, 2)}

        except Exception as e:
            logger.error(f"ELA calculation failed: {e}")
            return False, {"status": "ERROR", "reason": str(e)}

    def _check_for_ai_generation(self, image_obj: Image.Image) -> Tuple[bool, Dict[str, Any]]:
        # ... (implementation remains the same)
        if isinstance(self.ai_detection_model, DummyAIDetector):
            return True, {"status": "SKIPPED", "reason": "AI detector model not configured."}
            
        try:
            image_tensor = self.transform(image_obj.convert('RGB')).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.ai_detection_model(image_tensor)
                ai_probability = torch.sigmoid(output).item()

            if ai_probability > self.ai_detection_threshold:
                return False, {"status": "FAIL", "ai_probability": round(ai_probability, 4), "threshold": self.ai_detection_threshold}
            
            return True, {"status": "PASS", "ai_probability": round(ai_probability, 4)}

        except Exception as e:
            logger.error(f"AI generation check failed: {e}")
            return False, {"status": "ERROR", "reason": str(e)}

    def _quarantine_image(self, image_path: str, reason: str, details: dict):
        # ... (implementation remains the same)
        base_filename = os.path.basename(image_path)
        destination_path = os.path.join(self.quarantine_dir, base_filename)
        log_file_path = os.path.join(self.quarantine_dir, f"{base_filename}.json")

        log_entry = {
            "filename": base_filename,
            "quarantine_timestamp_utc": datetime.utcnow().isoformat(),
            "failure_stage": "Detection",
            "failure_reason": reason,
            "details": details
        }
        
        try:
            with open(log_file_path, 'w') as f:
                json.dump(log_entry, f, indent=4)
            if os.path.exists(image_path):
                shutil.move(image_path, destination_path)
            else:
                logger.warning(f"Source file {image_path} not found for quarantining, but log was created.")
        except Exception as e:
            logger.critical(f"Failed to quarantine {base_filename} or write its log. Reason: {e}")
