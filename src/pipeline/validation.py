# src/pipeline/validation.py

import json
import os
import shutil
from datetime import datetime
from typing import Tuple, Dict, Any

from PIL import Image, ExifTags
import imagehash
from pybloom_live import BloomFilter
import config

# --- Module-Level Constants and Guardrails ---
QUARANTINE_DIR = "quarantine/"

# Decompression Bomb Guardrail
Image.MAX_IMAGE_PIXELS = 100_000_000

# File Size Guardrail (Defaults to 10MB if not in config)
MAX_FILE_SIZE_BYTES = getattr(config, 'MAX_FILE_SIZE_MB', 10) * 1024 * 1024


class Validator:
    """
    A robust, stateful class for validating image submissions.
    This version is streamlined and does not perform any GPS checks.
    """
    def __init__(self, campaign_id: str, bloom_filter: BloomFilter):
        """
        Initializes the Validator with campaign-specific context and a shared bloom filter.
        """
        self.campaign_id = campaign_id
        # Injects the bloom filter dependency for better state management and testing.
        self.hash_bloom_filter = bloom_filter

    def run_validation_pipeline(self, image_path: str) -> Tuple[bool, Dict[str, Any], Image.Image | None]:
        """
        Orchestrates the entire streamlined validation process for a single image submission.
        """
        report = {"image_path": os.path.basename(image_path), "campaign_id": self.campaign_id, "checks": {}}

        try:
            # Step 1: File Size Check
            is_valid, size_report = self._check_file_size(image_path)
            report["checks"]["size"] = size_report
            if not is_valid:
                self._quarantine_submission(image_path, size_report)
                return False, report, None

            # Step 2: File Integrity & Decompression Bomb Check
            is_valid, image_obj, integrity_report = self._check_file_integrity(image_path)
            report["checks"]["integrity"] = integrity_report
            if not is_valid:
                self._quarantine_submission(image_path, integrity_report)
                return False, report, None

            # Step 3: Duplicate Detection
            is_valid, hash_report = self._check_for_duplicates(image_obj)
            report["checks"]["duplication"] = hash_report
            if not is_valid:
                self._quarantine_submission(image_path, hash_report)
                return False, report, None

            # Step 4: Image Standardization
            standardized_image, standardization_report = self._standardize_image(image_obj)
            report["checks"]["standardization"] = standardization_report
            if standardized_image is None:
                self._quarantine_submission(image_path, standardization_report)
                return False, report, None

            # If all checks pass
            report["final_status"] = "VALIDATED"
            self.hash_bloom_filter.add(hash_report["perceptual_hash"])
            return True, report, standardized_image

        except Exception as e:
            # A final catch-all for any unexpected errors in the pipeline.
            failure_report = {"status": "FAIL", "reason": f"Unhandled exception in pipeline: {str(e)}"}
            self._quarantine_submission(image_path, failure_report)
            return False, report, None

    # --- Private Methods (Implementation Details) ---

    def _quarantine_submission(self, image_path: str, report: dict):
        os.makedirs(QUARANTINE_DIR, exist_ok=True)
        base_filename = os.path.basename(image_path)
        log_entry = {
            "filename": base_filename,
            "quarantine_timestamp_utc": datetime.utcnow().isoformat(),
            "failure_reason": report.get("reason", "Unknown validation failure")
        }
        log_file_path = os.path.join(QUARANTINE_DIR, f"{base_filename}.json")
        try:
            with open(log_file_path, 'w') as f:
                json.dump(log_entry, f, indent=4)
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to write quarantine log for {base_filename}. Reason: {e}")

        try:
            destination_path = os.path.join(QUARANTINE_DIR, base_filename)
            if os.path.exists(image_path):
                shutil.move(image_path, destination_path)
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to move file {image_path} to quarantine. Reason: {e}")

    def _check_file_size(self, image_path: str) -> Tuple[bool, dict]:
        try:
            file_size = os.path.getsize(image_path)
            if file_size > MAX_FILE_SIZE_BYTES:
                reason = f"File size ({file_size / 1024 / 1024:.2f} MB) exceeds limit of {config.MAX_FILE_SIZE_MB} MB."
                return False, {"status": "FAIL", "reason": reason}
            return True, {"status": "PASS", "size_bytes": file_size}
        except OSError as e:
            return False, {"status": "FAIL", "reason": f"Cannot access file size: {e}"}

    def _check_file_integrity(self, image_path: str) -> Tuple[bool, Image.Image | None, dict]:
        try:
            img = Image.open(image_path)
            img.verify()
            return True, Image.open(image_path), {"status": "PASS", "format": img.format, "dimensions": img.size}
        except Exception as e:
            return False, None, {"status": "FAIL", "reason": f"File integrity error or potential decompression bomb: {str(e)}"}

    def _check_for_duplicates(self, image_obj: Image.Image) -> Tuple[bool, dict]:
        try:
            p_hash = str(imagehash.phash(image_obj))
            if p_hash in self.hash_bloom_filter:
                return False, {"status": "FAIL", "reason": "Potential duplicate image detected (hash collision)."}
            return True, {"status": "PASS", "perceptual_hash": p_hash}
        except Exception as e:
            return False, {"status": "FAIL", "reason": f"Error during hash calculation: {str(e)}"}

    def _standardize_image(self, image_obj: Image.Image) -> Tuple[Image.Image | None, dict]:
        try:
            target_size = getattr(config, 'STANDARD_IMAGE_SIZE', (640, 640))
            if image_obj.mode != 'RGB':
                image_obj = image_obj.convert('RGB')
            standardized_img = image_obj.resize(target_size, Image.Resampling.LANCZOS)
            report = {"status": "PASS", "original_size": image_obj.size, "new_size": standardized_img.size}
            return standardized_img, report
        except Exception as e:
            report = {"status": "FAIL", "reason": f"Internal standardization error: {str(e)}"}
            return None, report
