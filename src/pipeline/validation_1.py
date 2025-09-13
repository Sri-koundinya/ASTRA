# src/pipeline/validation.py (Corrected and Final Version)

import json
import os
import shutil
import logging
from datetime import datetime
from typing import Tuple, Dict, Any

from PIL import Image
import imagehash
from pybloom_live import BloomFilter
import config

# --- Module-Level Logging and Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

QUARANTINE_DIR = getattr(config, 'QUARANTINE_DIR', "quarantine/")
Image.MAX_IMAGE_PIXELS = getattr(config, 'MAX_IMAGE_PIXELS', 100_000_000)
MAX_FILE_SIZE_BYTES = getattr(config, 'MAX_FILE_SIZE_MB', 10) * 1024 * 1024

class Validator:
    """
    A robust, stateful class for validating image submissions with corrected
    error handling and defensive logic.
    """
    def __init__(self, campaign_id: str, bloom_filter: BloomFilter):
        self.campaign_id = campaign_id
        self.hash_bloom_filter = bloom_filter
        os.makedirs(QUARANTINE_DIR, exist_ok=True)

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
                self._quarantine_submission(image_path, "File Size", size_report)
                return False, report, None

            # Step 2: File Integrity & Decompression Bomb Check
            is_valid, image_obj, integrity_report = self._check_file_integrity(image_path)
            report["checks"]["integrity"] = integrity_report
            if not is_valid:
                self._quarantine_submission(image_path, "File Integrity", integrity_report)
                return False, report, None

            # Step 3: Duplicate Detection
            is_valid, hash_report = self._check_for_duplicates(image_obj)
            report["checks"]["duplication"] = hash_report
            if not is_valid:
                self._quarantine_submission(image_path, "Duplicate Detection", hash_report)
                return False, report, None

            # Step 4: Image Standardization
            standardized_image, standardization_report = self._standardize_image(image_obj)
            report["checks"]["standardization"] = standardization_report
            if standardized_image is None:
                self._quarantine_submission(image_path, "Image Standardization", standardization_report)
                return False, report, None

            # --- THE FIX IS HERE ---
            # If all checks pass, we can now safely access the hash.
            report["final_status"] = "VALIDATED"
            
            # Guardrail: Only add the hash to the bloom filter if it exists.
            perceptual_hash = hash_report.get("perceptual_hash")
            if perceptual_hash:
                self.hash_bloom_filter.add(perceptual_hash)
            else:
                # This case should ideally not be reached if the duplication check passed,
                # but this defensive check prevents a crash.
                logger.warning(f"Could not add perceptual hash for {os.path.basename(image_path)} as it was not found in the report.")

            return True, report, standardized_image

        except Exception as e:
            # A final catch-all for any truly unexpected errors.
            failure_report = {"status": "FAIL", "reason": f"Unhandled exception in pipeline: {str(e)}"}
            logger.critical(f"Unhandled exception for '{image_path}': {e}", exc_info=True)
            self._quarantine_submission(image_path, "Unhandled Exception", failure_report)
            return False, report, None
            
    # --- Private Methods (Implementation Details) ---

    def _quarantine_submission(self, image_path: str, failed_stage: str, details: dict):
        # This method is now more informative
        base_filename = os.path.basename(image_path)
        log_file_path = os.path.join(QUARANTINE_DIR, f"{base_filename}.json")

        log_entry = {
            "filename": base_filename,
            "quarantine_timestamp_utc": datetime.utcnow().isoformat(),
            "failure_stage": failed_stage,
            "details": details
        }
        
        try:
            with open(log_file_path, 'w') as f:
                json.dump(log_entry, f, indent=4)
        except Exception as e:
            logger.critical(f"Failed to write quarantine log for {base_filename}. Reason: {e}")

        try:
            destination_path = os.path.join(QUARANTINE_DIR, base_filename)
            if os.path.exists(image_path):
                shutil.move(image_path, destination_path)
        except Exception as e:
            logger.critical(f"Failed to move file {image_path} to quarantine. Reason: {e}")

    def _check_file_size(self, image_path: str) -> Tuple[bool, dict]:
        try:
            file_size = os.path.getsize(image_path)
            if file_size > MAX_FILE_SIZE_BYTES:
                reason = f"File size ({file_size / 1024 / 1024:.2f} MB) exceeds limit of {MAX_FILE_SIZE_BYTES / 1024 / 1024:.2f} MB."
                return False, {"status": "FAIL", "reason": reason}
            return True, {"status": "PASS", "size_bytes": file_size}
        except OSError as e:
            return False, {"status": "FAIL", "reason": f"Cannot access file size: {e}"}

    def _check_file_integrity(self, image_path: str) -> Tuple[bool, Image.Image | None, dict]:
        try:
            with Image.open(image_path) as img:
                img.verify()
            # Reopen after verify to get a usable image object
            with Image.open(image_path) as img:
                img.load() # Ensure image data is loaded
                return True, img, {"status": "PASS", "format": img.format, "dimensions": img.size}
        except Exception as e:
            return False, None, {"status": "FAIL", "reason": f"File integrity error or potential decompression bomb: {str(e)}"}

    def _check_for_duplicates(self, image_obj: Image.Image) -> Tuple[bool, dict]:
        """
        --- THE SECOND PART OF THE FIX IS HERE ---
        This method now ensures it ALWAYS returns a dictionary with a 'perceptual_hash' key,
        even if its value is None on failure.
        """
        try:
            p_hash = str(imagehash.phash(image_obj))
            if p_hash in self.hash_bloom_filter:
                return False, {"status": "FAIL", "reason": "Potential duplicate image detected (p-hash collision).", "perceptual_hash": p_hash}
            return True, {"status": "PASS", "perceptual_hash": p_hash}
        except Exception as e:
            # On error, return a report that still has the key, but with a None value.
            return False, {"status": "FAIL", "reason": f"Error during hash calculation: {str(e)}", "perceptual_hash": None}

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
