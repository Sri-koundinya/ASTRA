# src/pipeline/forensics.py

import os
import shutil
import json
import logging
from datetime import datetime
from typing import Tuple, Dict, Any, Optional, List
from itertools import combinations

import cv2
import numpy as np
from PIL import Image

import config

# --- Module-Level Logging and Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

QUARANTINE_DIR = getattr(config, 'QUARANTINE_DIR', "quarantine/")

class ForensicProcessor:
    """
    A robust class that uses a feature-based approach to detect
    duplicate scenes within a batch of images. It assumes images
    have already been validated.
    """

    def __init__(self):
        """Initializes the processor with configurable settings."""
        # --- Guardrail: Tunable Algorithm Parameters from config ---
        self.orb_features = getattr(config, 'ORB_FEATURES', 5000)
        self.match_ratio_threshold = getattr(config, 'ORB_MATCH_RATIO', 0.75)
        self.isolation_threshold_matches = getattr(config, 'ISOLATION_MIN_MATCHES', 50)
        self.processing_size = getattr(config, 'PROCESSING_SIZE', (640, 480))
        
        # --- Guardrail: Pre-initialized, Reusable Objects ---
        self.orb = cv2.ORB_create(nfeatures=self.orb_features)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        os.makedirs(QUARANTINE_DIR, exist_ok=True)
        logger.info("ForensicProcessor initialized.")

    def compute_features_for_batch(self, valid_images: Dict[str, Image.Image]) -> Dict[str, np.ndarray]:
        """
        Pre-computes ORB features for a batch of validated PIL Image objects.
        This separates feature extraction from comparison logic.

        Args:
            valid_images (Dict[str, Image.Image]): A dictionary mapping filenames to validated PIL images.

        Returns:
            A dictionary mapping filenames to their computed ORB descriptors.
        """
        logger.info(f"Computing features for a batch of {len(valid_images)} images.")
        image_descriptors = {}
        for filename, image_obj in valid_images.items():
            try:
                # Convert to grayscale NumPy array suitable for OpenCV
                image_np = np.array(image_obj.convert('L'))
                resized_image = cv2.resize(image_np, self.processing_size, interpolation=cv2.INTER_AREA)

                _, des = self.orb.detectAndCompute(resized_image, None)
                if des is not None and len(des) > 0:
                    image_descriptors[filename] = des
            except cv2.error as e:
                logger.error(f"OpenCV error during feature extraction for {filename}: {e}")
            except Exception as e:
                logger.error(f"Unexpected error during feature extraction for {filename}: {e}")
        return image_descriptors

    def find_intra_batch_duplicates(self, image_descriptors: Dict[str, np.ndarray], original_folder: str) -> Dict[str, Any]:
        """
        The main public method. Takes pre-computed features and finds duplicate scenes.
        This method embodies the Single Responsibility Principle.

        Args:
            image_descriptors (Dict[str, np.ndarray]): A dictionary of filenames and their ORB descriptors.
            original_folder (str): The original folder path, used for quarantining files.

        Returns:
            A dictionary summarizing the results of the duplicate search.
        """
        if len(image_descriptors) < 2:
            return {"status": "SKIPPED", "reason": "Requires at least two valid images for comparison."}

        suspicious_pairs = []
        quarantined_files = set()

        # --- IMPROVEMENT: Use itertools.combinations for efficient and readable pairing ---
        for (filename1, des1), (filename2, des2) in combinations(image_descriptors.items(), 2):
            # If one of the images in a potential new pair has already been quarantined, skip comparison.
            if filename1 in quarantined_files or filename2 in quarantined_files:
                continue

            is_similar, good_match_count, _ = self._compare_descriptors(des1, des2)
            
            if is_similar:
                pair_report = {
                    "image_1": filename1,
                    "image_2": filename2,
                    "match_count": good_match_count,
                    "reason": f"High scene similarity detected with {good_match_count} feature matches."
                }
                suspicious_pairs.append(pair_report)
                
                # We quarantine the second image in the pair
                self._quarantine_image(os.path.join(original_folder, filename2), "Intra-batch duplicate", pair_report)
                quarantined_files.add(filename2)

        report = {
            "status": "COMPLETED",
            "images_compared": len(image_descriptors),
            "suspicious_pairs_found": len(suspicious_pairs),
            "files_quarantined": len(quarantined_files),
            "pairs": suspicious_pairs
        }
        return report

    def _compare_descriptors(self, des1: np.ndarray, des2: np.ndarray) -> Tuple[bool, int, float]:
        """Compares two sets of ORB descriptors using Lowe's ratio test."""
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return False, 0, 0.0
        try:
            matches = self.bf_matcher.knnMatch(des1, des2, k=2)
            # Filter matches using the ratio test
            good_matches = [m for m, n in matches if m.distance < self.match_ratio_threshold * n.distance]
        except (cv2.error, ValueError) as e:
            logger.warning(f"Feature matching failed: {e}")
            return False, 0, 0.0
        
        is_similar = len(good_matches) > self.isolation_threshold_matches
        avg_distance = np.mean([m.distance for m in good_matches]) if good_matches else 0.0
        return is_similar, len(good_matches), avg_distance

    def _quarantine_image(self, image_path: str, failed_stage: str, details: dict):
        """Moves a suspicious image to quarantine with a structured JSON report."""
        if not os.path.exists(image_path):
            logger.warning(f"Attempted to quarantine '{os.path.basename(image_path)}', but it was already moved or not found.")
            return

        base_filename = os.path.basename(image_path)
        destination_path = os.path.join(QUARANTINE_DIR, base_filename)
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
            shutil.move(image_path, destination_path)
            logger.warning(f"QUARANTINED '{base_filename}' due to: {failed_stage}.")
        except Exception as e:
            logger.critical(f"Failed to quarantine {base_filename} or write its log. Reason: {e}")
