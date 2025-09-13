import os
import shutil
import json
from datetime import datetime
import logging
from typing import Tuple, Dict, Any, List

import cv2
import numpy as np
from PIL import Image

import config

# --- Module-Level Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ImageBatchProcessor:
    """
    A unified, robust class that uses a feature-based approach to detect
    duplicate scenes within a batch of images from a folder.
    """

    def __init__(self):
        """Initializes the processor with configurable settings."""
        # --- Guardrail: Tunable Algorithm Parameters ---
        self.orb_features = getattr(config, 'ORB_FEATURES', 5000)
        self.match_ratio_threshold = getattr(config, 'ORB_MATCH_RATIO', 0.75)
        self.isolation_threshold_matches = getattr(config, 'ISOLATION_MIN_MATCHES', 50)
        self.processing_size = getattr(config, 'PROCESSING_SIZE', (640, 480))
        self.max_file_size = getattr(config, 'MAX_FILE_SIZE_MB', 20) * 1024 * 1024
        
        self.quarantine_dir = "quarantine/"
        os.makedirs(self.quarantine_dir, exist_ok=True)

        # --- Guardrail: Pre-initialized, Reusable Objects ---
        self.orb = cv2.ORB_create(nfeatures=self.orb_features)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def process_folder(self, folder_path: str) -> Dict[str, Any]:
        """
        The main public method. Orchestrates the entire process for a folder of images.
        """
        try:
            image_filenames = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if len(image_filenames) < 2:
                return {"status": "SKIPPED", "reason": "Requires at least two images for comparison."}
        except FileNotFoundError:
            logger.error(f"Input folder not found: {folder_path}")
            return {"status": "ERROR", "reason": f"Input folder not found: {folder_path}"}

        # --- Stage 1: Validation and Feature Pre-computation ---
        valid_image_descriptors = {}
        for filename in image_filenames:
            image_path = os.path.join(folder_path, filename)
            preprocessed_image = self._load_and_validate_image(image_path)
            if preprocessed_image is not None:
                try:
                    _, des = self.orb.detectAndCompute(preprocessed_image, None)
                    if des is not None and len(des) > 0:
                        valid_image_descriptors[filename] = des
                except cv2.error as e:
                    logger.error(f"OpenCV error during feature extraction for {filename}: {e}")
        
        # --- Stage 2: Pairwise Feature Matching ---
        suspicious_pairs = []
        quarantined_files = set()
        filenames = list(valid_image_descriptors.keys())

        for i in range(len(filenames)):
            for j in range(i + 1, len(filenames)):
                filename1 = filenames[i]
                filename2 = filenames[j]

                if filename1 in quarantined_files or filename2 in quarantined_files:
                    continue
                
                des1 = valid_image_descriptors[filename1]
                des2 = valid_image_descriptors[filename2]

                is_similar, good_match_count, _ = self._compare_descriptors(des1, des2)
                
                if is_similar:
                    pair_report = {
                        "image_1": filename1,
                        "image_2": filename2,
                        "reason": f"High scene similarity detected with {good_match_count} feature matches."
                    }
                    suspicious_pairs.append(pair_report)
                    
                    self._quarantine_image(os.path.join(folder_path, filename2), pair_report)
                    quarantined_files.add(filename2)

        report = {
            "status": "COMPLETED",
            "images_processed": len(valid_image_descriptors),
            "suspicious_pairs_found": len(suspicious_pairs),
            "files_quarantined": len(quarantined_files),
            "pairs": suspicious_pairs
        }
        return report

    # --- Private Helper Methods ---

    def _load_and_validate_image(self, image_path: str) -> np.ndarray | None:
        """Robustly loads, validates, and preprocesses a single image."""
        try:
            if not os.path.exists(image_path) or os.path.getsize(image_path) > self.max_file_size:
                return None
            with Image.open(image_path) as pil_img:
                pil_img.verify()
            with Image.open(image_path) as pil_img:
                img_array = np.array(pil_img.convert('L'))
            return cv2.resize(img_array, self.processing_size, interpolation=cv2.INTER_AREA)
        except Exception as e:
            logger.error(f"Failed to process {os.path.basename(image_path)}. Reason: {e}")
            return None

    def _compare_descriptors(self, des1: np.ndarray, des2: np.ndarray) -> Tuple[bool, int, float]:
        """Compares two sets of ORB descriptors using Lowe's ratio test."""
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return False, 0, 0.0
        try:
            matches = self.bf_matcher.knnMatch(des1, des2, k=2)
            good_matches = [m for m, n in matches if m.distance < self.match_ratio_threshold * n.distance]
        except (cv2.error, ValueError):
            return False, 0, 0.0
        
        is_similar = len(good_matches) > self.isolation_threshold_matches
        avg_distance = np.mean([m.distance for m in good_matches]) if good_matches else 0.0
        return is_similar, len(good_matches), avg_distance

    def _quarantine_image(self, image_path: str, report: dict):
        """
        Moves a suspicious image to the quarantine directory with a JSON report.
        This version is robust and checks if the file exists before moving.
        """
        # --- THE FIX IS HERE ---
        # Guardrail: Check if the source file still exists before trying to move it.
        if not os.path.exists(image_path):
            logger.warning(f"Attempted to quarantine '{os.path.basename(image_path)}', but it was already moved or removed.")
            return # Exit the function gracefully

        try:
            base_filename = os.path.basename(image_path)
            destination_path = os.path.join(self.quarantine_dir, base_filename)
            log_path = destination_path + '.json'
            
            # Now we can safely move the file
            shutil.move(image_path, destination_path)
            
            with open(log_path, 'w') as f:
                json.dump(report, f, indent=4)
            logger.warning(f"QUARANTINED '{base_filename}' due to high similarity.")
        except Exception as e:
            logger.error(f"Failed to quarantine {os.path.basename(image_path)}. Reason: {e}")
