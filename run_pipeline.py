import os
import json
import logging
from pathlib import Path
from typing import Dict, Any
from datetime import datetime 

# Import all necessary modules
from src.pipeline.validation_1 import Validator
from src.pipeline.forensincs_1 import ForensicProcessor
from src.pipeline.detection_1 import AuthenticityDetector
from src import analytics_1 as analytics
from src import reporting
from pybloom_live import BloomFilter
import config

# --- Module-Level Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FullPipeline:
    """
    The master orchestrator for the ASTRA pipeline.
    This version corrects a state management bug by ensuring a fresh start for each run.
    """

    def __init__(self, campaign_id: str):
        """
        Initializes processor components that are STATELESS.
        The stateful Validator will now be created inside the run method.
        """
        self.campaign_id = campaign_id
        # These are stateless and can be reused
        self.forensics_processor = ForensicProcessor()
        self.authenticity_detector = AuthenticityDetector()
        logger.info(f"Full ASTRA Pipeline shell initialized for campaign '{self.campaign_id}'.")

    def run(self, input_folder: str) -> Dict[str, Any]:
        """
        Processes all images and returns a complete report package.
        """
        if not os.path.isdir(input_folder):
            logger.error(f"Input folder not found: {input_folder}")
            return {"status": "ERROR", "reason": f"Input folder not found: {input_folder}"}

        # --- THE FIX IS HERE ---
        # Create a fresh, new Bloom Filter and Validator for THIS specific run.
        # This prevents state from a previous run from polluting the current one.
        logger.info("="*20 + " INITIALIZING NEW SESSION " + "="*20)
        bloom_capacity = getattr(config, 'BLOOM_FILTER_CAPACITY', 100000)
        bloom_error_rate = getattr(config, 'BLOOM_FILTER_ERROR_RATE', 0.001)
        fresh_bloom_filter = BloomFilter(capacity=bloom_capacity, error_rate=bloom_error_rate)
        validator = Validator(campaign_id=self.campaign_id, bloom_filter=fresh_bloom_filter)

        # --- Pass 1: Universal Validation ---
        logger.info("="*20 + " PASS 1: VALIDATION " + "="*20)
        all_image_paths = sorted([p for p in Path(input_folder).iterdir() if p.suffix.lower() in ['.png', '.jpg', '.jpeg']])
        valid_images = {}
        rejected_by_validation = []
        for image_path in all_image_paths:
            # Use the newly created validator for this run
            is_valid, validation_report, image_obj = validator.run_validation_pipeline(str(image_path))
            if is_valid and image_obj:
                valid_images[image_path.name] = image_obj
            else:
                rejected_by_validation.append({"filename": image_path.name, "report": validation_report})
        
        
        logger.info("="*20 + " PASS 2: FORENSICS " + "="*20)
        features = self.forensics_processor.compute_features_for_batch(valid_images)
        forensics_report = self.forensics_processor.find_intra_batch_duplicates(features, input_folder)
        quarantined_by_forensics = {pair['image_2'] for pair in forensics_report.get('pairs', [])}
        images_for_detection = {f: img for f, img in valid_images.items() if f not in quarantined_by_forensics}

        logger.info("="*20 + " PASS 3: DETECTION " + "="*20)
        passed_authenticity = []
        rejected_by_detection = []
        for filename, image_obj in images_for_detection.items():
            original_path = os.path.join(input_folder, filename)
            is_authentic, detection_report = self.authenticity_detector.run_authenticity_pipeline(image_obj, original_path)
            if is_authentic:
                passed_authenticity.append(filename)
            else:
                rejected_by_detection.append({"filename": filename, "report": detection_report})

        # --- Formal Report Data Generation ---
        formal_report = {
            "report_header": {
                "project_name": "ASTRA Accountability Report",
                "campaign_id": self.campaign_id,
                "report_generated_utc": datetime.utcnow().isoformat(),
                "input_folder": input_folder
            },
            "executive_summary": {
                "total_files_scanned": len(all_image_paths),
                "total_rejected": len(rejected_by_validation) + len(quarantined_by_forensics) + len(rejected_by_detection),
                "total_passed": len(passed_authenticity),
                "rejection_by_stage": {
                    "validation": len(rejected_by_validation),
                    "forensics (intra-batch duplicates)": len(quarantined_by_forensics),
                    "detection (tampering/ai-generated)": len(rejected_by_detection)
                }
            },
            "detailed_breakdown": {
                "files_passed_all_checks": passed_authenticity,
                "files_rejected_by_validation": rejected_by_validation,
                "files_rejected_by_forensics": forensics_report.get('pairs', []),
                "files_rejected_by_detection": rejected_by_detection
            }
        }
        
        # --- Analytics and Artifact Generation ---
        logger.info("="*20 + " PASS 4: ANALYTICS & REPORTING " + "="*20)
        
        # Process the in-memory report data to prepare it for plotting
        processed_data_for_plotting = analytics.load_and_process_report_from_data(formal_report)
        
        # Generate the visual charts as figure objects
        visuals = analytics.generate_all_visuals(processed_data_for_plotting)
        
        # Add the non-serializable figure objects to the report for the Streamlit app
        formal_report['visuals'] = visuals
        
        # Define paths for the physical artifacts
        report_header = formal_report.get("report_header", {})
        base_filename = f"ASTRA_Report_{report_header.get('campaign_id', 'default')}"
        
        pdf_path = f"{base_filename}.pdf"
        zip_path = f"Quarantine_Logs_{report_header.get('campaign_id', 'default')}.zip"
        
        # Call the reporting functions to create the PDF and ZIP files
        reporting.generate_pdf_report(formal_report, pdf_path)
        reporting.create_quarantine_zip(config.QUARANTINE_DIR, zip_path)
        
        # Add the paths of the created files to the report dictionary
        formal_report['artifacts'] = {
            'pdf_report_path': pdf_path,
            'zip_archive_path': zip_path
        }
        
        logger.info("="*20 + " PIPELINE COMPLETE " + "="*20)
        
        return formal_report
