# src/analytics.py

import json
import logging
from typing import Dict, Any
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- Module-Level Logging and Style Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- ENHANCED DARK MODE with BOLD TEXT ---
FIG_SIZE = (12, 7)
TITLE_FONT_SIZE = 20
LABEL_FONT_SIZE = 14

COLOR_PRIMARY_ORANGE = "#FF6600"
COLOR_WHITE = "#FFFFFF"
COLOR_BACKGROUND_BLACK = "#000000"

# --- THE FIX IS HERE ---
# Set global Matplotlib parameters for a consistent dark theme with BOLD text.
plt.style.use('dark_background')
plt.rc('figure', facecolor=COLOR_BACKGROUND_BLACK)
plt.rc('axes', facecolor=COLOR_BACKGROUND_BLACK, edgecolor=COLOR_WHITE, labelcolor=COLOR_WHITE, titlecolor=COLOR_WHITE)
plt.rc('xtick', color=COLOR_WHITE)
plt.rc('ytick', color=COLOR_WHITE)
plt.rc('legend', facecolor=COLOR_BACKGROUND_BLACK, edgecolor=COLOR_BACKGROUND_BLACK)
# This globally bolds all standard text elements
plt.rc('font', weight='bold')

def load_and_process_report(report_path: str) -> Dict[str, Any]:
    """
    Loads the JSON report and processes it into Pandas DataFrames.
    (Implementation remains the same)
    """
    try:
        with open(report_path, 'r') as f:
            report_data = json.load(f)
        
        logger.info(f"Successfully loaded report for campaign: {report_data['report_header']['campaign_id']}")
        
        processed_data = {
            "summary": report_data.get("executive_summary", {}),
            "header": report_data.get("report_header", {}),
            "rejected_validation_df": pd.DataFrame(report_data["detailed_breakdown"].get("files_rejected_by_validation", [])),
            "rejected_forensics_df": pd.DataFrame(report_data["detailed_breakdown"].get("files_rejected_by_forensics", [])),
            "rejected_detection_df": pd.DataFrame(report_data["detailed_breakdown"].get("files_rejected_by_detection", [])),
            "passed_all_df": pd.DataFrame({"filename": report_data["detailed_breakdown"].get("files_passed_all_checks", [])})
        }
        return processed_data
    except Exception as e:
        logger.error(f"Failed to load or process report '{report_path}'. Reason: {e}")
        return {}

def plot_pipeline_funnel(processed_data: Dict[str, Any]) -> plt.Figure:
    """Creates a styled funnel chart with the black, white, and orange theme."""
    summary = processed_data.get("summary", {})
    if not summary: return plt.figure()

    stages = ["Total Scanned", "Passed Validation", "Passed Forensics", "Final Approved"]
    counts = [
        summary.get('total_files_scanned', 0),
        summary.get('passed_validation', 0),
        summary.get('passed_validation', 0) - summary.get('rejection_by_stage', {}).get('forensics (intra-batch duplicates)', 0),
        summary.get('total_passed', 0)
    ]
    
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.barh(stages, counts, color=COLOR_PRIMARY_ORANGE, zorder=3)
    
    ax.set_title("ASTRA Processing Funnel", fontsize=TITLE_FONT_SIZE)
    ax.set_xlabel("Number of Images", fontsize=LABEL_FONT_SIZE)
    ax.invert_yaxis()
    ax.grid(axis='x', linestyle='--', alpha=0.2, zorder=0)

    for index, value in enumerate(counts):
        # Explicitly set weight for manual text
        ax.text(value + (max(counts) * 0.01), index, str(value), ha='left', va='center', color=COLOR_WHITE, weight='bold')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
        
    plt.tight_layout()
    return fig

def plot_rejection_reasons(processed_data: Dict[str, Any]) -> plt.Figure:
    """Creates a styled bar chart of rejection reasons."""
    rejection_data = processed_data.get("summary", {}).get("rejection_by_stage", {})
    if not rejection_data: return plt.figure()

    labels = {'validation': 'Initial Validation', 'forensics (intra-batch duplicates)': 'Forensics (Duplicates)', 'detection (tampering/ai-generated)': 'Detection (Authenticity)'}
    stages = [labels.get(k, k) for k in rejection_data.keys()]
    counts = list(rejection_data.values())

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    bars = ax.bar(stages, counts, color=COLOR_PRIMARY_ORANGE, zorder=3)
    
    ax.set_title("Rejection Reasons by Pipeline Stage", fontsize=TITLE_FONT_SIZE)
    ax.set_ylabel("Number of Images Rejected", fontsize=LABEL_FONT_SIZE)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.grid(axis='y', linestyle='--', alpha=0.2, zorder=0)

    for bar in bars:
        height = bar.get_height()
        # Explicitly set weight for manual text
        ax.text(bar.get_x() + bar.get_width() / 2, height, str(int(height)), ha='center', va='bottom', color=COLOR_WHITE, weight='bold', fontsize=LABEL_FONT_SIZE)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    return fig

def plot_ela_distribution(processed_data: Dict[str, Any]) -> plt.Figure | None:
    """Creates a styled histogram of ELA scores, showing the rejection threshold."""
    df = processed_data.get("rejected_detection_df")
    if df is None or df.empty: return None

    ela_scores = [item.get('report', {}).get('checks', {}).get('ela', {}).get('ela_score') for item in df['report'] if item.get('report', {}).get('checks', {}).get('ela', {}).get('status') == 'FAIL']
    ela_scores = [s for s in ela_scores if s is not None]

    if not ela_scores: return None
        
    first_report = df['report'].iloc[0]
    threshold = first_report.get('report', {}).get('checks', {}).get('ela', {}).get('dynamic_threshold', config.ELA_BASELINE_SCORE * config.ELA_SENSITIVITY_MULTIPLIER)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    sns.histplot(ela_scores, bins=20, kde=True, ax=ax, color=COLOR_PRIMARY_ORANGE, line_kws={'linewidth': 3})
    
    ax.axvline(x=threshold, color=COLOR_WHITE, linestyle='--', linewidth=2.5, label=f'Rejection Threshold ({threshold:.2f})')
    
    ax.set_title("Distribution of ELA Scores for Flagged Images", fontsize=TITLE_FONT_SIZE)
    ax.set_xlabel("ELA Score (Higher = More Suspicious)", fontsize=LABEL_FONT_SIZE)
    ax.grid(axis='both', linestyle='--', alpha=0.2, zorder=0)
    
    legend = ax.legend()
    for text in legend.get_texts():
        # Set legend text to be bold
        text.set_color(COLOR_WHITE)
        text.set_weight('bold')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    return fig

def load_and_process_report_from_data(report_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Processes an in-memory report dictionary into Pandas DataFrames.
    """
    try:
        logger.info(f"Processing in-memory report for campaign: {report_data['report_header']['campaign_id']}")
        processed_data = {
            "summary": report_data.get("executive_summary", {}),
            "header": report_data.get("report_header", {}),
            "rejected_validation_df": pd.DataFrame(report_data["detailed_breakdown"].get("files_rejected_by_validation", [])),
            "rejected_forensics_df": pd.DataFrame(report_data["detailed_breakdown"].get("files_rejected_by_forensics", [])),
            "rejected_detection_df": pd.DataFrame(report_data["detailed_breakdown"].get("files_rejected_by_detection", [])),
            "passed_all_df": pd.DataFrame({"filename": report_data["detailed_breakdown"].get("files_passed_all_checks", [])})
        }
        return processed_data
    except Exception as e:
        logger.error(f"An unexpected error occurred while processing the report data: {e}")
        return {}


def generate_all_visuals(processed_data: Dict[str, Any]) -> Dict[str, plt.Figure]:
    """
    A convenient wrapper that takes processed data and generates all possible visuals.
    This is the primary function to be called by external orchestrators.

    Args:
        processed_data (Dict[str, Any]): The dictionary of DataFrames from the load function.

    Returns:
        A dictionary mapping visual names to their Matplotlib Figure objects.
    """
    if not processed_data:
        return {}

    visuals = {}
    visuals["funnel"] = plot_pipeline_funnel(processed_data)
    visuals["rejection_reasons"] = plot_rejection_reasons(processed_data)
    
    ela_fig = plot_ela_distribution(processed_data)
    if ela_fig:
        visuals["ela_distribution"] = ela_fig
    
    return visuals