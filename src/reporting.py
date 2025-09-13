# src/reporting.py

import os
import json
import zipfile
import logging
from datetime import datetime

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY

# --- Module-Level Logging and Style ---
logger = logging.getLogger(__name__)

COLOR_PRIMARY_ORANGE = "#FF6600"
COLOR_WHITE = "#FFFFFF"
COLOR_BLACK = "#000000"
COLOR_GRAY = "#333333"
COLOR_LIGHT_GRAY = "#F0F0F0"

def _generate_report_summary_text(report_data: dict) -> str:
    """
    Creates a dynamic, narrative summary of the pipeline run.
    This is the ideal place to integrate a call to a generative AI (like Gemini)
    for a more fluent, human-like summary in the future.
    """
    header = report_data.get("report_header", {})
    summary = report_data.get("executive_summary", {})
    
    total_scanned = summary.get('total_files_scanned', 0)
    total_passed = summary.get('total_passed', 0)
    total_rejected = summary.get('total_rejected', 0)
    
    # Simple template-based generation for now
    narrative = f"""
    This ASTRA Accountability Report details the automated forensic analysis conducted for campaign
    '<b>{header.get('campaign_id', 'N/A')}</b>' on <b>{datetime.fromisoformat(header.get('report_generated_utc', '')).strftime('%B %d, %Y')}</b>.
    <br/><br/>
    A total of <b>{total_scanned:,}</b> images were submitted for review. Following a rigorous multi-stage pipeline,
    <b>{total_passed:,}</b> images were verified as authentic and unique, while <b>{total_rejected:,}</b> images
    were flagged and quarantined.
    <br/><br/>
    The rejections were distributed across the pipeline's primary stages: Validation (file integrity and duplicates),
    Forensics (intra-batch scene similarity), and Detection (tampering and AI-generation analysis). This document provides
    a detailed breakdown of the Key Performance Indicators (KPIs) and lists every quarantined file along with the
    specific reason for its rejection, ensuring full transparency and auditability of the process.
    """
    return narrative.strip().replace('\n', '')

def generate_pdf_report(report_data: dict, output_path: str):
    """
    Generates a professional, multi-page PDF summary from the pipeline report.
    """
    try:
        doc = SimpleDocTemplate(output_path, pagesize=letter)
        styles = getSampleStyleSheet()
        # Add a justified style for the summary paragraph
        styles.add(ParagraphStyle(name='Justify', alignment=TA_JUSTIFY, fontName='Helvetica', fontSize=10, leading=14))
        story = []

        # --- Title Page ---
        story.append(Paragraph("ASTRA ACCOUNTABILITY REPORT", styles['h1']))
        story.append(Spacer(1, 0.25 * inch))

        # --- AI-Ready Narrative Summary ---
        summary_text = _generate_report_summary_text(report_data)
        story.append(Paragraph(summary_text, styles['Justify']))
        story.append(Spacer(1, 0.3 * inch))

        # --- Executive Summary KPI Table ---
        story.append(Paragraph("Executive Summary & KPIs", styles['h2']))
        summary = report_data.get('executive_summary', {})
        summary_data = [
            ['Key Performance Indicator (KPI)', 'Value'],
            ['Total Images Scanned', f"{summary.get('total_files_scanned', 0):,}"],
            ['Final Approved Images', f"{summary.get('total_passed', 0):,}"],
            ['Total Rejected Images', f"{summary.get('total_rejected', 0):,}"],
        ]
        rejection_stages = summary.get('rejection_by_stage', {})
        summary_data.extend([
            ['  - Rejections: Validation Stage', f"{rejection_stages.get('validation', 0):,}"],
            ['  - Rejections: Forensics Stage', f"{rejection_stages.get('forensics (intra-batch duplicates)', 0):,}"],
            ['  - Rejections: Detection Stage', f"{rejection_stages.get('detection (tampering/ai-generated)', 0):,}"],
        ])

        summary_table = Table(summary_data, colWidths=[4 * inch, 2.5 * inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(COLOR_PRIMARY_ORANGE)),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor(COLOR_LIGHT_GRAY)),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor(COLOR_GRAY)),
            ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold')
        ]))
        story.append(summary_table)

        # --- Detailed Rejection Sections ---
        details = report_data.get('detailed_breakdown', {})

        def create_rejection_table(title: str, items: list, headers: list):
            story.append(PageBreak())
            story.append(Paragraph(title, styles['h2']))
            story.append(Spacer(1, 0.2 * inch))

            if not items:
                story.append(Paragraph("No images were rejected at this stage.", styles['Normal']))
                return
            
            table_data = [headers]
            for item in items:
                row = []
                # --- THE FIX IS HERE ---
                # This logic now correctly traverses the nested dictionaries to find the true reason.
                if title == "Forensic Duplicates":
                    reason_text = item.get('reason', 'N/A')
                    row = [item.get('image_2', 'N/A'), Paragraph(reason_text, styles['Normal'])]
                else: # Validation and Detection Failures
                    reason_dict = item.get('report', {})
                    # A more robust way to find the actual failure reason
                    reason_text = "See JSON log for full details."
                    for check in reason_dict.get('checks', {}).values():
                        if check.get('status') == 'FAIL':
                            reason_text = check.get('reason', reason_text)
                            break
                    row = [item.get('filename', 'N/A'), Paragraph(reason_text, styles['Normal'])]
                table_data.append(row)

            table = Table(table_data, colWidths=[2.5 * inch, 4 * inch], repeatRows=1)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(COLOR_GRAY)),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(table)

        create_rejection_table("Validation Failures", details.get('files_rejected_by_validation', []), ['Filename', 'Reason'])
        create_rejection_table("Forensic Duplicates", details.get('files_rejected_by_forensics', []), ['Quarantined Image', 'Reason'])
        create_rejection_table("Detection Failures", details.get('files_rejected_by_detection', []), ['Filename', 'Reason'])

        doc.build(story)
        logger.info(f"Successfully generated PDF report at: {output_path}")

    except Exception as e:
        logger.error(f"Failed to generate PDF report: {e}", exc_info=True)


def create_quarantine_zip(quarantine_dir: str, output_path: str):
    """
    Creates a ZIP archive of all JSON log files in the quarantine directory.
    """
    try:
        # Check if quarantine directory exists and is not empty
        if not os.path.isdir(quarantine_dir) or not any(f.endswith('.json') for f in os.listdir(quarantine_dir)):
            logger.warning(f"Quarantine directory '{quarantine_dir}' is empty or does not exist. Skipping ZIP creation.")
            return

        with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file in os.listdir(quarantine_dir):
                if file.endswith('.json'):
                    file_path = os.path.join(quarantine_dir, file)
                    zipf.write(file_path, arcname=file)
        logger.info(f"Successfully created quarantine log archive at: {output_path}")
    except Exception as e:
        logger.error(f"Failed to create ZIP archive: {e}", exc_info=True)

