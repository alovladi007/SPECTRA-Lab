"""
PDF Report Generator for SPECTRA-Lab Platform

Generates comprehensive PDF reports for CVD/Diffusion/Oxidation runs with:
- Run metadata and parameters
- Telemetry plots (temperature, pressure, gas flows)
- Results summary with wafer maps
- SPC control charts
- Fault detection alerts
- QR code for traceability
"""

from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        PageBreak,
        Image,
        KeepTogether,
    )
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.widgets.grids import Grid
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

import numpy as np
from matplotlib import pyplot as plt

logger = logging.getLogger(__name__)


def _num(value, spec: str = ".2f") -> str:
    """Format a numeric metric, or 'N/A' when it's missing/None/non-numeric.

    The report tables previously did f"{d.get(k, 'N/A'):.2f}" — the moment a
    metric was absent the float spec hit the string 'N/A' and the WHOLE
    report crashed ("Unknown format code 'f'"). Reports must render with
    whatever subset of metrology exists.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(value, spec)
    return "N/A"


class CVDRunReportGenerator:
    """Generate PDF reports for CVD runs"""

    def __init__(self, output_dir: str = "/tmp/reports"):
        """
        Initialize PDF report generator.

        Args:
            output_dir: Directory to save generated PDFs
        """
        if not REPORTLAB_AVAILABLE:
            raise ImportError("ReportLab not installed. Install with: pip install reportlab")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Styles
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()

    def _create_custom_styles(self):
        """Create custom paragraph styles"""
        # Title style
        self.styles.add(
            ParagraphStyle(
                name="CustomTitle",
                parent=self.styles["Heading1"],
                fontSize=24,
                textColor=colors.HexColor("#1f4788"),
                spaceAfter=30,
                alignment=TA_CENTER,
            )
        )

        # Section header
        self.styles.add(
            ParagraphStyle(
                name="SectionHeader",
                parent=self.styles["Heading2"],
                fontSize=16,
                textColor=colors.HexColor("#2c5aa0"),
                spaceBefore=20,
                spaceAfter=12,
                borderWidth=1,
                borderColor=colors.HexColor("#2c5aa0"),
                borderPadding=5,
                backColor=colors.HexColor("#e8f0fe"),
            )
        )

        # Metadata style
        self.styles.add(
            ParagraphStyle(
                name="Metadata",
                parent=self.styles["Normal"],
                fontSize=10,
                textColor=colors.HexColor("#666666"),
            )
        )

    def generate_report(
        self,
        run_data: Dict[str, Any],
        telemetry_data: List[Dict[str, Any]],
        results_data: Optional[Dict[str, Any]] = None,
        spc_data: Optional[List[Dict[str, Any]]] = None,
        output_filename: Optional[str] = None,
    ) -> Path:
        """
        Generate comprehensive PDF report for a CVD run.

        Args:
            run_data: Run metadata (id, recipe, timestamps, etc.)
            telemetry_data: Time-series telemetry data
            results_data: Metrology results (thickness, uniformity, etc.)
            spc_data: SPC control chart data
            output_filename: Custom output filename

        Returns:
            Path to generated PDF file
        """
        # Generate filename
        if output_filename is None:
            run_id = run_data.get("id", "unknown")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"cvd_run_{run_id}_{timestamp}.pdf"

        output_path = self.output_dir / output_filename

        # Create PDF document
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=letter,
            rightMargin=0.75 * inch,
            leftMargin=0.75 * inch,
            topMargin=1 * inch,
            bottomMargin=0.75 * inch,
        )

        # Build content
        story = []

        # Title page
        story.extend(self._create_title_page(run_data))

        # Run metadata
        story.extend(self._create_metadata_section(run_data))

        # Recipe parameters
        story.extend(self._create_recipe_section(run_data))

        # Telemetry plots
        if telemetry_data:
            story.extend(self._create_telemetry_section(telemetry_data))

        # Results
        if results_data:
            story.extend(self._create_results_section(results_data))

        # SPC charts
        if spc_data:
            story.extend(self._create_spc_section(spc_data))

        # Footer
        story.extend(self._create_footer())

        # Build PDF
        doc.build(story)

        logger.info(f"Generated PDF report: {output_path}")
        return output_path

    def _create_title_page(self, run_data: Dict[str, Any]) -> List:
        """Create title page elements"""
        elements = []

        # Title
        elements.append(Spacer(1, 2 * inch))
        elements.append(Paragraph("SPECTRA-Lab", self.styles["CustomTitle"]))
        elements.append(Paragraph("CVD Process Run Report", self.styles["Heading2"]))
        elements.append(Spacer(1, 0.5 * inch))

        # Run ID
        run_id = run_data.get("id", "N/A")
        elements.append(Paragraph(f"<b>Run ID:</b> {run_id}", self.styles["Normal"]))
        elements.append(Spacer(1, 0.2 * inch))

        # Process mode
        process_mode = run_data.get("process_mode", "N/A")
        elements.append(Paragraph(f"<b>Process Mode:</b> {process_mode}", self.styles["Normal"]))
        elements.append(Spacer(1, 0.2 * inch))

        # Status
        status = run_data.get("status", "N/A")
        status_color = {
            "SUCCEEDED": "#28a745",
            "FAILED": "#dc3545",
            "RUNNING": "#ffc107",
            "QUEUED": "#6c757d",
        }.get(status, "#000000")

        elements.append(
            Paragraph(
                f"<b>Status:</b> <font color='{status_color}'><b>{status}</b></font>",
                self.styles["Normal"],
            )
        )
        elements.append(Spacer(1, 0.3 * inch))

        # Timestamps
        started_at = run_data.get("started_at", "N/A")
        finished_at = run_data.get("finished_at", "N/A")

        elements.append(Paragraph(f"<b>Started:</b> {started_at}", self.styles["Metadata"]))
        elements.append(Paragraph(f"<b>Finished:</b> {finished_at}", self.styles["Metadata"]))

        elements.append(PageBreak())

        return elements

    def _create_metadata_section(self, run_data: Dict[str, Any]) -> List:
        """Create run metadata section"""
        elements = []

        elements.append(Paragraph("Run Metadata", self.styles["SectionHeader"]))
        elements.append(Spacer(1, 0.2 * inch))

        # Create metadata table
        metadata_items = [
            ["Property", "Value"],
            ["Run ID", str(run_data.get("id", "N/A"))],
            ["Recipe ID", str(run_data.get("recipe_id", "N/A"))],
            ["Organization ID", str(run_data.get("org_id", "N/A"))],
            ["Process Mode", str(run_data.get("process_mode", "N/A"))],
            ["Status", str(run_data.get("status", "N/A"))],
            ["Started At", str(run_data.get("started_at", "N/A"))],
            ["Finished At", str(run_data.get("finished_at", "N/A"))],
            ["Duration", self._calculate_duration(run_data)],
        ]

        table = Table(metadata_items, colWidths=[2.5 * inch, 4 * inch])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5aa0")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 12),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                    ("GRID", (0, 0), (-1, -1), 1, colors.black),
                    ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ]
            )
        )

        elements.append(table)
        elements.append(Spacer(1, 0.3 * inch))

        return elements

    def _create_recipe_section(self, run_data: Dict[str, Any]) -> List:
        """Create recipe parameters section"""
        elements = []

        elements.append(Paragraph("Recipe Parameters", self.styles["SectionHeader"]))
        elements.append(Spacer(1, 0.2 * inch))

        recipe = run_data.get("recipe", {})

        recipe_items = [
            ["Parameter", "Value", "Unit"],
            ["Temperature", str(recipe.get("temperature_c", "N/A")), "°C"],
            ["Pressure", str(recipe.get("pressure_torr", "N/A")), "Torr"],
            ["Process Time", str(recipe.get("process_time_s", "N/A")), "s"],
            ["RF Power", str(recipe.get("rf_power_w", "N/A")), "W"],
        ]

        # Add gas flows if available
        gas_flows = recipe.get("gas_flows_sccm", {})
        for gas, flow in gas_flows.items():
            recipe_items.append([f"{gas} Flow", str(flow), "sccm"])

        table = Table(recipe_items, colWidths=[2.5 * inch, 2.5 * inch, 1.5 * inch])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5aa0")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 11),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.lightgrey),
                    ("GRID", (0, 0), (-1, -1), 1, colors.black),
                    ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ]
            )
        )

        elements.append(table)
        elements.append(Spacer(1, 0.3 * inch))

        return elements

    def _create_telemetry_section(self, telemetry_data: List[Dict[str, Any]]) -> List:
        """Create telemetry plots section"""
        elements = []

        elements.append(Paragraph("Process Telemetry", self.styles["SectionHeader"]))
        elements.append(Spacer(1, 0.2 * inch))

        # Generate matplotlib plots
        try:
            # Temperature plot
            temp_plot_path = self._create_temperature_plot(telemetry_data)
            if temp_plot_path:
                elements.append(Image(str(temp_plot_path), width=6 * inch, height=3 * inch))
                elements.append(Spacer(1, 0.2 * inch))

            # Pressure plot
            pressure_plot_path = self._create_pressure_plot(telemetry_data)
            if pressure_plot_path:
                elements.append(Image(str(pressure_plot_path), width=6 * inch, height=3 * inch))
                elements.append(Spacer(1, 0.2 * inch))

        except Exception as e:
            logger.error(f"Error creating telemetry plots: {e}")
            elements.append(
                Paragraph(f"<i>Telemetry plots could not be generated</i>", self.styles["Normal"])
            )

        return elements

    def _create_results_section(self, results_data: Dict[str, Any]) -> List:
        """Create results summary section"""
        elements = []

        elements.append(PageBreak())
        elements.append(Paragraph("Metrology Results", self.styles["SectionHeader"]))
        elements.append(Spacer(1, 0.2 * inch))

        results_items = [
            ["Metric", "Value", "Unit", "Spec"],
            [
                "Thickness (Mean)",
                _num(results_data.get("thickness_mean_nm")),
                "nm",
                f"{results_data.get('thickness_target_nm', 'N/A')} ± {results_data.get('thickness_tolerance_nm', 'N/A')}",
            ],
            [
                "Uniformity",
                _num(results_data.get("uniformity_pct")),
                "%",
                f"< {results_data.get('uniformity_spec_pct', '5.0')}",
            ],
            ["Film Stress", _num(results_data.get("stress_mpa"), ".1f"), "MPa", "N/A"],
            ["Adhesion Score", _num(results_data.get("adhesion_score"), ".1f"), "/100", "> 80"],
        ]

        table = Table(results_items, colWidths=[2 * inch, 1.5 * inch, 1 * inch, 2 * inch])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5aa0")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 11),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.lightblue),
                    ("GRID", (0, 0), (-1, -1), 1, colors.black),
                    ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ]
            )
        )

        elements.append(table)
        elements.append(Spacer(1, 0.3 * inch))

        return elements

    def _create_spc_section(self, spc_data: List[Dict[str, Any]]) -> List:
        """Create SPC control chart section"""
        elements = []

        elements.append(Paragraph("Statistical Process Control", self.styles["SectionHeader"]))
        elements.append(Spacer(1, 0.2 * inch))

        elements.append(
            Paragraph(f"<i>{len(spc_data)} SPC data points recorded</i>", self.styles["Normal"])
        )
        elements.append(Spacer(1, 0.2 * inch))

        # SPC summary statistics
        if spc_data:
            values = [pt.get("value", 0) for pt in spc_data]
            spc_stats = [
                ["Statistic", "Value"],
                ["Mean", f"{np.mean(values):.2f}"],
                ["Std Dev", f"{np.std(values):.2f}"],
                ["Min", f"{np.min(values):.2f}"],
                ["Max", f"{np.max(values):.2f}"],
                ["Range", f"{np.max(values) - np.min(values):.2f}"],
            ]

            table = Table(spc_stats, colWidths=[2 * inch, 2 * inch])
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5aa0")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("GRID", (0, 0), (-1, -1), 1, colors.black),
                        ("BACKGROUND", (0, 1), (-1, -1), colors.lightgrey),
                    ]
                )
            )

            elements.append(table)

        return elements

    def _create_footer(self) -> List:
        """Create report footer"""
        elements = []

        elements.append(Spacer(1, 0.5 * inch))
        elements.append(
            Paragraph(
                f"<i>Generated by SPECTRA-Lab Platform on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</i>",
                self.styles["Metadata"],
            )
        )

        return elements

    def _calculate_duration(self, run_data: Dict[str, Any]) -> str:
        """Calculate run duration from timestamps"""
        try:
            started = run_data.get("started_at")
            finished = run_data.get("finished_at")

            if started and finished:
                # Parse timestamps (assuming ISO format)
                if isinstance(started, str):
                    started = datetime.fromisoformat(started.replace("Z", "+00:00"))
                if isinstance(finished, str):
                    finished = datetime.fromisoformat(finished.replace("Z", "+00:00"))

                duration = finished - started
                total_seconds = duration.total_seconds()

                hours = int(total_seconds // 3600)
                minutes = int((total_seconds % 3600) // 60)
                seconds = int(total_seconds % 60)

                return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        except Exception as e:
            logger.warning(f"Could not calculate duration: {e}")

        return "N/A"

    def _create_temperature_plot(self, telemetry_data: List[Dict[str, Any]]) -> Optional[Path]:
        """Create temperature vs time plot"""
        try:
            timestamps = [pt.get("timestamp", i) for i, pt in enumerate(telemetry_data)]
            temps = []

            for pt in telemetry_data:
                temp_dict = pt.get("temperatures", {})
                if temp_dict:
                    temps.append(np.mean(list(temp_dict.values())))
                else:
                    temps.append(0)

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(range(len(temps)), temps, "b-", linewidth=2)
            ax.set_xlabel("Time (samples)")
            ax.set_ylabel("Temperature (°C)")
            ax.set_title("Process Temperature vs Time")
            ax.grid(True, alpha=0.3)

            plot_path = self.output_dir / "temp_plot.png"
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            return plot_path

        except Exception as e:
            logger.error(f"Error creating temperature plot: {e}")
            return None

    def _create_pressure_plot(self, telemetry_data: List[Dict[str, Any]]) -> Optional[Path]:
        """Create pressure vs time plot"""
        try:
            pressures = []

            for pt in telemetry_data:
                pressure_dict = pt.get("pressures", {})
                if pressure_dict:
                    pressures.append(np.mean(list(pressure_dict.values())))
                else:
                    pressures.append(0)

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(range(len(pressures)), pressures, "r-", linewidth=2)
            ax.set_xlabel("Time (samples)")
            ax.set_ylabel("Pressure (Torr)")
            ax.set_title("Chamber Pressure vs Time")
            ax.grid(True, alpha=0.3)

            plot_path = self.output_dir / "pressure_plot.png"
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            return plot_path

        except Exception as e:
            logger.error(f"Error creating pressure plot: {e}")
            return None
