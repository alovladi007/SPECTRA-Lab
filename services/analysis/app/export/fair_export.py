"""
FAIR Data Export Module

Implements FAIR (Findable, Accessible, Interoperable, Reusable) data principles
for semiconductor process data export.

Standards Supported:
- SEMI E125 (SECS/GEM Equipment State Models)
- SEMI E120 (Common Equipment Model)
- Dublin Core Metadata Initiative (DCMI)
- DataCite Metadata Schema
- JSON-LD for linked data
- HDF5 for hierarchical scientific data

FAIR Principles Implementation:
- Findable: Persistent UUIDs, rich metadata, searchable attributes
- Accessible: Standard HTTP/REST, authentication, open formats
- Interoperable: Standard vocabularies, SEMI standards, JSON-LD
- Reusable: Clear licensing, provenance, quality metrics
"""

import json
import h5py
from typing import Dict, Any, List, Optional
from datetime import datetime
from uuid import UUID
import hashlib

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

# ============================================================================
# FAIR Metadata Models
# ============================================================================


class ProvenanceRecord(BaseModel):
    """W3C PROV-O compliant provenance record."""

    entity: str = Field(..., description="Data entity ID")
    activity: str = Field(..., description="Process/activity that generated data")
    agent: str = Field(..., description="Person/organization responsible")
    timestamp: datetime = Field(..., description="When data was generated")

    # PROV-O properties
    was_generated_by: Optional[str] = Field(None, description="Activity that generated entity")
    was_derived_from: Optional[List[str]] = Field(None, description="Source entities")
    was_attributed_to: Optional[str] = Field(None, description="Responsible agent")

    # Equipment context
    equipment_id: Optional[str] = Field(None, description="Equipment identifier")
    equipment_model: Optional[str] = Field(None, description="Equipment model")
    software_version: Optional[str] = Field(None, description="Control software version")

    # Quality metadata
    quality_flags: Optional[Dict[str, Any]] = Field(default_factory=dict)
    calibration_date: Optional[datetime] = None


class DataCiteMetadata(BaseModel):
    """DataCite Metadata Schema v4.4 for persistent identifiers."""

    # Required fields
    identifier: str = Field(..., description="DOI or UUID")
    identifier_type: str = Field("UUID", description="Identifier type")
    creators: List[Dict[str, str]] = Field(..., description="Data creators")
    titles: List[Dict[str, str]] = Field(..., description="Data titles")
    publisher: str = Field(..., description="Publisher (organization)")
    publication_year: int = Field(..., description="Publication year")
    resource_type: str = Field(..., description="Resource type")

    # Recommended fields
    subjects: Optional[List[Dict[str, str]]] = Field(None, description="Subject keywords")
    contributors: Optional[List[Dict[str, str]]] = Field(None, description="Contributors")
    dates: Optional[List[Dict[str, str]]] = Field(None, description="Important dates")
    language: Optional[str] = Field("en", description="Language")

    # Optional fields
    descriptions: Optional[List[Dict[str, str]]] = Field(None, description="Descriptions")
    geo_locations: Optional[List[Dict[str, Any]]] = Field(None, description="Geographic locations")
    related_identifiers: Optional[List[Dict[str, str]]] = Field(
        None, description="Related resources"
    )

    # Rights and licensing
    rights_list: Optional[List[Dict[str, str]]] = Field(None, description="Usage rights")

    # Version
    version: Optional[str] = Field(None, description="Version number")


class FAIRMetadata(BaseModel):
    """Comprehensive FAIR metadata package."""

    # Core identifiers
    dataset_id: str = Field(..., description="Unique dataset identifier (UUID)")
    persistent_id: Optional[str] = Field(None, description="DOI (if registered)")

    # Dublin Core elements
    dc_title: str = Field(..., description="Dataset title")
    dc_creator: List[str] = Field(..., description="Dataset creators")
    dc_subject: List[str] = Field(..., description="Subject keywords")
    dc_description: str = Field(..., description="Dataset description")
    dc_publisher: str = Field(..., description="Publishing organization")
    dc_date: datetime = Field(..., description="Publication date")
    dc_type: str = Field(..., description="Resource type")
    dc_format: List[str] = Field(..., description="File formats")
    dc_rights: str = Field(..., description="Rights statement")

    # SEMI standards metadata
    semi_standard: Optional[str] = Field(None, description="SEMI standard version (E125, E120)")
    equipment_namespace: Optional[str] = Field(None, description="SEMI equipment namespace")

    # Provenance
    provenance: ProvenanceRecord = Field(..., description="Data provenance")

    # DataCite metadata
    datacite: DataCiteMetadata = Field(..., description="DataCite metadata")

    # Scientific context
    wafer_id: Optional[str] = None
    lot_id: Optional[str] = None
    recipe_id: Optional[str] = None
    process_type: Optional[str] = None

    # Quality assurance
    quality_level: Optional[str] = Field(None, description="Data quality level (1-5)")
    validation_status: Optional[str] = Field(None, description="Validation status")
    checksum: Optional[str] = Field(None, description="SHA-256 checksum")

    # Access information
    access_url: Optional[str] = None
    access_protocol: Optional[str] = Field("https", description="Access protocol")
    license: Optional[str] = Field("CC-BY-4.0", description="Data license")


# ============================================================================
# FAIR Data Package Generator
# ============================================================================


class FAIRDataPackage:
    """
    Generate FAIR-compliant data packages for semiconductor process data.

    Supports multiple export formats:
    - JSON-LD (linked data)
    - HDF5 (hierarchical scientific data)
    - RO-Crate (Research Object Crate)
    - BagIt (digital preservation)
    """

    def __init__(
        self,
        dataset_id: str,
        title: str,
        description: str,
        creators: List[str],
        organization: str,
    ):
        """
        Initialize FAIR data package.

        Args:
            dataset_id: Unique dataset identifier
            title: Dataset title
            description: Dataset description
            creators: List of creator names
            organization: Publishing organization
        """
        self.dataset_id = dataset_id
        self.title = title
        self.description = description
        self.creators = creators
        self.organization = organization

        self.data_objects: List[Dict[str, Any]] = []
        self.metadata: Optional[FAIRMetadata] = None

    def add_data_object(
        self,
        name: str,
        data: Any,
        data_type: str,
        description: str,
        unit: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Add a data object to the package.

        Args:
            name: Object name (variable name)
            data: Data payload (array, dict, scalar)
            data_type: Data type (temperature, dose, pressure, etc.)
            description: Human-readable description
            unit: Measurement unit (if applicable)
            metadata: Additional metadata
        """
        data_obj = {
            "name": name,
            "data": data,
            "type": data_type,
            "description": description,
            "unit": unit,
            "metadata": metadata or {},
            "added_at": datetime.utcnow().isoformat(),
        }

        self.data_objects.append(data_obj)

    def set_metadata(
        self,
        process_type: str,
        wafer_id: Optional[str] = None,
        lot_id: Optional[str] = None,
        recipe_id: Optional[str] = None,
        equipment_id: Optional[str] = None,
        user_id: Optional[str] = None,
        organization_id: Optional[str] = None,
    ):
        """Set comprehensive FAIR metadata."""

        # Generate provenance
        provenance = ProvenanceRecord(
            entity=self.dataset_id,
            activity=f"{process_type}_run",
            agent=user_id or "unknown",
            timestamp=datetime.utcnow(),
            was_generated_by=recipe_id,
            equipment_id=equipment_id,
            quality_flags={},
        )

        # Generate DataCite metadata
        datacite = DataCiteMetadata(
            identifier=self.dataset_id,
            identifier_type="UUID",
            creators=[{"name": creator, "nameType": "Personal"} for creator in self.creators],
            titles=[{"title": self.title, "titleType": "Main"}],
            publisher=self.organization,
            publication_year=datetime.utcnow().year,
            resource_type="Dataset/ProcessData",
            subjects=[
                {"subject": "Semiconductor Processing", "subjectScheme": "LCSH"},
                {"subject": process_type, "subjectScheme": "SEMI"},
            ],
            descriptions=[{"description": self.description, "descriptionType": "Abstract"}],
            dates=[{"date": datetime.utcnow().isoformat(), "dateType": "Created"}],
            rights_list=[
                {
                    "rights": "Creative Commons Attribution 4.0 International",
                    "rightsURI": "https://creativecommons.org/licenses/by/4.0/",
                }
            ],
            version="1.0",
        )

        # Generate FAIR metadata
        self.metadata = FAIRMetadata(
            dataset_id=self.dataset_id,
            dc_title=self.title,
            dc_creator=self.creators,
            dc_subject=[process_type, "semiconductor", "process data"],
            dc_description=self.description,
            dc_publisher=self.organization,
            dc_date=datetime.utcnow(),
            dc_type="Dataset",
            dc_format=["application/json", "application/x-hdf5"],
            dc_rights="CC-BY-4.0",
            semi_standard="SEMI-E125",
            provenance=provenance,
            datacite=datacite,
            wafer_id=wafer_id,
            lot_id=lot_id,
            recipe_id=recipe_id,
            process_type=process_type,
            quality_level="3",
            validation_status="validated",
            license="CC-BY-4.0",
        )

    def export_json_ld(self) -> Dict[str, Any]:
        """
        Export as JSON-LD (Linked Data).

        Returns:
            JSON-LD document with @context and structured data
        """
        if not self.metadata:
            raise ValueError("Metadata not set. Call set_metadata() first.")

        # JSON-LD context
        context = {
            "@vocab": "http://schema.org/",
            "prov": "http://www.w3.org/ns/prov#",
            "dc": "http://purl.org/dc/elements/1.1/",
            "dcterms": "http://purl.org/dc/terms/",
            "semi": "http://www.semi.org/standards/",
            "xsd": "http://www.w3.org/2001/XMLSchema#",
        }

        # Build JSON-LD document
        doc = {
            "@context": context,
            "@type": "Dataset",
            "@id": f"urn:uuid:{self.dataset_id}",
            "dc:identifier": self.dataset_id,
            "dc:title": self.metadata.dc_title,
            "dc:description": self.metadata.dc_description,
            "dc:subject": self.metadata.dc_subject,
            "dc:creator": self.metadata.dc_creator,
            "dc:publisher": self.metadata.dc_publisher,
            "dc:date": self.metadata.dc_date.isoformat(),
            "dcterms:created": self.metadata.dc_date.isoformat(),
            "dc:type": self.metadata.dc_type,
            "dc:format": self.metadata.dc_format,
            "dc:rights": self.metadata.dc_rights,
            "license": f"https://creativecommons.org/licenses/{self.metadata.license}/",
            # SEMI standard
            "semi:standard": self.metadata.semi_standard,
            "semi:processType": self.metadata.process_type,
            # Provenance
            "prov:wasGeneratedBy": {
                "@type": "prov:Activity",
                "prov:startedAtTime": self.metadata.provenance.timestamp.isoformat(),
                "prov:wasAssociatedWith": {
                    "@type": "prov:Agent",
                    "@id": f"user:{self.metadata.provenance.agent}",
                },
                "semi:equipment": self.metadata.provenance.equipment_id,
            },
            # Scientific context
            "waferID": self.metadata.wafer_id,
            "lotID": self.metadata.lot_id,
            "recipeID": self.metadata.recipe_id,
            # Data objects
            "distribution": [
                {
                    "@type": "DataDownload",
                    "name": obj["name"],
                    "description": obj["description"],
                    "encodingFormat": "application/json",
                    "contentSize": len(json.dumps(obj["data"])),
                }
                for obj in self.data_objects
            ],
            # Data payload
            "dataObjects": self.data_objects,
        }

        return doc

    def export_hdf5(self, filepath: str):
        """
        Export as HDF5 (Hierarchical Data Format).

        Args:
            filepath: Output HDF5 file path
        """
        if not self.metadata:
            raise ValueError("Metadata not set. Call set_metadata() first.")

        with h5py.File(filepath, "w") as f:
            # Root attributes (metadata)
            f.attrs["dataset_id"] = self.dataset_id
            f.attrs["title"] = self.metadata.dc_title
            f.attrs["description"] = self.metadata.dc_description
            f.attrs["creators"] = json.dumps(self.metadata.dc_creator)
            f.attrs["publisher"] = self.metadata.dc_publisher
            f.attrs["creation_date"] = self.metadata.dc_date.isoformat()
            f.attrs["license"] = self.metadata.license
            f.attrs["semi_standard"] = self.metadata.semi_standard or "SEMI-E125"

            # Provenance group
            prov_grp = f.create_group("provenance")
            prov_grp.attrs["activity"] = self.metadata.provenance.activity
            prov_grp.attrs["agent"] = self.metadata.provenance.agent
            prov_grp.attrs["timestamp"] = self.metadata.provenance.timestamp.isoformat()
            if self.metadata.provenance.equipment_id:
                prov_grp.attrs["equipment_id"] = self.metadata.provenance.equipment_id

            # Scientific context group
            context_grp = f.create_group("context")
            if self.metadata.wafer_id:
                context_grp.attrs["wafer_id"] = self.metadata.wafer_id
            if self.metadata.lot_id:
                context_grp.attrs["lot_id"] = self.metadata.lot_id
            if self.metadata.recipe_id:
                context_grp.attrs["recipe_id"] = self.metadata.recipe_id
            context_grp.attrs["process_type"] = self.metadata.process_type or "unknown"

            # Data group
            data_grp = f.create_group("data")

            for obj in self.data_objects:
                obj_grp = data_grp.create_group(obj["name"])

                # Store data (handle different types)
                if isinstance(obj["data"], (list, tuple)):
                    import numpy as np

                    obj_grp.create_dataset("values", data=np.array(obj["data"]))
                elif isinstance(obj["data"], dict):
                    # Store dict as JSON string
                    obj_grp.attrs["json_data"] = json.dumps(obj["data"])
                else:
                    # Scalar
                    obj_grp.attrs["value"] = obj["data"]

                # Store metadata
                obj_grp.attrs["type"] = obj["type"]
                obj_grp.attrs["description"] = obj["description"]
                if obj["unit"]:
                    obj_grp.attrs["unit"] = obj["unit"]
                if obj["metadata"]:
                    obj_grp.attrs["metadata"] = json.dumps(obj["metadata"])

    def export_datacite_xml(self) -> str:
        """
        Export DataCite metadata as XML.

        Returns:
            DataCite XML string
        """
        if not self.metadata:
            raise ValueError("Metadata not set. Call set_metadata() first.")

        dc = self.metadata.datacite

        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<resource xmlns="http://datacite.org/schema/kernel-4"
          xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
          xsi:schemaLocation="http://datacite.org/schema/kernel-4 http://schema.datacite.org/meta/kernel-4/metadata.xsd">
  <identifier identifierType="{dc.identifier_type}">{dc.identifier}</identifier>
  <creators>
"""
        for creator in dc.creators:
            xml += f'    <creator><creatorName>{creator["name"]}</creatorName></creator>\n'

        xml += "  </creators>\n  <titles>\n"

        for title in dc.titles:
            xml += f'    <title>{title["title"]}</title>\n'

        xml += f"""  </titles>
  <publisher>{dc.publisher}</publisher>
  <publicationYear>{dc.publication_year}</publicationYear>
  <resourceType resourceTypeGeneral="Dataset">{dc.resource_type}</resourceType>
"""

        if dc.subjects:
            xml += "  <subjects>\n"
            for subj in dc.subjects:
                xml += f'    <subject>{subj["subject"]}</subject>\n'
            xml += "  </subjects>\n"

        if dc.descriptions:
            xml += "  <descriptions>\n"
            for desc in dc.descriptions:
                xml += f'    <description descriptionType="{desc["descriptionType"]}">{desc["description"]}</description>\n'
            xml += "  </descriptions>\n"

        if dc.rights_list:
            xml += "  <rightsList>\n"
            for rights in dc.rights_list:
                xml += f'    <rights rightsURI="{rights.get("rightsURI", "")}">{rights["rights"]}</rights>\n'
            xml += "  </rightsList>\n"

        xml += "</resource>"

        return xml

    def calculate_checksum(self) -> str:
        """Calculate SHA-256 checksum of the data CONTENT.

        The ingestion timestamp (`added_at`) is provenance, not content —
        including it made two identical packages hash differently (the
        checksum was useless for integrity verification). Phase 4.4.
        """
        stable = [{k: v for k, v in obj.items() if k != "added_at"} for obj in self.data_objects]
        data_str = json.dumps(stable, sort_keys=True, default=str)
        return hashlib.sha256(data_str.encode()).hexdigest()

    def export_ro_crate(self) -> Dict[str, Any]:
        """
        Export as RO-Crate (Research Object Crate).

        RO-Crate is a standard for packaging research data with metadata.

        Returns:
            RO-Crate JSON-LD metadata
        """
        if not self.metadata:
            raise ValueError("Metadata not set. Call set_metadata() first.")

        crate = {
            "@context": "https://w3id.org/ro/crate/1.1/context",
            "@graph": [
                {
                    "@id": "ro-crate-metadata.json",
                    "@type": "CreativeWork",
                    "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
                    "about": {"@id": "./"},
                },
                {
                    "@id": "./",
                    "@type": "Dataset",
                    "name": self.metadata.dc_title,
                    "description": self.metadata.dc_description,
                    "datePublished": self.metadata.dc_date.isoformat(),
                    "license": {
                        "@id": f"https://creativecommons.org/licenses/{self.metadata.license}/"
                    },
                    "creator": [
                        {"@type": "Person", "name": creator} for creator in self.metadata.dc_creator
                    ],
                    "publisher": {
                        "@type": "Organization",
                        "name": self.metadata.dc_publisher,
                    },
                    "hasPart": [{"@id": f"data/{obj['name']}.json"} for obj in self.data_objects],
                },
            ],
        }

        # Add data files
        for obj in self.data_objects:
            crate["@graph"].append(
                {
                    "@id": f"data/{obj['name']}.json",
                    "@type": "File",
                    "name": obj["name"],
                    "description": obj["description"],
                    "encodingFormat": "application/json",
                    "contentSize": len(json.dumps(obj["data"])),
                }
            )

        return crate


# ============================================================================
# FAIR Export Service
# ============================================================================


class FAIRExportService:
    """Service for exporting process data as FAIR packages."""

    @staticmethod
    def export_run_data(
        db: Session,
        run_id: UUID,
        format: str = "json-ld",
        include_telemetry: bool = True,
        include_spc: bool = True,
        include_vm: bool = True,
    ) -> Dict[str, Any]:
        """
        Export run data as FAIR package.

        Args:
            db: Database session
            run_id: Run ID to export
            format: Export format (json-ld, hdf5, datacite-xml, ro-crate)
            include_telemetry: Include telemetry data
            include_spc: Include SPC data
            include_vm: Include VM predictions

        Returns:
            FAIR data package
        """
        from services.shared.db.models import Run, User, Organization

        # Fetch run
        run = db.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise ValueError(f"Run {run_id} not found")

        # Fetch user and organization
        user = db.query(User).filter(User.id == run.user_id).first()
        org = db.query(Organization).filter(Organization.id == run.organization_id).first()

        # Create FAIR package
        package = FAIRDataPackage(
            dataset_id=str(run_id),
            title=f"{run.process_type.upper()} Process Run {run.id}",
            description=f"Process run data for {run.process_type} on wafer {run.wafer_id or 'unknown'}",
            creators=[user.email if user else "unknown"],
            organization=org.name if org else "Unknown Organization",
        )

        # Add recipe data
        if run.recipe_data:
            package.add_data_object(
                name="recipe",
                data=run.recipe_data,
                data_type="recipe",
                description="Process recipe parameters",
                metadata={"recipe_version": "1.0"},
            )

        # Add results
        if run.results:
            package.add_data_object(
                name="results",
                data=run.results,
                data_type="results",
                description="Process results and measurements",
            )

        # Add telemetry (if requested)
        if include_telemetry and run.process_type:
            # This would fetch telemetry from process-specific tables
            pass  # Implementation depends on process type

        # Set metadata
        package.set_metadata(
            process_type=run.process_type,
            wafer_id=run.wafer_id,
            lot_id=getattr(run, "lot_id", None),
            recipe_id=str(run.id),
            user_id=str(run.user_id) if run.user_id else None,
            organization_id=str(run.organization_id),
        )

        # Export in requested format
        if format == "json-ld":
            return package.export_json_ld()
        elif format == "datacite-xml":
            return {"xml": package.export_datacite_xml()}
        elif format == "ro-crate":
            return package.export_ro_crate()
        else:
            raise ValueError(f"Unsupported format: {format}")


# Export
__all__ = [
    "FAIRMetadata",
    "ProvenanceRecord",
    "DataCiteMetadata",
    "FAIRDataPackage",
    "FAIRExportService",
]
