"""Add CVD, Diffusion, and Oxidation process-specific tables

Revision ID: 20251117_1600_0004
Revises: 20251114_1800_0003
Create Date: 2025-11-17 16:00:00.000000

Adds complete table schemas for:
- CVD: Process modes, recipes, runs, telemetry, results, SPC, and R2R control actions
- Diffusion: Furnaces, recipes, runs, telemetry, results, SPC
- Oxidation: Furnaces, recipes, runs, results
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '20251117_1600_0004'
down_revision = '20251114_1800_0003'
branch_labels = None
depends_on = None


def upgrade():
    """Add CVD, Diffusion, and Oxidation process-specific tables"""

    # =========================================================================
    # CREATE ENUMS
    # =========================================================================

    # CVD Enums
    pressure_mode_enum = postgresql.ENUM(
        'APCVD', 'LPCVD', 'UHVCVD', 'PECVD', 'HDP_CVD', 'SACVD',
        name='pressure_mode_enum',
        create_type=False
    )
    pressure_mode_enum.create(op.get_bind(), checkfirst=True)

    energy_mode_enum = postgresql.ENUM(
        'thermal', 'plasma', 'hot_wire', 'laser', 'photo', 'microwave', 'remote_plasma', 'combustion',
        name='energy_mode_enum',
        create_type=False
    )
    energy_mode_enum.create(op.get_bind(), checkfirst=True)

    reactor_type_enum = postgresql.ENUM(
        'cold_wall', 'hot_wall', 'horizontal', 'vertical', 'pancake', 'showerhead', 'rotating_disk', 'cold_finger',
        name='reactor_type_enum',
        create_type=False
    )
    reactor_type_enum.create(op.get_bind(), checkfirst=True)

    chemistry_type_enum = postgresql.ENUM(
        'MOCVD', 'OMCVD', 'HCVD', 'hydride', 'AACVD', 'standard', 'organometallic', 'halide',
        name='chemistry_type_enum',
        create_type=False
    )
    chemistry_type_enum.create(op.get_bind(), checkfirst=True)

    run_status_enum = postgresql.ENUM(
        'queued', 'running', 'succeeded', 'failed', 'aborted', 'blocked', 'paused',
        name='run_status_enum',
        create_type=False
    )
    run_status_enum.create(op.get_bind(), checkfirst=True)

    # Diffusion Enums
    furnace_type_enum = postgresql.ENUM(
        'horizontal', 'vertical', 'batch', 'rtp_hybrid', 'lamp_heated',
        name='furnace_type_enum',
        create_type=False
    )
    furnace_type_enum.create(op.get_bind(), checkfirst=True)

    dopant_type_enum = postgresql.ENUM(
        'boron', 'phosphorus', 'arsenic', 'antimony', 'gallium', 'indium',
        name='dopant_type_enum',
        create_type=False
    )
    dopant_type_enum.create(op.get_bind(), checkfirst=True)

    diffusion_type_enum = postgresql.ENUM(
        'predeposition', 'drive_in', 'two_step', 'co_diffusion', 'gettering',
        name='diffusion_type_enum',
        create_type=False
    )
    diffusion_type_enum.create(op.get_bind(), checkfirst=True)

    dopant_source_enum = postgresql.ENUM(
        'solid_source', 'liquid_source', 'gas_source', 'spin_on', 'ion_implant_anneal',
        name='dopant_source_enum',
        create_type=False
    )
    dopant_source_enum.create(op.get_bind(), checkfirst=True)

    ambient_gas_enum = postgresql.ENUM(
        'N2', 'O2', 'Ar', 'H2', 'N2_O2', 'forming_gas',
        name='ambient_gas_enum',
        create_type=False
    )
    ambient_gas_enum.create(op.get_bind(), checkfirst=True)

    # Oxidation Enums
    oxidation_furnace_type_enum = postgresql.ENUM(
        'horizontal_tube', 'vertical_tube', 'batch', 'rapid_thermal',
        name='oxidation_furnace_type_enum',
        create_type=False
    )
    oxidation_furnace_type_enum.create(op.get_bind(), checkfirst=True)

    oxidation_type_enum = postgresql.ENUM(
        'dry', 'wet', 'steam', 'pyrogenic', 'anodic',
        name='oxidation_type_enum',
        create_type=False
    )
    oxidation_type_enum.create(op.get_bind(), checkfirst=True)

    oxide_application_enum = postgresql.ENUM(
        'gate_oxide', 'field_oxide', 'mask_oxide', 'passivation', 'tunnel_oxide',
        name='oxide_application_enum',
        create_type=False
    )
    oxide_application_enum.create(op.get_bind(), checkfirst=True)

    oxidation_run_status_enum = postgresql.ENUM(
        'queued', 'running', 'completed', 'failed', 'aborted',
        name='oxidation_run_status_enum',
        create_type=False
    )
    oxidation_run_status_enum.create(op.get_bind(), checkfirst=True)

    # =========================================================================
    # CVD TABLES
    # =========================================================================

    # CVD Process Modes
    op.create_table(
        'cvd_process_modes',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('pressure_mode', pressure_mode_enum, nullable=False),
        sa.Column('energy_mode', energy_mode_enum, nullable=False),
        sa.Column('reactor_type', reactor_type_enum, nullable=False),
        sa.Column('chemistry_type', chemistry_type_enum, nullable=False),
        sa.Column('variant', sa.String(100), nullable=True),
        sa.Column('description', sa.Text, nullable=True),
        sa.Column('default_recipes', postgresql.JSONB, nullable=True),
        sa.Column('capabilities', postgresql.JSONB, nullable=True),
        sa.Column('default_targets', postgresql.JSONB, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
    )
    op.create_index('ix_cvd_process_modes_org', 'cvd_process_modes', ['org_id'])

    # CVD Recipes
    op.create_table(
        'cvd_recipes',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('version', sa.Integer, nullable=False, default=1),
        sa.Column('process_mode_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_process_modes.id'), nullable=False),
        sa.Column('film_target', sa.String(100), nullable=False),
        sa.Column('film_material', sa.String(100), nullable=True, index=True),
        sa.Column('thickness_target_nm', sa.Float, nullable=False),
        sa.Column('uniformity_target_pct', sa.Float, nullable=False),
        sa.Column('target_stress_mpa', sa.Float, nullable=True),
        # stress_type_enum and adhesion_class_enum are created by 0003;
        # use postgresql.ENUM (not sa.Enum) with create_type=False so
        # create_table doesn't try to recreate the existing types.
        sa.Column('target_stress_type', postgresql.ENUM('TENSILE', 'COMPRESSIVE', 'MIXED', 'NEUTRAL', name='stress_type_enum', create_type=False), nullable=True),
        sa.Column('target_adhesion_class', postgresql.ENUM('POOR', 'MARGINAL', 'GOOD', 'EXCELLENT', name='adhesion_class_enum', create_type=False), nullable=True),
        sa.Column('target_adhesion_score', sa.Float, nullable=True),
        sa.Column('temperature_profile', postgresql.JSONB, nullable=False),
        sa.Column('pressure_setpoints', postgresql.JSONB, nullable=False),
        sa.Column('pressure_profile_torr', postgresql.JSONB, nullable=True),
        sa.Column('gas_flows', postgresql.JSONB, nullable=False),
        sa.Column('plasma_settings', postgresql.JSONB, nullable=True),
        sa.Column('filament_settings', postgresql.JSONB, nullable=True),
        sa.Column('laser_settings', postgresql.JSONB, nullable=True),
        sa.Column('pulsing_scheme', postgresql.JSONB, nullable=True),
        sa.Column('recipe_steps', postgresql.JSONB, nullable=False),
        sa.Column('safety_hazard_level', sa.Integer, nullable=False, default=1),
        sa.Column('required_interlocks', postgresql.JSONB, nullable=True),
        sa.Column('status', sa.String(50), nullable=False, default='draft'),
        sa.Column('approval_date', sa.DateTime(timezone=True), nullable=True),
        sa.Column('approved_by_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('custom_metadata', postgresql.JSONB, nullable=True),
        sa.Column('created_by_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
    )
    op.create_index('ix_cvd_recipes_org', 'cvd_recipes', ['org_id'])
    op.create_index('ix_cvd_recipes_process_mode', 'cvd_recipes', ['process_mode_id'])

    # CVD Runs
    op.create_table(
        'cvd_runs',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('run_number', sa.String(100), nullable=False, unique=True),
        sa.Column('cvd_recipe_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_recipes.id'), nullable=False),
        sa.Column('process_mode_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_process_modes.id'), nullable=False),
        sa.Column('instrument_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('sample_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('wafer_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('status', run_status_enum, nullable=False, default='queued'),
        sa.Column('start_time', sa.DateTime(timezone=True), nullable=True),
        sa.Column('end_time', sa.DateTime(timezone=True), nullable=True),
        sa.Column('duration_seconds', sa.Float, nullable=True),
        sa.Column('preflight_summary', postgresql.JSONB, nullable=True),
        sa.Column('postflight_summary', postgresql.JSONB, nullable=True),
        sa.Column('error_code', sa.String(100), nullable=True),
        sa.Column('error_message', sa.Text, nullable=True),
        sa.Column('fault_data', postgresql.JSONB, nullable=True),
        sa.Column('celery_task_id', sa.String(255), nullable=True, index=True),
        sa.Column('job_progress', sa.Float, nullable=True, default=0.0),
        sa.Column('operator_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('custom_metadata', postgresql.JSONB, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index('ix_cvd_runs_org', 'cvd_runs', ['org_id'])
    op.create_index('ix_cvd_runs_recipe', 'cvd_runs', ['cvd_recipe_id'])
    op.create_index('ix_cvd_runs_status', 'cvd_runs', ['status'])

    # CVD Telemetry
    op.create_table(
        'cvd_telemetry',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('cvd_run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_runs.id', ondelete='CASCADE'), nullable=False, index=True),
        sa.Column('ts', sa.DateTime(timezone=True), nullable=False, index=True),
        sa.Column('chamber_pressure_torr', sa.Float, nullable=True),
        sa.Column('temperature_zones_c', postgresql.JSONB, nullable=True),
        sa.Column('gas_flows_sccm', postgresql.JSONB, nullable=True),
        sa.Column('rf_power_w', sa.Float, nullable=True),
        sa.Column('rf_reflected_w', sa.Float, nullable=True),
        sa.Column('dc_bias_v', sa.Float, nullable=True),
        sa.Column('plasma_impedance_ohm', sa.Float, nullable=True),
        sa.Column('microwave_power_w', sa.Float, nullable=True),
        sa.Column('filament_temp_c', sa.Float, nullable=True),
        sa.Column('filament_current_a', sa.Float, nullable=True),
        sa.Column('laser_power_w', sa.Float, nullable=True),
        sa.Column('laser_energy_mj', sa.Float, nullable=True),
        sa.Column('qcm_rate_nm_per_s', sa.Float, nullable=True),
        sa.Column('qcm_thickness_nm', sa.Float, nullable=True),
        sa.Column('ellipsometer_thickness_nm', sa.Float, nullable=True),
        sa.Column('reflectometer_thickness_nm', sa.Float, nullable=True),
        sa.Column('deposition_rate_nm_per_min', sa.Float, nullable=True),
        sa.Column('plasma_density_proxy', sa.Float, nullable=True),
        sa.Column('rga_spectrum_uri', sa.String(500), nullable=True),
        sa.Column('oes_spectrum_uri', sa.String(500), nullable=True),
        sa.Column('other_signals', postgresql.JSONB, nullable=True),
    )
    op.create_index('ix_cvd_telemetry_run_ts', 'cvd_telemetry', ['cvd_run_id', 'ts'])

    # CVD Results
    op.create_table(
        'cvd_results',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('cvd_run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_runs.id'), nullable=False, unique=True),
        sa.Column('film_material', sa.String(100), nullable=False, index=True),
        sa.Column('thickness_mean_nm', sa.Float, nullable=True),
        sa.Column('thickness_std_nm', sa.Float, nullable=True),
        sa.Column('thickness_uniformity_pct', sa.Float, nullable=True),
        sa.Column('thickness_wiw_uniformity_pct', sa.Float, nullable=True),
        sa.Column('thickness_wtw_uniformity_pct', sa.Float, nullable=True),
        sa.Column('thickness_min_nm', sa.Float, nullable=True),
        sa.Column('thickness_max_nm', sa.Float, nullable=True),
        sa.Column('thickness_map', postgresql.JSONB, nullable=True),
        sa.Column('thickness_map_uri', sa.String(500), nullable=True),
        sa.Column('conformality_ratio', sa.Float, nullable=True),
        sa.Column('stress_mpa', sa.Float, nullable=True),
        sa.Column('stress_mpa_mean', sa.Float, nullable=True),
        sa.Column('stress_mpa_std', sa.Float, nullable=True),
        sa.Column('stress_mpa_min', sa.Float, nullable=True),
        sa.Column('stress_mpa_max', sa.Float, nullable=True),
        sa.Column('stress_type', postgresql.ENUM('TENSILE', 'COMPRESSIVE', 'MIXED', 'NEUTRAL', name='stress_type_enum', create_type=False), nullable=True, index=True),
        sa.Column('stress_measurement_method', sa.String(100), nullable=True),
        sa.Column('stress_distribution_uri', sa.String(500), nullable=True),
        sa.Column('stress_gradient_mpa_per_nm', sa.Float, nullable=True),
        sa.Column('adhesion_score', sa.Float, nullable=True),
        sa.Column('adhesion_class', postgresql.ENUM('POOR', 'MARGINAL', 'GOOD', 'EXCELLENT', name='adhesion_class_enum', create_type=False), nullable=True, index=True),
        sa.Column('adhesion_test_method', sa.String(100), nullable=True),
        sa.Column('adhesion_critical_load_n', sa.Float, nullable=True),
        sa.Column('adhesion_failure_mode', sa.String(50), nullable=True),
        sa.Column('adhesion_test_date', sa.DateTime(timezone=True), nullable=True),
        sa.Column('adhesion_notes', sa.Text, nullable=True),
        sa.Column('refractive_index', sa.Float, nullable=True),
        sa.Column('extinction_coefficient', sa.Float, nullable=True),
        sa.Column('refractive_index_spectrum', postgresql.JSONB, nullable=True),
        sa.Column('optical_bandgap_ev', sa.Float, nullable=True),
        sa.Column('roughness_ra_nm', sa.Float, nullable=True),
        sa.Column('roughness_rq_nm', sa.Float, nullable=True),
        sa.Column('roughness_rms_nm', sa.Float, nullable=True),
        sa.Column('roughness_rz_nm', sa.Float, nullable=True),
        sa.Column('roughness_measurement_method', sa.String(100), nullable=True),
        sa.Column('conformality_score', sa.Float, nullable=True),
        sa.Column('selectivity_score', sa.Float, nullable=True),
        sa.Column('step_coverage_pct', sa.Float, nullable=True),
        sa.Column('defect_density_per_cm2', sa.Float, nullable=True),
        sa.Column('density_g_cm3', sa.Float, nullable=True),
        sa.Column('hardness_gpa', sa.Float, nullable=True),
        sa.Column('resistivity_ohm_cm', sa.Float, nullable=True),
        sa.Column('crystallinity_pct', sa.Float, nullable=True),
        sa.Column('grain_size_nm', sa.Float, nullable=True),
        sa.Column('composition', postgresql.JSONB, nullable=True),
        sa.Column('vm_predictions', postgresql.JSONB, nullable=True),
        sa.Column('spc_snapshot', postgresql.JSONB, nullable=True),
        sa.Column('report_uri', sa.String(500), nullable=True),
        sa.Column('raw_data_uri', sa.String(500), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index('ix_cvd_results_org', 'cvd_results', ['org_id'])

    # CVD SPC Series
    op.create_table(
        'cvd_spc_series',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('parameter', sa.String(100), nullable=False),
        sa.Column('process_mode_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_process_modes.id'), nullable=True),
        sa.Column('instrument_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('target', sa.Float, nullable=True),
        sa.Column('ucl', sa.Float, nullable=True),
        sa.Column('lcl', sa.Float, nullable=True),
        sa.Column('usl', sa.Float, nullable=True),
        sa.Column('lsl', sa.Float, nullable=True),
        sa.Column('mean', sa.Float, nullable=True),
        sa.Column('std_dev', sa.Float, nullable=True),
        sa.Column('cp', sa.Float, nullable=True),
        sa.Column('cpk', sa.Float, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
    )
    op.create_index('ix_cvd_spc_series_org', 'cvd_spc_series', ['org_id'])

    # CVD SPC Points
    op.create_table(
        'cvd_spc_points',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('series_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_spc_series.id'), nullable=False),
        sa.Column('cvd_run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_runs.id'), nullable=True),
        sa.Column('value', sa.Float, nullable=False),
        sa.Column('ts', sa.DateTime(timezone=True), nullable=False),
        sa.Column('violation', sa.Boolean, nullable=False, default=False),
        sa.Column('violation_rules', postgresql.JSONB, nullable=True),
    )
    op.create_index('ix_cvd_spc_points_series', 'cvd_spc_points', ['series_id'])
    op.create_index('ix_cvd_spc_points_ts', 'cvd_spc_points', ['ts'])

    # CVD Control Actions (NEW - R2R Control)
    op.create_table(
        'cvd_control_actions',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_runs.id'), nullable=False, index=True),
        sa.Column('cvd_recipe_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('cvd_recipes.id'), nullable=False, index=True),
        sa.Column('controller_type', sa.String(50), nullable=False),
        sa.Column('action_type', sa.String(50), nullable=False),
        sa.Column('target_value', sa.Float, nullable=False),
        sa.Column('measured_value', sa.Float, nullable=False),
        sa.Column('error', sa.Float, nullable=False),
        sa.Column('adjustment', postgresql.JSONB, nullable=False),
        sa.Column('applied', sa.Boolean, nullable=False, default=False),
        sa.Column('applied_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('applied_to_run_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index('ix_cvd_control_actions_org', 'cvd_control_actions', ['org_id'])
    op.create_index('ix_cvd_control_actions_run', 'cvd_control_actions', ['run_id'])
    op.create_index('ix_cvd_control_actions_recipe', 'cvd_control_actions', ['cvd_recipe_id'])
    op.create_index('ix_cvd_control_actions_applied', 'cvd_control_actions', ['applied'])

    # =========================================================================
    # DIFFUSION TABLES
    # =========================================================================

    # Diffusion Furnaces
    op.create_table(
        'diffusion_furnaces',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('furnace_type', furnace_type_enum, nullable=False),
        sa.Column('manufacturer', sa.String(100), nullable=True),
        sa.Column('model', sa.String(100), nullable=True),
        sa.Column('serial_number', sa.String(100), nullable=True),
        sa.Column('tube_diameter_mm', sa.Float, nullable=True),
        sa.Column('tube_length_mm', sa.Float, nullable=True),
        sa.Column('num_temperature_zones', sa.Integer, nullable=False, default=3),
        sa.Column('max_wafer_capacity', sa.Integer, nullable=False, default=25),
        sa.Column('max_temperature_c', sa.Float, nullable=False, default=1200.0),
        sa.Column('supported_dopants', postgresql.JSONB, nullable=False),
        sa.Column('supported_sources', postgresql.JSONB, nullable=False),
        sa.Column('supported_ambients', postgresql.JSONB, nullable=False),
        sa.Column('temperature_uniformity_c', sa.Float, nullable=True),
        sa.Column('capabilities', postgresql.JSONB, nullable=True),
        sa.Column('is_active', sa.Boolean, nullable=False, default=True),
        sa.Column('last_pm_date', sa.DateTime(timezone=True), nullable=True),
        sa.Column('next_pm_date', sa.DateTime(timezone=True), nullable=True),
        sa.Column('location', sa.String(255), nullable=True),
        sa.Column('description', sa.Text, nullable=True),
        sa.Column('custom_metadata', postgresql.JSONB, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
    )
    op.create_index('ix_diffusion_furnaces_org', 'diffusion_furnaces', ['org_id'])
    op.create_index('ix_diffusion_furnaces_active', 'diffusion_furnaces', ['is_active'])

    # Diffusion Recipes
    op.create_table(
        'diffusion_recipes',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('version', sa.Integer, nullable=False, default=1),
        sa.Column('furnace_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_furnaces.id'), nullable=False),
        sa.Column('diffusion_type', diffusion_type_enum, nullable=False),
        sa.Column('dopant', dopant_type_enum, nullable=False),
        sa.Column('dopant_source', dopant_source_enum, nullable=False),
        sa.Column('target_conductivity_type', sa.String(10), nullable=False),
        sa.Column('temperature_profile', postgresql.JSONB, nullable=False),
        sa.Column('ambient_gas', ambient_gas_enum, nullable=False),
        sa.Column('flow_rate_slm', sa.Float, nullable=True),
        sa.Column('ambient_sequence', postgresql.JSONB, nullable=True),
        sa.Column('target_junction_depth_um', sa.Float, nullable=True),
        sa.Column('target_sheet_resistance_ohm_per_sq', sa.Float, nullable=True),
        sa.Column('target_dose_cm2', sa.Float, nullable=True),
        sa.Column('recipe_steps', postgresql.JSONB, nullable=False),
        sa.Column('source_temperature_c', sa.Float, nullable=True),
        sa.Column('carrier_flow_sccm', sa.Float, nullable=True),
        sa.Column('bubbler_settings', postgresql.JSONB, nullable=True),
        sa.Column('safety_hazard_level', sa.Integer, nullable=False, default=1),
        sa.Column('required_interlocks', postgresql.JSONB, nullable=True),
        sa.Column('max_time_limit_min', sa.Float, nullable=True),
        sa.Column('status', sa.String(50), nullable=False, default='draft'),
        sa.Column('approval_date', sa.DateTime(timezone=True), nullable=True),
        sa.Column('approved_by_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('description', sa.Text, nullable=True),
        sa.Column('custom_metadata', postgresql.JSONB, nullable=True),
        sa.Column('created_by_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
    )
    op.create_index('ix_diffusion_recipes_org', 'diffusion_recipes', ['org_id'])
    op.create_index('ix_diffusion_recipes_furnace', 'diffusion_recipes', ['furnace_id'])

    # Diffusion Runs
    op.create_table(
        'diffusion_runs',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('run_number', sa.String(100), nullable=False, unique=True),
        sa.Column('recipe_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_recipes.id'), nullable=False),
        sa.Column('furnace_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_furnaces.id'), nullable=False),
        sa.Column('lot_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('wafer_ids', postgresql.JSONB, nullable=False),
        sa.Column('wafer_count', sa.Integer, nullable=False),
        sa.Column('boat_position_map', postgresql.JSONB, nullable=True),
        sa.Column('status', run_status_enum, nullable=False, default='queued'),
        sa.Column('start_time', sa.DateTime(timezone=True), nullable=True),
        sa.Column('end_time', sa.DateTime(timezone=True), nullable=True),
        sa.Column('duration_seconds', sa.Float, nullable=True),
        sa.Column('actual_peak_temp_c', sa.Float, nullable=True),
        sa.Column('actual_time_at_temp_min', sa.Float, nullable=True),
        sa.Column('actual_ambient', sa.String(50), nullable=True),
        sa.Column('preflight_summary', postgresql.JSONB, nullable=True),
        sa.Column('postflight_summary', postgresql.JSONB, nullable=True),
        sa.Column('error_code', sa.String(100), nullable=True),
        sa.Column('error_message', sa.Text, nullable=True),
        sa.Column('fault_data', postgresql.JSONB, nullable=True),
        sa.Column('celery_task_id', sa.String(255), nullable=True, index=True),
        sa.Column('job_progress', sa.Float, nullable=True, default=0.0),
        sa.Column('operator_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('notes', sa.Text, nullable=True),
        sa.Column('custom_metadata', postgresql.JSONB, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index('ix_diffusion_runs_org', 'diffusion_runs', ['org_id'])
    op.create_index('ix_diffusion_runs_recipe', 'diffusion_runs', ['recipe_id'])
    op.create_index('ix_diffusion_runs_status', 'diffusion_runs', ['status'])

    # Diffusion Telemetry
    op.create_table(
        'diffusion_telemetry',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_runs.id', ondelete='CASCADE'), nullable=False, index=True),
        sa.Column('ts', sa.DateTime(timezone=True), nullable=False, index=True),
        sa.Column('temperature_zones_c', postgresql.JSONB, nullable=False),
        sa.Column('temperature_setpoint_c', sa.Float, nullable=True),
        sa.Column('temperature_deviation_c', sa.Float, nullable=True),
        sa.Column('ambient_gas', sa.String(50), nullable=True),
        sa.Column('flow_rate_slm', sa.Float, nullable=True),
        sa.Column('flow_rate_setpoint_slm', sa.Float, nullable=True),
        sa.Column('chamber_pressure_torr', sa.Float, nullable=True),
        sa.Column('source_temperature_c', sa.Float, nullable=True),
        sa.Column('carrier_flow_sccm', sa.Float, nullable=True),
        sa.Column('bubbler_pressure_torr', sa.Float, nullable=True),
        sa.Column('boat_position_mm', sa.Float, nullable=True),
        sa.Column('heating_rate_c_per_min', sa.Float, nullable=True),
        sa.Column('time_at_temperature_min', sa.Float, nullable=True),
        sa.Column('pid_output_pct', postgresql.JSONB, nullable=True),
        sa.Column('other_signals', postgresql.JSONB, nullable=True),
    )
    op.create_index('ix_diffusion_telemetry_run_ts', 'diffusion_telemetry', ['run_id', 'ts'])

    # Diffusion Results
    op.create_table(
        'diffusion_results',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_runs.id'), nullable=False, index=True),
        sa.Column('wafer_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('sheet_resistance_ohm_per_sq', sa.Float, nullable=True),
        sa.Column('sheet_resistance_std_pct', sa.Float, nullable=True),
        sa.Column('sheet_resistance_uniformity_pct', sa.Float, nullable=True),
        sa.Column('sheet_resistance_map', postgresql.JSONB, nullable=True),
        sa.Column('junction_depth_um', sa.Float, nullable=True),
        sa.Column('junction_depth_std_um', sa.Float, nullable=True),
        sa.Column('surface_concentration_cm3', sa.Float, nullable=True),
        sa.Column('peak_concentration_cm3', sa.Float, nullable=True),
        sa.Column('dose_cm2', sa.Float, nullable=True),
        sa.Column('dopant_profile_uri', sa.String(500), nullable=True),
        sa.Column('uniformity_score', sa.Float, nullable=True),
        sa.Column('defect_count', sa.Integer, nullable=True),
        sa.Column('pass_fail', sa.Boolean, nullable=True),
        sa.Column('four_point_probe_data', postgresql.JSONB, nullable=True),
        sa.Column('cv_measurements', postgresql.JSONB, nullable=True),
        sa.Column('vm_predictions', postgresql.JSONB, nullable=True),
        sa.Column('spc_snapshot', postgresql.JSONB, nullable=True),
        sa.Column('report_uri', sa.String(500), nullable=True),
        sa.Column('raw_data_uri', sa.String(500), nullable=True),
        sa.Column('measurement_timestamp', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index('ix_diffusion_results_org', 'diffusion_results', ['org_id'])
    op.create_index('ix_diffusion_results_wafer', 'diffusion_results', ['wafer_id'])

    # Diffusion SPC Series
    op.create_table(
        'diffusion_spc_series',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('parameter', sa.String(100), nullable=False),
        sa.Column('recipe_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_recipes.id'), nullable=True),
        sa.Column('furnace_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_furnaces.id'), nullable=True),
        sa.Column('target', sa.Float, nullable=True),
        sa.Column('ucl', sa.Float, nullable=True),
        sa.Column('lcl', sa.Float, nullable=True),
        sa.Column('usl', sa.Float, nullable=True),
        sa.Column('lsl', sa.Float, nullable=True),
        sa.Column('mean', sa.Float, nullable=True),
        sa.Column('std_dev', sa.Float, nullable=True),
        sa.Column('cp', sa.Float, nullable=True),
        sa.Column('cpk', sa.Float, nullable=True),
        sa.Column('is_active', sa.Boolean, nullable=False, default=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
    )
    op.create_index('ix_diffusion_spc_series_org', 'diffusion_spc_series', ['org_id'])

    # Diffusion SPC Points
    op.create_table(
        'diffusion_spc_points',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('series_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_spc_series.id'), nullable=False),
        sa.Column('run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('diffusion_runs.id'), nullable=True),
        sa.Column('value', sa.Float, nullable=False),
        sa.Column('ts', sa.DateTime(timezone=True), nullable=False),
        sa.Column('violation', sa.Boolean, nullable=False, default=False),
        sa.Column('violation_rules', postgresql.JSONB, nullable=True),
    )
    op.create_index('ix_diffusion_spc_points_series', 'diffusion_spc_points', ['series_id'])
    op.create_index('ix_diffusion_spc_points_ts', 'diffusion_spc_points', ['ts'])

    # =========================================================================
    # OXIDATION TABLES
    # =========================================================================

    # Oxidation Furnaces
    op.create_table(
        'oxidation_furnaces',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('furnace_type', oxidation_furnace_type_enum, nullable=False),
        sa.Column('manufacturer', sa.String(100), nullable=True),
        sa.Column('model', sa.String(100), nullable=True),
        sa.Column('serial_number', sa.String(100), nullable=True),
        sa.Column('tube_diameter_mm', sa.Float, nullable=True),
        sa.Column('tube_length_mm', sa.Float, nullable=True),
        sa.Column('num_temperature_zones', sa.Integer, default=1),
        sa.Column('max_temperature_c', sa.Float, nullable=False),
        sa.Column('max_wafer_capacity', sa.Integer, nullable=False),
        sa.Column('supports_dry_oxidation', sa.Boolean, default=True),
        sa.Column('supports_wet_oxidation', sa.Boolean, default=False),
        sa.Column('supports_steam_oxidation', sa.Boolean, default=False),
        sa.Column('supports_pyrogenic', sa.Boolean, default=False),
        sa.Column('is_active', sa.Boolean, default=True),
        sa.Column('is_calibrated', sa.Boolean, default=True),
        sa.Column('last_pm_date', sa.DateTime(timezone=True), nullable=True),
        sa.Column('next_pm_date', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
        sa.Column('metadata_json', postgresql.JSONB, nullable=True),
    )
    op.create_index('ix_oxidation_furnaces_org', 'oxidation_furnaces', ['org_id'])
    op.create_index('ix_oxidation_furnaces_active', 'oxidation_furnaces', ['is_active'])

    # Oxidation Recipes
    op.create_table(
        'oxidation_recipes',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('furnace_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('oxidation_furnaces.id'), nullable=False),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('description', sa.Text, nullable=True),
        sa.Column('oxidation_type', oxidation_type_enum, nullable=False),
        sa.Column('application', oxide_application_enum, nullable=True),
        sa.Column('temperature_c', sa.Float, nullable=False),
        sa.Column('time_minutes', sa.Float, nullable=False),
        sa.Column('ramp_rate_c_per_min', sa.Float, default=10.0),
        sa.Column('o2_flow_sccm', sa.Float, default=0.0),
        sa.Column('n2_flow_sccm', sa.Float, default=0.0),
        sa.Column('h2_flow_sccm', sa.Float, default=0.0),
        sa.Column('target_thickness_nm', sa.Float, nullable=True),
        sa.Column('thickness_tolerance_nm', sa.Float, nullable=True),
        sa.Column('status', sa.String(50), default='DRAFT'),
        sa.Column('version', sa.String(50), default='1.0'),
        sa.Column('run_count', sa.Integer, default=0),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
        sa.Column('created_by', sa.String(255), nullable=True),
        sa.Column('notes', sa.Text, nullable=True),
    )
    op.create_index('ix_oxidation_recipes_org', 'oxidation_recipes', ['org_id'])
    op.create_index('ix_oxidation_recipes_furnace', 'oxidation_recipes', ['furnace_id'])

    # Oxidation Runs
    op.create_table(
        'oxidation_runs',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('furnace_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('oxidation_furnaces.id'), nullable=False),
        sa.Column('recipe_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('oxidation_recipes.id'), nullable=False),
        sa.Column('run_number', sa.String(100), nullable=True, index=True),
        sa.Column('lot_id', sa.String(100), nullable=True),
        sa.Column('wafer_ids', postgresql.JSONB, default=[]),
        sa.Column('status', oxidation_run_status_enum, default='queued', nullable=False, index=True),
        sa.Column('queued_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('actual_temperature_c', sa.Float, nullable=True),
        sa.Column('actual_time_minutes', sa.Float, nullable=True),
        sa.Column('actual_thickness_nm', sa.Float, nullable=True),
        sa.Column('measured_thickness_nm', sa.Float, nullable=True),
        sa.Column('thickness_uniformity_percent', sa.Float, nullable=True),
        sa.Column('refractive_index', sa.Float, nullable=True),
        sa.Column('job_id', sa.String(255), nullable=True),
        sa.Column('job_progress', sa.Float, default=0.0),
        sa.Column('error_message', sa.Text, nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
        sa.Column('operator', sa.String(255), nullable=True),
        sa.Column('notes', sa.Text, nullable=True),
    )
    op.create_index('ix_oxidation_runs_org', 'oxidation_runs', ['org_id'])
    op.create_index('ix_oxidation_runs_recipe', 'oxidation_runs', ['recipe_id'])

    # Oxidation Results
    op.create_table(
        'oxidation_results',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('run_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('oxidation_runs.id'), nullable=False),
        sa.Column('org_id', postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column('wafer_id', sa.String(100), nullable=False),
        sa.Column('measurement_type', sa.String(50), nullable=False),
        sa.Column('thickness_nm', sa.Float, nullable=False),
        sa.Column('thickness_std_dev', sa.Float, nullable=True),
        sa.Column('uniformity_percent', sa.Float, nullable=True),
        sa.Column('refractive_index', sa.Float, nullable=True),
        sa.Column('extinction_coefficient', sa.Float, nullable=True),
        sa.Column('breakdown_voltage_v', sa.Float, nullable=True),
        sa.Column('dielectric_constant', sa.Float, nullable=True),
        sa.Column('interface_state_density', sa.Float, nullable=True),
        sa.Column('measurement_points', postgresql.JSONB, nullable=True),
        sa.Column('measured_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('measured_by', sa.String(255), nullable=True),
        sa.Column('equipment_id', sa.String(100), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('notes', sa.Text, nullable=True),
    )
    op.create_index('ix_oxidation_results_org', 'oxidation_results', ['org_id'])
    op.create_index('ix_oxidation_results_run', 'oxidation_results', ['run_id'])
    op.create_index('ix_oxidation_results_wafer', 'oxidation_results', ['wafer_id'])


def downgrade():
    """Remove CVD, Diffusion, and Oxidation tables"""

    # Drop Oxidation tables
    op.drop_table('oxidation_results')
    op.drop_table('oxidation_runs')
    op.drop_table('oxidation_recipes')
    op.drop_table('oxidation_furnaces')

    # Drop Diffusion tables
    op.drop_table('diffusion_spc_points')
    op.drop_table('diffusion_spc_series')
    op.drop_table('diffusion_results')
    op.drop_table('diffusion_telemetry')
    op.drop_table('diffusion_runs')
    op.drop_table('diffusion_recipes')
    op.drop_table('diffusion_furnaces')

    # Drop CVD tables
    op.drop_table('cvd_control_actions')
    op.drop_table('cvd_spc_points')
    op.drop_table('cvd_spc_series')
    op.drop_table('cvd_results')
    op.drop_table('cvd_telemetry')
    op.drop_table('cvd_runs')
    op.drop_table('cvd_recipes')
    op.drop_table('cvd_process_modes')

    # Drop Enums
    op.execute('DROP TYPE IF EXISTS oxidation_run_status_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS oxide_application_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS oxidation_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS oxidation_furnace_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS ambient_gas_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS dopant_source_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS diffusion_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS dopant_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS furnace_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS run_status_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS chemistry_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS reactor_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS energy_mode_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS pressure_mode_enum CASCADE')
