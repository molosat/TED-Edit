"""Classic page inventory; the pane builds and binds these rows lazily.

Presentation and widget ids belong here; controllers and widget systems own behavior.
"""

from dataclasses import dataclass, replace

from .template_rectangles import ControlTemplate, DIALOGS

from ...controllers.terrain import HEIGHT_TOOLS, SHAPE_TOOLS, STAMP_TOOL

CINEMATIC_PAGE_ID = "cinematics"


@dataclass(frozen=True)
class Row:
    key: str = ""
    label: str = ""
    widget_id: str = ""
    show_when: frozenset[str] | None = None
    bind_by_tool: tuple[tuple[str, str], ...] = ()
    # band groups horizontal columns; band_title supplies their optional heading.
    band: str = ""
    # Self-labelled controls can suppress the separate form caption.
    show_label: bool = True
    # A section frames this row inside a named subgroup.
    section: str = ""
    band_title: str = ""
    # Aggregate editors declare the schema surfaces they render internally.
    editor_keys: tuple[str, ...] = ()
    control_id: int | None = None
    template_extra: bool = False


@dataclass(frozen=True)
class Group:
    label: str
    rows: tuple[Row, ...]
    advanced: bool = False
    show_when: frozenset[str] | None = None


@dataclass(frozen=True)
class Page:
    id: str
    label: str
    tools: tuple[str, ...]
    groups: tuple[Group, ...]
    land_only: bool = False
    controllers: tuple[str, ...] = ()
    source: str = ""
    dialog_id: int = 0


HEIGHT_BRUSH_TOOLS: frozenset[str] = frozenset(HEIGHT_TOOLS)
HEIGHT_AND_PASSABILITY: frozenset[str] = HEIGHT_BRUSH_TOOLS | {"Paint passability"}
TEXTURE_TOOLS: frozenset[str] = frozenset(("Paint texture", "Paint passability"))
TEXTURE_DRAW: frozenset[str] = frozenset(("Paint texture",))
PASSABILITY_DRAW: frozenset[str] = frozenset(("Paint passability",))
HEIGHT_SHAPE_BINDINGS: tuple[tuple[str, str], ...] = (
    *((tool, "height.shape") for tool in HEIGHT_TOOLS),
    ("Paint passability", "passability.shape"),
)
HEIGHT_RADIUS_BINDINGS: tuple[tuple[str, str], ...] = (
    *((tool, "height.radius") for tool in HEIGHT_TOOLS),
    ("Paint passability", "passability.radius"),
)

# SS sections 6.12 to 6.19 order Events before the scalar tracks.
CINEMATIC_TRACK_TABS: tuple[tuple[str, int | None], ...] = (
    ("Camera", 0), ("Target", 1), ("Events", None), ("FOV", 2),
    ("Roll", 3), ("Shake", 6), ("Fog", 8),
)

# Field rows bind through their existing aggregate editor key, never a new setting.
PAGES: tuple[Page, ...] = (
    Page("texture", "Texture", ("Paint texture", "Paint passability", "Measure"), (
        Group("Texture Set", (
            Row("texture.slot", "Texture slot", "slot_grid", show_label=False, control_id=1008),
            Row("materials.load", "Load", band="material_set", control_id=1082),
            Row("materials.save", "Save", band="material_set", control_id=1083),
        )),
        Group("Material Settings", (
            Row("texture.layer_material", "Texture Path:", "field:terrain.layer_color", control_id=1032),
            Row("texture.layer_material", "Bump Texture:", "field:terrain.layer_normal", control_id=1036),
            Row("texture.layer_material", "Surface Type:", "field:terrain.layer_surface_type", control_id=1018),
            Row("texture.layer_material", "Material Diffuse Color :", "field:terrain.layer_diffuse", control_id=1029),
            Row("texture.layer_material", "Material Specular Color :", "field:terrain.layer_specular", control_id=1031),
            Row("texture.layer_material", "Material Shininess :", "field:terrain.layer_shininess", control_id=1063),
            Row("texture.layer_material", "Texture Scale :", "field:terrain.layer_texture_scale", control_id=1064),
            Row("texture.layer_material", "Z Angle:", "field:terrain.layer_z_angle", control_id=1066),
            Row("texture.layer_material", "Tilt Angle:", "field:terrain.layer_tilt_angle", control_id=1067),
            Row("texture.layer_material", "Lock Settings", "field:terrain.layer_lock", control_id=1013),
            Row("texture.layer_material", "Hard Edge", "field:terrain.layer_hard_edge", control_id=1016),
            Row("texture.layer_material", "Hole", "field:terrain.layer_hole", control_id=1019),
        )),
        Group("Brush Style", (
            Row("texture.shape", "Brush Style", "texture_brush_style", TEXTURE_TOOLS,
                (("Paint texture", "texture.shape"), ("Paint passability", "passability.shape")), show_label=False, control_id=1014, editor_keys=("texture.original_style", "texture.passability_code")),
            Row("texture.radius", "Brush Radius :", show_when=TEXTURE_TOOLS,
                bind_by_tool=(("Paint texture", "texture.radius"), ("Paint passability", "passability.radius")), control_id=1070),
            Row("passability.code", "TerrainPassability :", show_when=TEXTURE_TOOLS, control_id=1017),
            Row("texture.strength", "Strength", show_when=TEXTURE_DRAW),
            Row("texture.falloff", "Falloff", show_when=TEXTURE_DRAW),
        )),
        Group("Advanced", (
            Row("texture.mode", show_when=TEXTURE_DRAW),
            Row("passability.mode", show_when=PASSABILITY_DRAW),
            Row("texture.slot", "Slot search", "texture_slot_search"),
            Row("texture.slot_from"), Row("texture.slot_to"), Row("texture.slot_scope"), Row("texture.slot_usage"),
            Row("texture.replace_slot"), Row("texture.swap_slots"), Row("texture.clear_unused"),
            Row("texture.mask_height_min", show_when=TEXTURE_DRAW),
            Row("texture.mask_height_max", show_when=TEXTURE_DRAW),
            Row("texture.mask_slope_min", show_when=TEXTURE_DRAW),
            Row("texture.mask_slope_max", show_when=TEXTURE_DRAW),
            Row("texture.mask_slots", show_when=TEXTURE_DRAW),
            Row("texture.mask_codes", show_when=TEXTURE_DRAW),
            Row("texture.mask_zones", show_when=TEXTURE_DRAW),
            Row("texture.mask_polygon", show_when=TEXTURE_DRAW),
            Row("texture.mask_invert", show_when=TEXTURE_DRAW),
            Row("texture.mask_polygon_draw", show_when=TEXTURE_DRAW),
            Row("texture.mask_polygon_clear", show_when=TEXTURE_DRAW),
            Row("passability.mask_height_min", show_when=PASSABILITY_DRAW),
            Row("passability.mask_height_max", show_when=PASSABILITY_DRAW),
            Row("passability.mask_slope_min", show_when=PASSABILITY_DRAW),
            Row("passability.mask_slope_max", show_when=PASSABILITY_DRAW),
            Row("passability.mask_slots", show_when=PASSABILITY_DRAW),
            Row("passability.mask_codes", show_when=PASSABILITY_DRAW),
            Row("passability.mask_zones", show_when=PASSABILITY_DRAW),
            Row("passability.mask_polygon", show_when=PASSABILITY_DRAW),
            Row("passability.mask_invert", show_when=PASSABILITY_DRAW),
            Row("passability.mask_polygon_draw", show_when=PASSABILITY_DRAW),
            Row("passability.mask_polygon_clear", show_when=PASSABILITY_DRAW),
            Row("texture.cadence", show_when=TEXTURE_DRAW),
            Row("texture.preset", show_when=TEXTURE_DRAW),
            Row("passability.preset", show_when=PASSABILITY_DRAW),
            Row("session.mirror"), Row("passability.reset_slopes"),
        ), advanced=True),
    ), land_only=True, controllers=("texture", "passability"), source="SS §6.3; REF:40_mode_texture.png, 41_texture_panel_widened.png", dialog_id=143),
    Page("height", "Height", (*HEIGHT_TOOLS, *SHAPE_TOOLS, "Paint passability", "Measure"), (
        Group("Brush Style", (
            Row("height.operation", "Operation", "height_operation", control_id=1014, editor_keys=("height.original_style", "height.passability_code")),
            Row("height.shape", "Shape", show_when=HEIGHT_AND_PASSABILITY, bind_by_tool=HEIGHT_SHAPE_BINDINGS),
        )),
        Group("Height Brush Settings", (
            Row("height.radius", "Radius:", show_when=HEIGHT_AND_PASSABILITY, bind_by_tool=HEIGHT_RADIUS_BINDINGS, control_id=1070),
            Row("height.strength", "Intensity:", show_when=HEIGHT_BRUSH_TOOLS - frozenset(("Set height",)), control_id=1011),
            Row("height.smooth_weight", "Smooth Weight:", control_id=1008),
            Row("passability.code", "Terrain Passability :", show_when=HEIGHT_AND_PASSABILITY, control_id=1017),
            Row("height.falloff", "Falloff", show_when=HEIGHT_BRUSH_TOOLS),
            Row("height.cadence"),
            Row("height.target", "Terrain Level:", show_when=frozenset(("Set height",)), control_id=1011),
            Row("height.seed", "Noise seed", show_when=frozenset(("Noise",))),
        )),
        Group("Terrace", (
            Row("height.terrace_step"), Row("height.terrace_jitter"), Row("height.terrace_corner"),
            Row("height.terrace_seed"), Row("height.terrace_reroll"),
        ), show_when=frozenset(("Terrace",))),
        Group("Ramp", (
            Row("shape.ramp_width"), Row("shape.ramp_side_falloff"), Row("shape.ramp_profile"),
            Row("shape.ramp_ends"), Row("shape.ramp_h0"), Row("shape.ramp_h1"), Row("shape.keep_walkable"),
            Row("shape.update_passability"), Row("shape.apply"), Row("shape.cancel"),
        ), show_when=frozenset(("Ramp",))),
        Group("Plateau", (
            Row("shape.plateau_target_mode"), Row("shape.plateau_target"), Row("shape.plateau_tiers"),
            Row("shape.plateau_border"), Row("shape.plateau_mode"), Row("shape.update_passability"),
            Row("shape.apply"), Row("shape.cancel"),
        ), show_when=frozenset(("Plateau",))),
        Group(STAMP_TOOL, (
            Row("shape.stamp_shape"), Row("shape.stamp_radius"), Row("shape.stamp_height"),
            Row("shape.stamp_rim_height"), Row("shape.stamp_rim_width"), Row("shape.stamp_top"),
            Row("shape.stamp_cliff"), Row("shape.stamp_cliff_note", show_label=False), Row("shape.stamp_falloff"),
            Row("shape.stamp_roughness"), Row("shape.stamp_seed"), Row("shape.stamp_blend"), Row("shape.stamp_angle"),
        ), show_when=frozenset((STAMP_TOOL,))),
        Group("Protect", (
            Row("protect.regions"), Row("protect.draw"), Row("protect.delete"), Row("protect.clear", "Delete all"),
        ), show_when=frozenset(("Protect",))),
        Group("Path", (
            Row("paths.paths"), Row("paths.preset"), Row("paths.kind"), Row("paths.width"), Row("paths.bank"),
            Row("paths.grade"), Row("paths.smoothing"), Row("paths.end_height"), Row("paths.carve"),
            Row("paths.texture"), Row("paths.texture_slot"), Row("paths.texture_width"), Row("paths.track"),
            Row("paths.passability"), Row("paths.side"), Row("paths.height"), Row("paths.face_width"),
            Row("paths.top_width"), Row("paths.impassable"), Row("paths.new"), Row("paths.store", "Add"),
            Row("paths.delete"), Row("paths.apply"), Row("paths.cancel"),
        ), show_when=frozenset(("Path",))),
        Group("Water Settings", (Row("height.water_table_height", "Water Table Height", control_id=1012),)),
        Group("Height Map", (
            Row("height.height_min", "Min:", control_id=1009), Row("height.height_max", "Max:", control_id=1010),
            Row("height.recompute", "Recompute Height Map", control_id=1135),
            Row(widget_id="height_preview", show_label=False, control_id=1134), Row("height.load_png", "Load", control_id=1132),
            Row("height.export_png", "Save As", control_id=1133),
        )),
        Group("Advanced", (
            Row("height.flatten_source"), Row("height.lower_water"), Row("height.build_up"),
            Row("height.round_step"), Row("height.round_scope"), Row("height.round"),
            Row("height.tip_enabled"), Row("height.tip_angle"), Row("height.tip_once"), Row("height.load_tip"),
            Row("height.mask_height_min"), Row("height.mask_height_max"),
            Row("height.mask_slope_min"), Row("height.mask_slope_max"), Row("height.mask_slots"),
            Row("height.mask_codes"), Row("height.mask_zones"), Row("height.mask_polygon"),
            Row("height.mask_invert"), Row("height.mask_polygon_draw"), Row("height.mask_polygon_clear"),
            Row("height.preset"), Row("session.mirror"), Row("measure.tool"),
            Row("measure.segments", show_when=frozenset({"Measure"})),
            Row("measure.clear", show_when=frozenset({"Measure"})),
        ), advanced=True),
    ), land_only=True, controllers=("height", "shape", "protect", "paths", "measure", "passability"), source="SS §6.4; REF:71b_height_panel.png, 40_mode_height.png", dialog_id=132),
    Page("water", "Water", ("Water", "Measure"), (
        Group("Water Settings", (
            Row("water.table_height", "Water Table Height", control_id=1012), Row("water.render_mode", "Render Mode", control_id=1147),
            Row("water.opacity", "Opacity", control_id=1013), Row("water.fallback_opacity", "Fallback Opacity", control_id=1024),
            Row("water.edge_fade_depth", "Edge Fade Depth", control_id=1025), Row("water.edge_fade_opacity", "Edge Fade Opacity", control_id=1026),
            Row("water.reflection_distortion", "Reflection Distortion", control_id=1014),
            Row("water.refraction_distortion", "Refraction Distortion", control_id=1015),
        )),
        Group("Texture/Color", (
            Row("environment.fields", "Sky Color", "field:env.water_sky_color", control_id=1160),
            Row("water.color_1", "Water Color 1", control_id=1158), Row("water.color_2", "Water Color 2", control_id=1078),
            Row("water.bump_high", "Water Texture 1", control_id=1159), Row("water.bump_low", "Water Texture 2", control_id=1033),
            Row("water.texture_2", "Water Texture 3", control_id=1034),
        )),
        Group("Behavior", (
            Row("water.bump_scroll_size", "Size", control_id=1016), Row("water.bump_scroll_tilt", "Tilt Angle", control_id=1017),
            Row("water.bump_scroll_velocity", "Velocity", control_id=1018), Row("water.bump_scroll_direction", "Direction", control_id=1019),
            Row("water.water_scroll_size", "Size", control_id=1020), Row("water.water_scroll_tilt", "Tilt Angle", control_id=1021),
            Row("water.water_scroll_velocity", "Velocity", control_id=1022), Row("water.water_scroll_direction", "Direction", control_id=1023),
        )),
    ), land_only=True, controllers=("water",), source="SS §6.5; REF:M_water_panel.png", dialog_id=146),
    Page("environment", "Nature", ("Environment",), (
        Group("Environment Settings", (
            Row(label="View By Weather Type", widget_id="environment_filter", control_id=1118),
            Row(label="View All", widget_id="environment_filter", control_id=1119),
            Row(label="Available", widget_id="environment_available", control_id=1099), Row("environment.add", "Add", control_id=1084),
            Row("environment.remove", "Remove", control_id=1089), Row("environment.environment", "Current", control_id=1095),
            Row("environment.fields", "Weather", "field:env.weather", control_id=1103),
            Row("environment.fields", "Intensity", "field:env.sun_intensity", band="Sun Settings", band_title="Sun Settings", control_id=1008),
            Row("environment.fields", "Z Angle", "field:env.sun_z", band="Sun Settings", control_id=1009),
            Row("environment.fields", "Tilt Angle", "field:env.sun_tilt", band="Sun Settings", control_id=1010),
            Row("environment.fields", "Ambient Color", "field:env.sun_ambient", control_id=1074),
            Row("environment.fields", "Specular Color", "field:env.sun_specular", control_id=1076),
            Row("environment.fields", "Diffuse Color", "field:env.sun_diffuse", control_id=1075),
            Row("environment.fields", "Shadow Color:", "field:env.shadow_color", control_id=1079),
            Row("environment.fields", "Fog Start", "field:env.fog_start", control_id=1017),
            Row("environment.fields", "Fog End", "field:env.fog_end", control_id=1018),
            Row("environment.fields", "Fog Color", "field:env.fog_color", control_id=1057),
            Row("environment.fields", "Fog Enabled", "field:env.fog_enabled", control_id=1098),
            Row("environment.force_fill", "Force Fill Light Alignment", control_id=1085),
            Row("environment.fields", "Weather", "field:env.weather_scenario", section="Weather Scenario", control_id=1097),
        )),
        Group("Fill Light Settings", (
            Row("environment.fields", "Intensity 1", "field:env.fill1_intensity", band="fill1", control_id=1011),
            Row("environment.fields", "Z Angle 1", "field:env.fill1_z", band="fill1", control_id=1012),
            Row("environment.fields", "Tilt Angle 1", "field:env.fill1_tilt", band="fill1", control_id=1013),
            Row("environment.fields", "Diffuse Color", "field:env.fill1_diffuse", control_id=1077),
            Row("environment.mirror_sun", "Mirror Sun", control_id=1183),
            Row("environment.fields", "Intensity 2", "field:env.fill2_intensity", band="fill2", control_id=1014),
            Row("environment.fields", "Z Angle 2", "field:env.fill2_z", band="fill2", control_id=1015),
            Row("environment.fields", "Tilt Angle 2", "field:env.fill2_tilt", band="fill2", control_id=1016),
            Row("environment.fields", "Diffuse Color:", "field:env.fill2_diffuse", control_id=1078),
        )),
        Group("Sky Dome", (
            Row("environment.fields", "Dome1", "field:env.skydome_primary", control_id=1105),
            Row("environment.fields", "Z", "field:env.dome1_z", band="dome1", band_title="Angles", control_id=1024),
            Row("environment.fields", "Tilt", "field:env.dome1_tilt", band="dome1", control_id=1025),
            Row("environment.fields", "Dome2", "field:env.skydome_secondary", control_id=1106),
            Row("environment.fields", "Z", "field:env.dome2_z", band="dome2", band_title="Angles", control_id=1028),
            Row("environment.fields", "Tilt", "field:env.dome2_tilt", band="dome2", control_id=1029),
        )),
        Group("Weather Settings", (
            Row("environment.fields", "Heading", "field:env.wind_heading", band="Wind Settings", band_title="Wind Settings", control_id=1022),
            Row("environment.fields", "Speed", "field:env.wind_speed", band="Wind Settings", control_id=1023),
            Row("environment.fields", "Size", "field:env.wind_size", band="Cloud Settings", band_title="Cloud Settings", control_id=1019),
            Row("environment.fields", "Speed", "field:env.wind_speed2", band="Cloud Settings", control_id=1021),
            Row("environment.fields", "Cloud Texture", "field:env.cloud_texture", control_id=1045),
        )),
        Group("Bloom", (
            Row("environment.fields", "Cutoff", "field:env.weather_cutoff", control_id=1020),
            Row("environment.fields", "Strength", "field:env.bloom_strength", control_id=1030),
            Row("environment.fields", "Size", "field:env.bloom_size", control_id=1033),
        )),
        Group("Environment Set Operations", (
            Row("environment.save", "Save", control_id=1100), Row("environment.load", "Load", control_id=1101), Row("environment.merge", "Merge", control_id=1102),
        )),
        Group("Advanced", (
            Row("environment.fields", "Name", "field:env.name"),
            Row("environment.fields", "Unknown 0x21", "field:env.unknown_0x21"),
            Row("environment.fields", "Constant 0x1b", "field:env.const_0x1b"),
            Row("environment.fields", "Constant 0x1c", "field:env.const_0x1c"),
            Row("environment.fields", "Cloud texture", "field:terrain.cloud_texture"), Row("environment.targets"),
        ), advanced=True),
    ), controllers=("environment",), source="SS §6.6; REF:M_nature_panel.png, M_nature_panel_scrolled.png", dialog_id=134),
    Page("objects", "Objects", ("Select", "Place"), (
        Group("Add Object", (
            Row("objects.type_search", "Filter"), Row("objects.placement_type", "Object Types", "object_type_tree", control_id=1049),
            Row("objects.add_list", "Add List", "object_add_list", control_id=1052), Row("objects.clear_add_list", "Clear Object List", control_id=1131),
        )),
        Group("Preview", (Row(label="Preview", widget_id="object_preview", show_label=False, control_id=1017),)),
        Group("Object Add Tools", (
            Row("objects.mode", "Mode", "object_mode"), Row("objects.scatter_radius", "Scatter Radius", control_id=1015),
            Row("objects.scatter_rate", "Objects per second", control_id=1014), Row("objects.spacing", "Spacing", control_id=1016),
            Row("objects.cell_snap", "Cell Snap", control_id=1085), Row("objects.random_angle", "Random Angle", control_id=1090),
        )),
        Group("Selected Object", (Row("objects.properties", widget_id="object_properties", show_label=False),)),
        Group("Advanced", (
            Row("objects.relative_edit"), Row("objects.spline_types"), Row("objects.spline_interval"),
            Row("objects.spline_jitter_along"), Row("objects.spline_jitter_across"), Row("objects.spline_heading"),
            Row("objects.spline_heading_offset"), Row("objects.spline_skip_occupied"),
            Row("objects.spline_fixed_height"), Row("objects.spline_height"), Row("objects.spline_seed"),
            Row("objects.spline_edit"), Row("objects.spline_apply"), Row("objects.spline_reroll"),
            Row("objects.spline_cancel"), Row("objects.spline_detach"),
            Row("objects.scatter_fill"), Row("objects.scatter_density"), Row("objects.scatter_spacing"),
            Row("objects.scatter_random_heading"), Row("objects.scatter_max_slope"),
            Row("objects.scatter_height_min"), Row("objects.scatter_height_max"), Row("objects.scatter_codes"),
            Row("objects.scatter_skip_occupied"), Row("objects.scatter_seed"), Row("objects.scatter_depth"),
            Row("objects.scatter_z_min"), Row("objects.scatter_z_max"), Row("objects.scatter_shape"),
            Row("objects.scatter_ring_inner"), Row("objects.field_apply"), Row("objects.field_cancel"),
            Row("objects.reapply_scatter"), Row("objects.reroll_seed"), Row("objects.z_spread_50"),
            Row("objects.palette"), Row("objects.palette_name"), Row("objects.palette_load"),
            Row("objects.palette_add"), Row("objects.palette_remove"), Row("objects.palette_clear"),
            Row("objects.select_shape"), Row("objects.align_axis"), Row("objects.align_to"),
            Row("objects.circle_radius"), Row("objects.circle_start"), Row("objects.circle_facing"),
            Row("objects.grid_columns"), Row("objects.grid_spacing"), Row("objects.snap_step"),
            Row("objects.raise_offset"), Row("objects.align"), Row("objects.distribute"),
            Row("objects.arrange_circle"), Row("objects.arrange_grid"), Row("objects.snap_headings"),
            Row("objects.face_point"), Row("objects.drop_to_terrain"), Row("objects.raise_by"),
            Row("prefabs.prefab"), Row("prefabs.save"), Row("prefabs.place"), Row("prefabs.cancel"),
            Row("prefabs.rotate_quarter"), Row("prefabs.rename"), Row("prefabs.delete"),
            Row("favourites.pin"), Row("favourites.unpin"), Row("objects.place_at_centre"),
        ), advanced=True),
    ), controllers=("objects", "prefabs", "favourites"), source="SS §6.7; REF:40_mode_objects.png, M_objects_type_selected_panel.png", dialog_id=139),
    Page("zones", "AI Data", ("AI Zones",), (
        Group("Auto Zoning", (
            Row("zones.total_count", "Total AI Hint Zone Count", "zone_count", control_id=1255),
            Row("zones.minimum_size", "Min Size", control_id=1258),
            Row("zones.maximum_size", "Max Size", control_id=1256),
            Row("zones.average_size", "Average", control_id=1259),
            Row("zones.reset", "Reset AI Hint Zones", control_id=1116),
            Row("zones.preserve", "Preserve Existing User Defined Zones", control_id=1086),
            Row("zones.generate", "Automatically Generate AI Hint Zones", control_id=1115),
        )),
        Group("AI Zone Editing", (
            Row("zones.record", "Zones", "zone_list", control_id=1194), Row("zones.add", "Add Zone", control_id=1192), Row("zones.zone_mode", "Paint Zone", "zone_paint_toggle", control_id=1200),
            Row("zones.delete", "Delete Zone", control_id=1193), Row("zones.brush", "Brush Type", control_id=1171), Row("zones.cell_radius", "Cell Radius", control_id=1257),
        )),
        Group("AI Zone Parameters", (
            Row("zones.name", "Current Zone Name", control_id=1202), Row("zones.centre", "Current Zone Center Point", "zone_centre", control_id=1201),
            Row("zones.connection_type", "Connection Type:", control_id=1170), Row("zones.connect", "Connect Zone", "zone_connect_toggle", control_id=1013),
            Row("zones.connections", "Current Zone Connections", "zone_connections", control_id=1203), Row("zones.auto_connect", "Auto Connect Zones", control_id=1015),
            Row("zones.hints", "Hint List:", "zone_hints", control_id=1195), Row("zones.add_hint", "Add Hint", control_id=1196), Row("zones.remove_hint", "Delete Hint", control_id=1197),
            Row("zones.mark_all_user_defined", "Mark All As User Defined", control_id=1016),
            Row("zones.token", "Hint Token:", control_id=1198), Row("zones.value", "Hint Value:", control_id=1012),
            Row("zones.colour", "Current Zone Color", "zone_colour", control_id=1199),
        )),
        Group("Advanced", (
            Row("zones.identity"), Row("zones.counts"), Row("zones.zone_mode", "Other zone modes"), Row("zones.set"),
            Row("zones.set_centre"), Row("zones.reset_connections"), Row("zones.replace_hint"),
            Row("zones.set_hint_value"), Row("zones.paint_cells"), Row("zones.erase_cells"),
        ), advanced=True),
    ), land_only=True, controllers=("zones",), source="SS §6.8; REF:M_aidata_panel.png", dialog_id=148),
    Page("decals", "Decal", ("Decals",), (
        Group("Decals", (Row("decals.picker", show_label=False, control_id=1137),)),
        Group("Decal Properties", (
            Row("decals.render_mode", "Render Mode", control_id=1138), Row("decals.scale_lock", "Scale X and Y Simultaneously", control_id=1013),
            Row("decals.scale_x", "Scale X", control_id=1064), Row("decals.scale_y", "Scale Y", control_id=1065), Row("decals.angle", "Angle", control_id=1066),
            Row("decals.intensity", "Intensity", control_id=1011),
        )),
        Group("Advanced", (
            Row("decals.record"), Row("decals.position"), Row("decals.column"), Row("decals.row"),
            Row("decals.add"), Row("decals.place_centre"), Row("decals.move"), Row("decals.rotate"),
            Row("decals.scale"), Row("decals.set"), Row("decals.delete"),
        ), advanced=True),
    ), land_only=True, controllers=("decals",), source="SS §6.9; REF:40_mode_decal.png, M_decal_panel.png", dialog_id=145),
    Page("tracks", "Tracks", ("Tracks",), (
        Group("Track", (
            Row("tracks.track_type", "Type", control_id=1170), Row("tracks.texture", "Texture", band="track_texture", control_id=1191,
                editor_keys=("tracks.browse_texture",)),
            Row("tracks.set_texture", "Set texture", band="track_texture"),
            Row("tracks.track_width", "Track Width", control_id=1192), Row("tracks.segment_width", "Segment Width", control_id=1193),
            Row("tracks.u_scroll", "U", control_id=1195), Row("tracks.v_scroll", "V Scroll", control_id=1196), Row("tracks.opacity", "Opacity", control_id=1194),
            Row("tracks.start_opacity", "Start Opacity", control_id=1197), Row("tracks.end_opacity", "End Opacity", control_id=1198),
            Row("tracks.edge1_opacity", "Edge1 Opacity", control_id=1199), Row("tracks.edge2_opacity", "Edge2 Opacity", control_id=1200),
            Row("tracks.u_stretch", "U Stretch (Texture Tiling)", control_id=1087), Row("tracks.clamp_u", "Clamp Texture U", "track_clamp", control_id=1013),
            Row("tracks.clamp_v", "Clamp Texture V", "track_clamp", control_id=1014), Row("tracks.z_adjust", "Z Adjust (Rivers only)", control_id=1086),
            Row("tracks.apply_river_passability", "Apply River Passability", control_id=1217), Row("tracks.delete", "Remove", control_id=1163),
        )),
        Group("Current Control Point", (Row("tracks.point_width", "Width", control_id=1190), Row("tracks.delete_point", "Remove", control_id=1162))),
        Group("", (Row(label="Ctrl + Shift + Left Click to start a new track.\n"
                       "Shift + Left Click to add a point to the track.", widget_id="track_instructions", show_label=False),)),
        Group("Advanced", (
            Row("tracks.record"), Row("tracks.counts", widget_id="track_counts"), Row("tracks.point"), Row("tracks.point_position"),
            Row("tracks.new_track"), Row("tracks.finish_track"), Row("tracks.cancel_track"), Row("tracks.add"),
            Row("tracks.add_point"), Row("tracks.move_point"), Row("tracks.set"), Row("tracks.set_point"), Row("tracks.set_width"),
        ), advanced=True),
    ), land_only=True, controllers=("tracks",), source="SS §6.10; REF:40_mode_tracks.png, M_tracks_panel.png, T_01b_panel_with_track.png", dialog_id=149),
    Page("cinematics", "Cinematic", ("Cinematics",), (
        Group("Cinematics", (
            Row("cinematics.frame", "Timeline", "cinematic_timeline", control_id=1167), Row(widget_id="cinematic_key_strip", control_id=1168),
        )),
        Group("Cinematic Frames", (
            Row("cinematics.frame", "Current Frame", control_id=1023), Row("cinematics.total_frames", "Total Frames", control_id=1221),
            Row("cinematics.start_frame", "Start Frame", control_id=1027), Row("cinematics.end_frame", "End Frame", control_id=1028),
        )),
        Group("", (
            Row("cinematics.slot", widget_id="cinematic_tracks", show_label=False, editor_keys=(
                "cinematics.keys", "cinematic.add_key", "cinematic.delete_key", "cinematic.link_key", "cinematic.unlink_key",
                "events.frame", "events.total_frames", "events.entries", "replay.new", "replay.open", "replay.save",
                "replay.save_as", "replay.play", "replay.pause", "replay.stop", "replay.add_event", "replay.delete_event",
                "replay.objects_from_selection", "replay.target_from_selection", "replay.position_from_selection", "replay.undo", "replay.redo",
            )),
        )),
        Group("Information", (
            Row(label="Current Selected Object", widget_id="cinematic_selected_object", control_id=1147),
            Row(label="Camera To Target", widget_id="cinematic_distance", control_id=1146),
        )),
        Group("Cinematic Options", (
            Row("events.player_id", "Player ID", control_id=1209),
            Row(label="Anti-Alias", widget_id="unavailable", control_id=1210),
            Row(label="Enable Explosion Jitter", widget_id="unavailable", control_id=1088),
            Row(label="Reaction", widget_id="unavailable", control_id=1026),
            Row(label="Inertia", widget_id="unavailable", control_id=1029),
            Row("cinematics.auto_key", "Auto Key Frame", control_id=1085), Row("cinematics.preserve_z", "Preserve Z", control_id=1087),
        )),
        Group("Save/Load Cinematic Camera", (Row("cinematic.save", "Save", control_id=1171), Row("cinematic.open", "Load", control_id=1120))),
        Group("Save/Load Game Replay", (Row("replay.save", "Save", control_id=1176), Row("replay.open", "Load", control_id=1175))),
        Group("Capture Options", (
            Row("cinematics.capture_width", "Capture Width", control_id=1024), Row("cinematics.capture_height", "Capture Height", control_id=1025),
            Row("cinematics.capture_folder", "Directory", control_id=1184), Row("cinematic.choose_capture_folder"),
            Row("cinematics.capture_name", "Shot Name", control_id=1185), Row("cinematic.capture", "Capture", control_id=1102),
            Row("cinematics.look_through", "Cinematic View", control_id=1086),
        )),
        Group("Game Recording", (
            Row("replay.stop", "Stop", control_id=1143), Row("replay.pause", "Pause", control_id=1125), Row("replay.play", "Play", control_id=1117),
            Row("replay.previous_frame", "Previous", control_id=1118), Row("replay.next_frame", "Next", control_id=1119),
        )),
        Group("Advanced", (
            Row("cinematic.new"), Row("cinematic.save_as"), Row("cinematic.undo"), Row("cinematic.redo"),
            Row("cinematics.preview_actor_animations"),
            Row("cinematic.play"), Row("cinematic.pause"), Row("cinematic.stop"),
            Row("cinematic.previous_key"), Row("cinematic.next_key"),
        ), advanced=True),
    ), controllers=("cinematics", "events"), source="SS §6.12 to §6.19; REF:M_cinematic_panel.png", dialog_id=147),
)

# These template controls are absent from the original runtime UI in the captures.
EXTRA_TEMPLATE_IDS: dict[str, frozenset[int]] = {
    "water": frozenset((1024, 1025, 1026)),
    "zones": frozenset((1086, 1256, 1258, 1259, 1116, 1192, 1200, 1204, 1015, 1016)),
}
EXTRA_TEMPLATE_CAPTIONS: dict[str, frozenset[str]] = {
    "water": frozenset(("Fallback Opacity", "Edge Fade Depth", "Edge Fade Opacity")),
    "zones": frozenset(("Invalid Zones:",)),
}


def _inline_extra_rows(page: Page) -> Page:
    groups: list[Group] = []
    extras: list[Row] = []
    deferred_groups: list[Group] = []
    for group in page.groups:
        if group.show_when is not None:
            deferred_groups.append(replace(group, rows=tuple(replace(row, template_extra=True) for row in group.rows)))
            continue
        originals: list[Row] = []
        for row in group.rows:
            is_runtime_extra: bool = row.control_id in EXTRA_TEMPLATE_IDS.get(page.id, ())
            is_mapped: bool = row.control_id is not None or row.widget_id in (
                "object_properties", "cinematic_tracks", "track_instructions")
            if not group.advanced and is_mapped and not is_runtime_extra:
                originals.append(row)
                continue
            extras.append(replace(row, template_extra=True, show_when=row.show_when or group.show_when))
        if originals:
            groups.append(replace(group, rows=tuple(originals)))
    if page.id == "cinematics":
        extras.insert(0, Row(widget_id="cinematic_extras", show_label=False, template_extra=True))
    if extras:
        groups.append(Group("TED-Edit", tuple(extras)))
    groups.extend(deferred_groups)
    return replace(page, groups=tuple(groups))


# The selected-object aggregate keeps its frozen-draft editor and original controls.
OBJECT_PROPERTY_IDS: dict[str, int] = {
    "type_name": 1092, "x": 1087, "y": 1088, "z": 1089, "layer_adjust": 1086,
    "angle_x": 1011, "angle_y": 1010, "angle_z": 1008, "vertical_offset": 1009,
    "health": 1012, "enable_level": 1013, "reflection": 1258, "refraction": 1259,
    "owner": 1084, "marker_hint": 1094, "starting_object": 1095, "spawns_garrisons": 1096,
    "ai_usable": 1254,
}


def _add_template_placeholders(page: Page) -> Page:
    mapped: set[int] = {row.control_id for group in page.groups for row in group.rows if row.control_id is not None}
    if page.id == "objects":
        mapped.update(OBJECT_PROPERTY_IDS.values())
    groups: list[Group] = list(page.groups)
    if page.id == "objects":
        groups.append(Group("Current Faction Owner", (Row(widget_id="unavailable", show_label=False, control_id=1093),)))
        mapped.add(1093)
    for control in DIALOGS[page.dialog_id]:
        is_caption: bool = control.kind == "Static" and bool(control.caption)
        if control.is_group or is_caption or control.id in mapped:
            continue
        matching_groups: list[ControlTemplate] = [box for box in DIALOGS[page.dialog_id]
            if box.is_group and box.caption in {group.label for group in groups}
            and box.y_du <= control.y_du < box.y_du + box.height_du]
        if not matching_groups:
            continue
        group_name: str = min(matching_groups, key=lambda box: box.height_du).caption
        widget_id: str = "brush_glyph" if control.id == 1015 and page.id in ("height", "texture") else "unavailable"
        if page.id == "zones" and control.id == 1199:
            widget_id = "zone_colour"
        caption: str = control.caption if control.kind == "Button" else ""
        if page.id == "zones" and control.id in (1258, 1259, 1204):
            caption = {1258: "Min Size", 1259: "Average", 1204: "Invalid Zones"}[control.id]
        placeholder: Row = Row(label=caption, widget_id=widget_id, show_label=False, control_id=control.id)
        groups = [replace(group, rows=group.rows + (placeholder,)) if group.label == group_name else group for group in groups]
    return replace(page, groups=tuple(groups))


PAGES = tuple(_inline_extra_rows(_add_template_placeholders(page)) for page in PAGES)

PAGE_BY_ID: dict[str, Page] = {page.id: page for page in PAGES}
