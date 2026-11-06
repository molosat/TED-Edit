"""Classic page inventory; the pane builds and binds these rows lazily.

Presentation and widget ids belong here; controllers and widget systems own behavior.
"""

from dataclasses import dataclass

from ...controllers.terrain import HEIGHT_TOOLS, SHAPE_TOOLS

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

# SS §6.7: names of the shared Properties fields on the original page.
OBJECT_PROPERTY_ROWS: dict[str, str] = {
    "Type": "Object Name", "x": "Position X", "y": "Position Y", "z": "Position Z",
}

# SS sections 6.12 to 6.19 order Events before the scalar tracks.
CINEMATIC_TRACK_TABS: tuple[tuple[str, int | None], ...] = (
    ("Camera", 0), ("Target", 1), ("Events", None), ("FOV", 2),
    ("Roll", 3), ("Shake", 6), ("Fog", 8),
)

# Field rows bind through their existing aggregate editor key, never a new setting.
PAGES: tuple[Page, ...] = (
    Page("texture", "Texture", ("Paint texture", "Paint passability", "Measure"), (
        Group("Texture Set", (
            Row("texture.slot", "Texture slot", "slot_grid", show_label=False),
            Row("materials.load", "Load Material Set", band="material_set"),
            Row("materials.save", "Save Material Set", band="material_set"),
        )),
        Group("Material Settings", (
            Row("texture.layer_material", "Texture Path:", "field:terrain.layer_color"),
            Row("texture.layer_material", "Bump Texture:", "field:terrain.layer_normal"),
            Row("texture.layer_material", "Surface Type:", "field:terrain.layer_surface_type"),
            Row("texture.layer_material", "Material Diffuse Color :", "field:terrain.layer_diffuse"),
            Row("texture.layer_material", "Material Specular Color :", "field:terrain.layer_specular"),
            Row("texture.layer_material", "Material Shininess :", "field:terrain.layer_shininess"),
            Row("texture.layer_material", "Texture Scale :", "field:terrain.layer_texture_scale"),
            Row("texture.layer_material", "Z Angle:", "field:terrain.layer_z_angle"),
            Row("texture.layer_material", "Tilt Angle:", "field:terrain.layer_tilt_angle"),
            Row("texture.layer_material", "Lock Settings", "field:terrain.layer_lock"),
            Row("texture.layer_material", "Hard Edge", "field:terrain.layer_hard_edge"),
            Row("texture.layer_material", "Hole", "field:terrain.layer_hole"),
        )),
        Group("Brush Style", (
            Row("texture.shape", "Brush Style", "texture_brush_style", TEXTURE_TOOLS,
                (("Paint texture", "texture.shape"), ("Paint passability", "passability.shape")), show_label=False),
            Row("texture.radius", "Brush Radius :", show_when=TEXTURE_TOOLS,
                bind_by_tool=(("Paint texture", "texture.radius"), ("Paint passability", "passability.radius"))),
            Row("passability.code", "TerrainPassability :", show_when=TEXTURE_TOOLS),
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
            Row("texture.preset", show_when=TEXTURE_DRAW),
            Row("passability.preset", show_when=PASSABILITY_DRAW),
            Row("session.mirror"), Row("passability.reset_slopes"),
        ), advanced=True),
    ), land_only=True, controllers=("texture", "passability"), source="SS §6.3; REF:40_mode_texture.png, 41_texture_panel_widened.png"),
    Page("height", "Height", (*HEIGHT_TOOLS, *SHAPE_TOOLS, "Paint passability", "Measure"), (
        Group("Brush Style", (
            Row("height.operation", "Operation", "height_operation"),
            Row("height.shape", "Shape", show_when=HEIGHT_AND_PASSABILITY, bind_by_tool=HEIGHT_SHAPE_BINDINGS),
        )),
        Group("Height Brush Settings", (
            Row("height.radius", "Radius:", show_when=HEIGHT_AND_PASSABILITY, bind_by_tool=HEIGHT_RADIUS_BINDINGS),
            Row("height.strength", "Intensity:", show_when=HEIGHT_BRUSH_TOOLS),
            Row("passability.code", "Terrain Passability :", show_when=HEIGHT_AND_PASSABILITY),
            Row("height.falloff", "Falloff", show_when=HEIGHT_BRUSH_TOOLS),
            Row("height.target", "Target height", show_when=frozenset(("Set height",))),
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
        Group("Water Settings", (Row("water.table_height", "Water Table Height"),)),
        Group("Height Map", (
            Row("height.height_min", "Min:"), Row("height.height_max", "Max:"),
            Row("height.recompute", "Recompute Height Map"), Row("height.load_png", "Load"),
            Row("height.export_png", "Save As"),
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
    ), land_only=True, controllers=("height", "shape", "protect", "paths", "measure", "passability"), source="SS §6.4; REF:71b_height_panel.png, 40_mode_height.png"),
    Page("water", "Water", ("Water", "Measure"), (
        Group("Water Settings", (
            Row("water.table_height", "Water Table Height"), Row("water.render_mode", "Render Mode"),
            Row("water.opacity", "Opacity"), Row("water.fallback_opacity", "Fallback Opacity"),
            Row("water.edge_fade_depth", "Edge Fade Depth"), Row("water.edge_fade_opacity", "Edge Fade Opacity"),
            Row("water.reflection_distortion", "Reflection Distortion"),
            Row("water.refraction_distortion", "Refraction Distortion"),
        )),
        Group("Texture/Color", (
            Row("environment.fields", "Sky Color", "field:env.water_sky_color"),
            Row("water.color_1", "Water Color 1"), Row("water.color_2", "Water Color 2"),
            Row("water.bump_high", "Water Texture 1"), Row("water.bump_low", "Water Texture 2"),
            Row("water.texture_2", "Water Texture 3"),
        )),
        Group("Behavior", (
            Row("water.bump_scroll_size", "Size"), Row("water.bump_scroll_tilt", "Tilt Angle"),
            Row("water.bump_scroll_velocity", "Velocity"), Row("water.bump_scroll_direction", "Direction"),
            Row("water.water_scroll_size", "Size"), Row("water.water_scroll_tilt", "Tilt Angle"),
            Row("water.water_scroll_velocity", "Velocity"), Row("water.water_scroll_direction", "Direction"),
        )),
    ), land_only=True, controllers=("water",), source="SS §6.5; REF:M_water_panel.png"),
    Page("environment", "Environment", ("Environment",), (
        Group("Environment Settings", (
            Row(label="Available", widget_id="environment_available"), Row("environment.add", "Add"),
            Row("environment.remove", "Remove"), Row("environment.environment", "Current"),
            Row("environment.fields", "Weather", "field:env.weather"),
            Row("environment.fields", "Intensity", "field:env.sun_intensity", band="Sun Settings", band_title="Sun Settings"),
            Row("environment.fields", "Z Angle", "field:env.sun_z", band="Sun Settings"),
            Row("environment.fields", "Tilt Angle", "field:env.sun_tilt", band="Sun Settings"),
            Row("environment.fields", "Ambient Color", "field:env.sun_ambient"),
            Row("environment.fields", "Specular Color", "field:env.sun_specular"),
            Row("environment.fields", "Diffuse Color", "field:env.sun_diffuse"),
            Row("environment.fields", "Shadow Color:", "field:env.shadow_color"),
            Row("environment.fields", "Fog Start", "field:env.fog_start"),
            Row("environment.fields", "Fog End", "field:env.fog_end"),
            Row("environment.fields", "Fog Color", "field:env.fog_color"),
            Row("environment.fields", "Fog Enabled", "field:env.fog_enabled"),
            Row("environment.fields", "Weather", "field:env.weather_scenario", section="Weather Scenario"),
        )),
        Group("Fill Light Settings", (
            Row("environment.fields", "Intensity 1", "field:env.fill1_intensity", band="fill1"),
            Row("environment.fields", "Z Angle 1", "field:env.fill1_z", band="fill1"),
            Row("environment.fields", "Tilt Angle 1", "field:env.fill1_tilt", band="fill1"),
            Row("environment.fields", "Diffuse Color", "field:env.fill1_diffuse"),
            Row("environment.mirror_sun", "Mirror Sun"),
            Row("environment.fields", "Intensity 2", "field:env.fill2_intensity", band="fill2"),
            Row("environment.fields", "Z Angle 2", "field:env.fill2_z", band="fill2"),
            Row("environment.fields", "Tilt Angle 2", "field:env.fill2_tilt", band="fill2"),
            Row("environment.fields", "Diffuse Color:", "field:env.fill2_diffuse"),
        )),
        Group("Sky Dome", (
            Row("environment.fields", "Dome1", "field:env.skydome_primary"),
            Row("environment.fields", "Z", "field:env.dome1_z", band="dome1", band_title="Angles"),
            Row("environment.fields", "Tilt", "field:env.dome1_tilt", band="dome1"),
            Row("environment.fields", "Dome2", "field:env.skydome_secondary"),
            Row("environment.fields", "Z", "field:env.dome2_z", band="dome2", band_title="Angles"),
            Row("environment.fields", "Tilt", "field:env.dome2_tilt", band="dome2"),
        )),
        Group("Weather Settings", (
            Row("environment.fields", "Heading", "field:env.wind_heading", band="Wind Settings", band_title="Wind Settings"),
            Row("environment.fields", "Speed", "field:env.wind_speed", band="Wind Settings"),
            Row("environment.fields", "Size", "field:env.wind_size", band="Cloud Settings", band_title="Cloud Settings"),
            Row("environment.fields", "Speed", "field:env.wind_speed2", band="Cloud Settings"),
            Row("environment.fields", "Cloud Texture", "field:env.cloud_texture"),
        )),
        Group("Bloom", (
            Row("environment.fields", "Cutoff", "field:env.weather_cutoff"),
            Row("environment.fields", "Strength", "field:env.bloom_strength"),
            Row("environment.fields", "Size", "field:env.bloom_size"),
        )),
        Group("Environment Set Operations", (
            Row("environment.save", "Save"), Row("environment.load", "Load"), Row("environment.merge", "Merge"),
        )),
        Group("Advanced", (
            Row("environment.fields", "Name", "field:env.name"),
            Row("environment.fields", "Unknown 0x21", "field:env.unknown_0x21"),
            Row("environment.fields", "Constant 0x1b", "field:env.const_0x1b"),
            Row("environment.fields", "Constant 0x1c", "field:env.const_0x1c"),
            Row("environment.fields", "Cloud texture", "field:terrain.cloud_texture"), Row("environment.targets"),
        ), advanced=True),
    ), controllers=("environment",), source="SS §6.6; REF:M_nature_panel.png, M_nature_panel_scrolled.png"),
    Page("objects", "Objects", ("Select", "Place"), (
        Group("Add Object", (
            Row("objects.type_search", "Filter"), Row("objects.placement_type", "Object Types", "object_type_tree"),
            Row("objects.add_list", "Add List", "object_add_list"), Row("objects.clear_add_list", "Clear Object List"),
        )),
        Group("Preview", (Row(label="Preview", widget_id="object_preview", show_label=False),)),
        Group("Object Add Tools", (
            Row("objects.mode", "Mode", "object_mode"), Row("objects.scatter_radius", "Scatter Radius"),
            Row("objects.scatter_rate", "Objects per second"), Row("objects.spacing", "Spacing"),
            Row("objects.cell_snap", "Cell Snap"), Row("objects.random_angle", "Random Angle"),
        )),
        Group("Selected Object", (Row("objects.properties", widget_id="object_properties", show_label=False),)),
        Group("Advanced", (
            Row("objects.relative_edit"), Row("objects.spline_types"), Row("objects.spline_interval"),
            Row("objects.spline_jitter_along"), Row("objects.spline_jitter_across"), Row("objects.spline_heading"),
            Row("objects.spline_heading_offset"), Row("objects.spline_skip_occupied"),
            Row("objects.spline_fixed_height"), Row("objects.spline_height"), Row("objects.spline_seed"),
            Row("objects.spline_apply"), Row("objects.spline_reroll"), Row("objects.spline_cancel"),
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
    ), controllers=("objects", "prefabs", "favourites"), source="SS §6.7; REF:40_mode_objects.png, M_objects_type_selected_panel.png"),
    Page("zones", "AI Data", ("AI Zones",), (
        Group("Auto Zoning", (
            Row("zones.preserve", "Preserve Existing User Defined Zones"),
            Row("zones.generate", "Automatically Generate AI Hint Zones"),
        )),
        Group("AI Zone Editing", (
            Row("zones.record", "Zones", "zone_list"), Row("zones.add", "Add Zone"), Row("zones.zone_mode", "Paint Zone", "zone_paint_toggle"),
            Row("zones.delete", "Delete Zone"), Row("zones.brush", "Brush Type"), Row("zones.cell_radius", "Cell Radius"),
        )),
        Group("AI Zone Parameters", (
            Row("zones.name", "Current Zone Name"), Row("zones.centre", "Current Zone Center Point", "zone_centre"),
            Row("zones.connection_type", "Connection Type:"), Row("zones.connect", "Connect Zone", "zone_connect_toggle"),
            Row("zones.connections", "Current Zone Connections", "zone_connections"), Row("zones.auto_connect", "Auto Connect Zones"),
            Row("zones.hints", "Hint List:", "zone_hints"), Row("zones.add_hint", "Add Hint"), Row("zones.remove_hint", "Delete Hint"),
            Row("zones.token", "Hint Token:"), Row("zones.value", "Hint Value:"),
        )),
        Group("Advanced", (
            Row("zones.identity"), Row("zones.counts"), Row("zones.zone_mode", "Other zone modes"), Row("zones.set"),
            Row("zones.set_centre"), Row("zones.reset_connections"), Row("zones.replace_hint"),
            Row("zones.set_hint_value"), Row("zones.paint_cells"), Row("zones.erase_cells"),
        ), advanced=True),
    ), land_only=True, controllers=("zones",), source="SS §6.8; REF:M_aidata_panel.png"),
    Page("decals", "Decal", ("Decals",), (
        Group("Decals", (Row("decals.picker", show_label=False),)),
        Group("Decal Properties", (
            Row("decals.render_mode", "Render Mode"), Row("decals.scale_lock", "Scale X and Y Simultaneously"),
            Row("decals.scale_x", "Scale X"), Row("decals.scale_y", "Scale Y"), Row("decals.angle", "Angle"),
            Row("decals.intensity", "Intensity"),
        )),
        Group("Advanced", (
            Row("decals.record"), Row("decals.position"), Row("decals.column"), Row("decals.row"),
            Row("decals.add"), Row("decals.place_centre"), Row("decals.move"), Row("decals.rotate"),
            Row("decals.scale"), Row("decals.set"), Row("decals.delete"),
        ), advanced=True),
    ), land_only=True, controllers=("decals",), source="SS §6.9; REF:40_mode_decal.png, M_decal_panel.png"),
    Page("tracks", "Tracks", ("Tracks",), (
        Group("Track", (
            Row("tracks.track_type", "Type"), Row("tracks.texture", "Texture", band="track_texture"),
            Row("tracks.set_texture", "Set texture", band="track_texture"),
            Row("tracks.track_width", "Track Width"), Row("tracks.segment_width", "Segment Width"),
            Row("tracks.u_scroll", "U Scroll"), Row("tracks.v_scroll", "V Scroll"), Row("tracks.opacity", "Opacity"),
            Row("tracks.start_opacity", "Start Opacity"), Row("tracks.end_opacity", "End Opacity"),
            Row("tracks.edge1_opacity", "Edge1 Opacity"), Row("tracks.edge2_opacity", "Edge2 Opacity"),
            Row("tracks.u_stretch", "U Stretch (Texture Tiling)"), Row("tracks.clamp_u", "Clamp Texture U", "track_clamp"),
            Row("tracks.clamp_v", "Clamp Texture V", "track_clamp"), Row("tracks.z_adjust", "Z Adjust (Rivers only)"),
            Row("tracks.apply_river_passability", "Apply River Passability"), Row("tracks.delete", "Remove"),
        )),
        Group("Current Control Point", (Row("tracks.point_width", "Width"), Row("tracks.delete_point", "Remove"))),
        Group("", (Row(label="Ctrl + Shift + Left Click to start a new track. "
                       "Shift + Left Click to add a point to the track.", widget_id="track_instructions", show_label=False),)),
        Group("Advanced", (
            Row("tracks.record"), Row("tracks.counts", widget_id="track_counts"), Row("tracks.point"), Row("tracks.point_position"),
            Row("tracks.new_track"), Row("tracks.finish_track"), Row("tracks.cancel_track"), Row("tracks.add"),
            Row("tracks.add_point"), Row("tracks.move_point"), Row("tracks.set"), Row("tracks.set_point"), Row("tracks.set_width"),
        ), advanced=True),
    ), land_only=True, controllers=("tracks",), source="SS §6.10; REF:40_mode_tracks.png, M_tracks_panel.png, T_01b_panel_with_track.png"),
    Page("cinematics", "Cinematic", ("Cinematics",), (
        Group("Cinematics", (
            Row("cinematics.frame", "Timeline", "cinematic_timeline"), Row(widget_id="cinematic_key_strip"),
        )),
        Group("Cinematic Frames", (
            Row("cinematics.frame", "Current Frame"), Row("cinematics.total_frames", "Total Frames"),
            Row("cinematics.start_frame", "Start Frame"), Row("cinematics.end_frame", "End Frame"),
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
            Row(label="Current Selected Object", widget_id="cinematic_selected_object"),
            Row(label="Camera To Target", widget_id="cinematic_distance"),
        )),
        Group("Cinematic Options", (
            Row("cinematics.auto_key", "Auto Key Frame"), Row("cinematics.preserve_z", "Preserve Z"),
        )),
        Group("Save/Load Cinematic Camera", (Row("cinematic.save", "Save"), Row("cinematic.open", "Load"))),
        Group("Save/Load Game Replay", (Row("replay.save", "Save"), Row("replay.open", "Load"))),
        Group("Capture Options", (
            Row("cinematics.capture_width", "Capture Width"), Row("cinematics.capture_height", "Capture Height"),
            Row("cinematics.capture_folder", "Directory"), Row("cinematic.choose_capture_folder"),
            Row("cinematics.capture_name", "Shot Name"), Row("cinematic.capture", "Capture"),
            Row("cinematics.look_through", "Cinematic View"),
        )),
        Group("Game Recording", (
            Row("cinematic.stop", "Stop"), Row("cinematic.pause", "Pause"), Row("cinematic.play", "Play"),
            Row("cinematic.previous_key", "Previous"), Row("cinematic.next_key", "Next"),
        )),
        Group("Advanced", (
            Row("cinematic.new"), Row("cinematic.save_as"), Row("cinematic.undo"), Row("cinematic.redo"),
            Row("cinematics.preview_actor_animations"),
        ), advanced=True),
    ), controllers=("cinematics", "events"), source="SS §6.12 to §6.19; REF:M_cinematic_panel.png"),
)

PAGE_BY_ID: dict[str, Page] = {page.id: page for page in PAGES}
