"""Qt-free agent tool API; importing the package registers the built-in tools."""
from .registry import AgentContext, AgentToolError, ToolSpec, TOOLS, register, run_tool
from .results import RenderedImage, ToolResult
from .tools_inspect import register_inspect_tools
from .tools_check import register_check_tools
from .tools_terrain import register_terrain_tools
from .tools_canyon import register_canyon_tools
from .tools_write import register_write_tools
from .tools_paint import register_paint_tools

from .tools_district import register_district_tools
from .tools_objects import register_object_tools
from .tools_gameplay import register_gameplay_tools
from .tools_features import register_feature_tools
from .tools_space import register_space_tools
from .tools_environment import register_environment_tools
from .tools_reference import register_reference_tools
from .tools_frame import register_frame_tools
from .tools_layout import register_layout_tools
from .tools_sites import register_site_tools
from .tools_shelves import register_shelf_tools
from .tools_relief import register_relief_tools
from .tools_water import register_water_tools
from .tools_paint_reference import register_paint_reference_tools
from .tools_tiers import register_tier_tools
from .tools_undo import register_undo_tools
from .tools_forest import register_forest_tools
from .tools_woodland import register_woodland_tools
from .base_approaches import register_base_approach_tools
from .blockers import register_blocker_guard
from .river_crossings import register_river_bed_guard
from .marker_inset import register_marker_inset_guard

register_object_tools()
register_district_tools()
register_gameplay_tools()
register_feature_tools()
register_space_tools()
register_environment_tools()
register_reference_tools()
register_site_tools()

register_inspect_tools()
register_check_tools()
register_terrain_tools()
register_canyon_tools()
register_write_tools()
register_paint_tools()
register_frame_tools()
register_layout_tools()
register_shelf_tools()
register_relief_tools()
register_water_tools()
register_paint_reference_tools()
register_tier_tools()
register_undo_tools()
register_forest_tools()
register_woodland_tools()
register_base_approach_tools()
register_blocker_guard()
register_river_bed_guard()
register_marker_inset_guard()

__all__ = ["AgentContext", "AgentToolError", "RenderedImage", "ToolResult", "ToolSpec",
           "TOOLS", "register", "run_tool"]
