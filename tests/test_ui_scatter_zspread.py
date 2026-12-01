"""The Z spread on space maps (Phase 8 M9 verification criteria, Decision 4; X9, E10).

The Density fill's Depth setting: "Zero" (the default) keeps Phase 7's z = 0
placements byte for byte; "Layer depth" places each object at its type's
Layer_Z_Adjust plus a seeded offset drawn from its own stream, so x, y,
heading and type never change with the depth."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import hashlib
from collections.abc import Callable

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QGroupBox, QWidget
from tededit.ui.main_window import MainWindow

from tededit import kernel, templates
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.palette import Palette
from tededit.session import Session
from tededit.templates import TemplateProvider
from editing_helpers import app, fake_3d, make_window, object_map, fake_provider, fx  # noqa: F401
from gameplay_helpers import crc, space_catalogue, space_gameplay_map
from test_ui_shaping import shell  # noqa: F401

SMALL, HUGE, FIELD = "Asteroid Small", "Asteroid Huge", "Asteroid Field Small"
MYSTERY = "Mystery Rock"           # an index template the space catalogue lacks
ROCKS = Palette(((SMALL, 50), (HUGE, 50)))
DEPTHS = {crc(SMALL): -20.0, crc(HUGE): -140.0, crc(FIELD): -100.0}
FIELD_KEYS = ("objects.scatter_depth", "objects.scatter_z_min", "objects.scatter_z_max")
ZERO_MESSAGE = "Layer depth needs the game XML for: Asteroid Small, Asteroid Huge"
EMPTY_MESSAGE = "The Z spread is empty (its minimum is above its maximum)"

# Recorded on base 449cdc0 (Phase 8 M8 merged) by a scratch script with no
# MainWindow: rock_hub's map, provider and settings, seed 7, one press at
# (0, 0) and release. (x, y, heading, type); every z was 0.0.
ZERO_MODE_449 = (
    (-77.6845703125, 22.046524047851562, 220.620849609375, 'Asteroid Small'),
    (7.16707706451416, 63.83726119995117, 354.9120788574219, 'Asteroid Huge'),
    (10.60076904296875, -84.08578491210938, 30.63429069519043, 'Asteroid Small'),
    (-9.18903636932373, -48.769596099853516, 161.01361083984375, 'Asteroid Small'),
    (32.27693557739258, 50.567874908447266, 218.9615936279297, 'Asteroid Small'),
    (-49.90513229370117, 70.11628723144531, 141.733154296875, 'Asteroid Huge'),
    (10.804774284362793, -46.517425537109375, 170.52499389648438, 'Asteroid Small'),
    (-24.06764030456543, 36.90093994140625, 327.9942932128906, 'Asteroid Small'),
    (-22.878173828125, -16.199060440063477, 71.41911315917969, 'Asteroid Small'),
    (-21.954177856445312, -89.11802673339844, 225.83876037597656, 'Asteroid Huge'),
    (-6.262540340423584, 23.179492950439453, 275.20269775390625, 'Asteroid Huge'),
    (-63.96626281738281, -24.934282302856445, 251.60992431640625, 'Asteroid Small'),
    (26.458026885986328, -31.154436111450195, 303.31787109375, 'Asteroid Small'),
    (80.48043060302734, -22.949087142944336, 202.07701110839844, 'Asteroid Huge'),
    (-24.979738235473633, 9.184877395629883, 353.0472106933594, 'Asteroid Huge'),
    (-49.05461120605469, -53.43678665161133, 314.01226806640625, 'Asteroid Huge'),
    (-98.76355743408203, 7.949858665466309, 125.45332336425781, 'Asteroid Small'),
    (-19.508590698242188, 58.9697265625, 37.429229736328125, 'Asteroid Small'),
    (63.604339599609375, -46.655677795410156, 91.17418670654297, 'Asteroid Huge'),
    (-49.218021392822266, 11.639655113220215, 165.7235565185547, 'Asteroid Huge'),
    (35.8590087890625, -1.4423410892486572, 64.69392395019531, 'Asteroid Small'),
    (50.772586822509766, 16.390106201171875, 125.42704772949219, 'Asteroid Huge'),
    (10.09628963470459, 96.17745971679688, 117.62893676757812, 'Asteroid Small'),
    (-43.64311981201172, -74.63558197021484, 184.81219482421875, 'Asteroid Huge'),
    (42.99015808105469, -73.59185791015625, 260.4131164550781, 'Asteroid Huge'),
    (-65.78263854980469, 42.01700210571289, 183.40504455566406, 'Asteroid Huge'),
    (66.14935302734375, 38.069732666015625, 136.45303344726562, 'Asteroid Huge'),
    (-82.73275756835938, -45.195716857910156, 67.2826919555664, 'Asteroid Huge'),
    (-5.884081840515137, 2.3275868892669678, 222.012451171875, 'Asteroid Small'),
    (-45.28251266479492, -8.692723274230957, 121.30804443359375, 'Asteroid Huge'),
    (-26.118743896484375, 92.21666717529297, 166.92977905273438, 'Asteroid Small'),
)


def rock_provider(document, *, xml=True, names=(SMALL, HUGE)):
    """Index templates for the space rocks (as fake_provider builds its
    index), plus the space catalogue with ``xml``."""
    module = kernel.import_kernel_module("ted_templates")
    provider = TemplateProvider(document, {})
    table = {}
    for name in names:
        record = module.normalize_record(fx.modern_object_record(1, crc(name), (0, 0, 0), (0, 0, 0)))
        table[name.upper()] = module.Template(name.upper(), document.kind, record, False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, table)
    if xml:
        provider.xml = space_catalogue()
    return provider


def counting_depths(doc, objects):
    """The document's Layer_Z_Adjust reader as the window builds it (from the
    provider's catalogue), counting each call."""
    reads = []
    names = {crc(name): name for name in (SMALL, HUGE, FIELD, MYSTERY)}

    def layer_z_adjust(type_crc):
        reads.append(type_crc)
        catalogue = objects.provider.xml
        name = names.get(type_crc)
        return None if catalogue is None or name is None else templates.layer_z_adjust(catalogue, name)
    doc.layer_z_adjust = layer_z_adjust
    return reads


def rock_hub(app, *, xml=True, palette=ROCKS, names=(SMALL, HUGE, FIELD), depth=None, spread=None):
    """test_ui_scatter_density's hub_objects on a space map with the rock
    provider: the Density fill, the palette, density 10 and seed 7."""
    doc = space_gameplay_map()
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    objects = hub.objects
    objects.provider = rock_provider(doc, xml=xml, names=names)
    reads = counting_depths(doc, objects)
    first = next(c for c in objects.provider.choices() if c.name == palette.names[0].upper())
    assert objects.set("placement_type", first)
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    assert objects.set("palette", palette)
    assert objects.set("scatter_density", 10.0) and objects.set("scatter_seed", 7)
    if depth is not None:
        assert objects.set("scatter_depth", depth)
    if spread is not None:
        assert objects.set("scatter_z_max", spread[1]) and objects.set("scatter_z_min", spread[0])
    app.processEvents()
    return hub, doc, objects, reads


def press(objects, point=(0.0, 0.0)):
    assert objects.begin_scatter((*point, 0.0))
    return objects.end_scatter()


def rows(doc, start=0):
    names = {crc(name): name for name in (SMALL, HUGE, FIELD, MYSTERY)}
    return [(float(o.position[0]), float(o.position[1]), float(o.rotation[2]), names[o.type_crc],
             float(o.position[2])) for o in doc.objects[start:]]


def statuses(objects):
    found = []
    objects.status.connect(lambda level, text: found.append((level, text)))
    return found


def state(doc):
    return hashlib.sha256(doc.preview_bytes).hexdigest(), doc.history.entries(), doc.dirty


# -- Review Focus 2: Zero mode is Phase 7's ---------------------------------------

def test_zero_mode_is_phase7(app):
    hub, doc, objects, reads = rock_hub(app)
    assert objects.get("scatter_depth") == "Zero"
    assert press(objects)
    placed = rows(doc)
    assert [row[:4] for row in placed] == list(ZERO_MODE_449)
    assert all(row[4] == 0.0 for row in placed)
    assert not reads


def test_layer_depth_per_type(app):
    hub, doc, objects, reads = rock_hub(app, depth="Layer depth")
    assert objects.get("scatter_z_min") == 0.0 and objects.get("scatter_z_max") == 0.0
    assert press(objects)
    placed = rows(doc)
    assert {row[3] for row in placed} == {SMALL, HUGE}
    for x, y, heading, name, z in placed:
        assert z == {SMALL: -20.0, HUGE: -140.0}[name], (name, z)
    assert [row[:4] for row in placed] == list(ZERO_MODE_449)


def test_spread_seeded_and_xy_unchanged(app):
    hub, doc, objects, reads = rock_hub(app, depth="Layer depth", spread=(-50.0, 50.0))
    assert objects.begin_scatter((0.0, 0.0, 0.0))
    first = [ghost[1][2] for ghost in objects.scatter_ghosts]
    gesture = objects.density.stroke.gesture
    objects.cancel_scatter()
    doc.gesture_counter = gesture - 1                 # the same gesture number again
    assert objects.begin_scatter((0.0, 0.0, 0.0))
    assert [ghost[1][2] for ghost in objects.scatter_ghosts] == first
    assert objects.end_scatter()
    placed = rows(doc)
    assert [row[:4] for row in placed] == list(ZERO_MODE_449)
    offsets = [z - {SMALL: -20.0, HUGE: -140.0}[name] for _x, _y, _h, name, z in placed]
    assert all(-50.0 - 1e-3 <= offset <= 50.0 + 1e-3 for offset in offsets), offsets
    assert len(set(offsets)) > 1
    # A dragged stroke (many stamps, so many candidate chunks) keeps the
    # Zero mode's x, y, heading and type sequences too.
    placed = {}
    for depth in ("Zero", "Layer depth"):
        hub, doc, objects, reads = rock_hub(app, depth=depth, spread=(-50.0, 50.0))
        assert objects.begin_scatter((0.0, 0.0, 0.0))
        for n in range(1, 13):
            objects.move_scatter((25.0 * n, 10.0 * n, 0.0))
        assert objects.end_scatter()
        placed[depth] = rows(doc)
    assert [row[:4] for row in placed["Layer depth"]] == [row[:4] for row in placed["Zero"]]
    assert len(placed["Zero"]) > len(ZERO_MODE_449)
    # The range ends are accepted and stored as given: the kernel bounds x
    # and y only.
    hub, doc, objects, reads = rock_hub(app, depth="Layer depth", spread=(-2000.0, 2000.0))
    assert objects.get("scatter_z_min") == -2000.0 and objects.get("scatter_z_max") == 2000.0
    assert objects.begin_scatter((0.0, 0.0, 0.0))
    shown = [ghost[1][2] for ghost in objects.scatter_ghosts]
    assert objects.end_scatter()
    stored = [row[4] for row in rows(doc)]
    assert stored == shown and max(abs(z) for z in stored) > 500.0


def test_ghosts_equal_committed(app):
    hub, doc, objects, reads = rock_hub(app, depth="Layer depth", spread=(-50.0, 50.0))
    assert objects.begin_scatter((0.0, 0.0, 0.0))
    for n in range(1, 9):
        objects.move_scatter((25.0 * n, 0.0, 0.0))
    ghosts = objects.scatter_ghosts
    assert ghosts
    assert objects.end_scatter()
    placed = doc.objects[-len(ghosts):]
    shown = np.array([ghost[1] for ghost in ghosts], dtype=np.float32)
    stored = np.array([obj.position for obj in placed], dtype=np.float32)
    assert np.array_equal(shown.view(np.uint32), stored.view(np.uint32))
    assert [ghost[0] for ghost in ghosts] == [obj.type_crc for obj in placed]


# -- refusals -------------------------------------------------------------------------

REFUSALS = [
    pytest.param(dict(xml=False, depth="Layer depth"), ZERO_MESSAGE, id="no-xml-layer-depth"),
    pytest.param(dict(depth="Layer depth", spread=(10.0, -10.0)), EMPTY_MESSAGE, id="empty-spread"),
    pytest.param(dict(depth="Layer depth", palette=Palette(((SMALL, 50), (MYSTERY, 50))),
                      names=(SMALL, HUGE, FIELD, MYSTERY)),
                 "Layer depth needs the game XML for: Mystery Rock", id="type-the-catalogue-lacks"),
]


@pytest.mark.parametrize("options, reason", REFUSALS)
def test_refusals_change_nothing(app, options, reason):
    hub, doc, objects, reads = rock_hub(app, **options)
    found = statuses(objects)
    before = state(doc)
    assert not objects.begin_scatter((0.0, 0.0, 0.0))
    assert not objects.end_scatter()
    assert any(reason in text for _level, text in found), found
    assert not objects.scatter_ghosts
    assert state(doc) == before


def test_zero_mode_without_xml_still_scatters(app):
    hub, doc, objects, reads = rock_hub(app, xml=False)
    assert press(objects)
    assert [row[:4] for row in rows(doc)] == list(ZERO_MODE_449)
    assert not reads


def test_impassable_offset_note(app):
    hub, doc, objects, reads = rock_hub(app, palette=Palette(((HUGE, 100),)), depth="Layer depth",
                                        spread=(600.0, 600.0))
    found = statuses(objects)
    assert press(objects)
    count = len(doc.objects)
    assert count and all(row[4] == np.float32(-140.0 + 600.0) for row in rows(doc))
    note = (f"{count} impassable asteroids placed more than 500 units off their layer: in FoC a rock 1000 below "
            "its layer still blocked pathing; other offsets are untested (E10)")
    assert any(note in text for _level, text in found), found
    # A field type with the same offset, and an impassable rock exactly 500
    # off its layer (more than 500 notes), add none.
    for palette, offset in (((FIELD, 100),), 600.0), (((HUGE, 100),), 500.0):
        hub, doc, objects, reads = rock_hub(app, palette=Palette(palette), depth="Layer depth",
                                            spread=(offset, offset))
        found = statuses(objects)
        assert press(objects)
        assert doc.objects and not any("impassable" in text for _level, text in found), found


def test_no_catalogue_read_inside_a_stamp(app):
    hub, doc, objects, reads = rock_hub(app, depth="Layer depth", spread=(-50.0, 50.0))
    assert reads                                      # the idle preparation read them
    reads.clear()
    assert objects.begin_scatter((0.0, 0.0, 0.0))
    for n in range(1, 21):
        objects.move_scatter((25.0 * n, 0.0, 0.0))
    assert len(objects.density.stroke.centres) == 21 and objects.scatter_ghosts
    assert not reads
    # A catalogue change under the held stroke drops the depths; the idle
    # replay reads each palette type's once, and the ghosts take the new
    # depth (Asteroid Small at -30 instead of -20).
    before = objects.scatter_ghosts
    objects.provider.xml = space_catalogue(deeper_small_xml())
    objects.catalogue_changed()
    assert not objects.density._depths and not reads
    app.processEvents()
    assert sorted(reads) == sorted((crc(SMALL), crc(HUGE))), reads
    after = objects.scatter_ghosts
    assert [g[1][:2] for g in after] == [g[1][:2] for g in before]
    for old, new in zip(before, after):
        assert new[1][2] == pytest.approx(old[1][2] - (10.0 if old[0] == crc(SMALL) else 0.0), abs=1e-3)
    assert any(old[0] == crc(SMALL) for old in before)
    assert objects.end_scatter()


def deeper_small_xml():
    """The space catalogue with Asteroid Small's Layer_Z_Adjust at -30."""
    from gameplay_helpers import SPACE_TYPES_XML
    head, tail = SPACE_TYPES_XML.split(b'<SpaceProp Name="Asteroid Small">', 1)
    body, rest = tail.split(b"</SpaceProp>", 1)
    assert b"<Layer_Z_Adjust>-20.0</Layer_Z_Adjust>" in body
    body = body.replace(b"<Layer_Z_Adjust>-20.0</Layer_Z_Adjust>", b"<Layer_Z_Adjust>-30.0</Layer_Z_Adjust>")
    return head + b'<SpaceProp Name="Asteroid Small">' + body + b"</SpaceProp>" + rest


def test_preset_never_empties_the_range_under_a_held_stroke(app):
    """The \u00b150 preset from min 100 / max 200: the range is never empty
    in between, so a held Layer-depth stroke reports no refusal."""
    hub, doc, objects, reads = rock_hub(app, depth="Layer depth", spread=(100.0, 200.0))
    assert objects.begin_scatter((0.0, 0.0, 0.0))
    found = statuses(objects)
    assert objects.z_spread_50()
    assert (objects.get("scatter_z_min"), objects.get("scatter_z_max")) == (-50.0, 50.0)
    assert not any("refused" in text for _level, text in found), found
    assert objects.scatter_ghosts and objects.end_scatter()


def test_depth_switch_under_a_held_stroke_reads_at_idle(app):
    """Zero to Layer depth under a held stroke: the depths are read at the
    next idle turn, never by the replay the setting triggers."""
    hub, doc, objects, reads = rock_hub(app, spread=(-50.0, 50.0))
    assert objects.begin_scatter((0.0, 0.0, 0.0))
    flat = objects.scatter_ghosts
    assert flat and all(ghost[1][2] == 0.0 for ghost in flat)
    assert objects.set("scatter_depth", "Layer depth")
    assert not reads and objects.scatter_ghosts == flat
    app.processEvents()
    assert sorted(reads) == sorted((crc(SMALL), crc(HUGE))), reads
    shown = objects.scatter_ghosts
    assert [g[1][:2] for g in shown] == [g[1][:2] for g in flat] and any(g[1][2] != 0.0 for g in shown)
    assert objects.end_scatter()
    assert [row[4] for row in rows(doc)] == [ghost[1][2] for ghost in shown]


# -- the document's per-object z --------------------------------------------------------

def test_place_objects_zs_rules():
    land = object_map()
    provider = fake_provider(land)
    choice = next(c for c in provider.choices() if c.name == "INDEX_ONLY")
    with pytest.raises(ValueError, match="space maps"):
        land.place_objects(provider, choice, [(100.0, 100.0)], zs=[5.0])
    doc = space_gameplay_map()
    provider = rock_provider(doc)
    choice = next(c for c in provider.choices() if c.name == SMALL.upper())
    with pytest.raises(ValueError):
        doc.place_objects(provider, choice, [(0.0, 0.0), (10.0, 10.0)], zs=[1.0])
    zs = [1.1, -2140.3]
    ids = doc.place_objects(provider, choice, [(0.0, 0.0), (10.0, 10.0)], zs=zs)
    assert [doc.object(i).position[2] for i in ids] == [float(np.float32(z)) for z in zs]


# -- both shells ------------------------------------------------------------------------

def field_box(window: MainWindow) -> QGroupBox | None:
    shell = window.shell
    if shell.name == "modern":
        page = shell.right_panel.pages.get("objects", (None,))[0]
        return next((box for box in page.findChildren(QGroupBox) if box.title() == "Field"), None)
    window.placement_dock.show()
    QApplication.processEvents()
    return window.placement_dock.findChild(QGroupBox, "fieldGroup")


def field_controls(window: MainWindow, app: QApplication) -> dict[str, QWidget]:
    if window.shell.name == "modern":
        window.shell.right_panel.focus_details("objects")
        app.processEvents()
        controls = window.shell.right_panel.controls
        return {key: controls[key] for key in FIELD_KEYS if key in controls}
    dock = window.placement_dock
    dock.show()
    app.processEvents()
    widgets = window.shell.binder.widgets
    return {key: widget for key in FIELD_KEYS for widget in widgets.get(key, ()) if dock.isAncestorOf(widget)}


def field_labels(window):
    if window.shell.name == "modern":
        labels = window.shell.right_panel.labels.get("objects", {})
    else:
        labels = window.placement_dock.field_labels
    return {key: labels[key] for key in FIELD_KEYS}


def panel(window):
    return window.shell.right_panel if window.shell.name == "modern" else window.placement_dock


def test_settings_hidden_and_lazy(make_window, app, shell):
    from tededit.ui.shells import right_panel
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    window.controllers.objects.provider = window.template_provider
    app.processEvents()
    window._replace_shell(shell)
    objects = window.controllers.objects
    assert set(FIELD_KEYS) <= window.shell.reachable()
    if shell == "modern":
        window.shell.right_panel.focus_details("objects")
        app.processEvents()
    for name in ("scatter_depth", "scatter_z_min", "scatter_z_max"):
        assert right_panel.lazy_pending(objects, objects.setting(name)), name
    assert field_box(window) is None and not field_controls(window, app)
    assert objects.set("mode", "Scatter")
    assert objects.set("scatter_fill", "Density")
    app.processEvents()
    assert field_box(window) is not None
    controls = field_controls(window, app)
    assert set(controls) == set(FIELD_KEYS)
    for key, control in controls.items():
        assert control.isHidden(), key                 # land: the space-only rows are hidden
        assert objects.applicability(key.split(".", 1)[1]).reason == "Space maps only"
    assert all(label.isHidden() for label in field_labels(window).values())
    assert field_box(window).isVisibleTo(panel(window)) == (shell == "legacy")
    assert set(FIELD_KEYS) <= window.shell.reachable()
    # Back to Rate: the group stays built (built once), hidden.
    assert objects.set("scatter_fill", "Rate")
    app.processEvents()
    assert field_box(window) is not None
    assert not field_box(window).isVisibleTo(panel(window))


def test_preset_through_the_edit_menu(make_window, app, shell):
    window = make_window()
    doc = space_gameplay_map()
    window.show_document(doc)
    window.template_provider = rock_provider(doc)
    window.controllers.objects.provider = window.template_provider
    app.processEvents()
    window._replace_shell(shell)
    objects = window.controllers.objects
    first = next(c for c in objects.provider.choices() if c.name == SMALL.upper())
    assert objects.set("placement_type", first)
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    app.processEvents()
    controls = field_controls(window, app)
    assert set(controls) == set(FIELD_KEYS) and not any(c.isHidden() for c in controls.values())
    assert not any(label.isHidden() for label in field_labels(window).values())
    if shell == "modern":
        assert not field_box(window).isVisibleTo(panel(window))
        window.shell.right_panel.focus_details("objects", "objects.scatter_depth")
        app.processEvents()
    assert field_box(window).isVisibleTo(panel(window))           # space: the rows show
    assert not controls["objects.scatter_z_min"].isEnabled()          # Zero: read-only
    action = window.command_actions["objects.z_spread_50"]
    assert action.text() == "Z spread ±50"
    assert action in window.scatter_field_menu.actions()
    before = state(window.document)
    app.processEvents()
    assert action.isEnabled()
    action.trigger()
    app.processEvents()
    assert objects.get("scatter_depth") == "Layer depth"
    assert objects.get("scatter_z_min") == -50.0 and objects.get("scatter_z_max") == 50.0
    assert state(window.document) == before
    assert controls["objects.scatter_z_min"].isEnabled()


def test_field_rows_follow_when_the_page_is_built_after_density(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    """The space-only Field box stays hidden on land when built after Density activates."""
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    window.controllers.objects.provider = window.template_provider
    objects = window.controllers.objects
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    app.processEvents()
    window._replace_shell("modern")
    controls = field_controls(window, app)
    assert set(controls) == set(FIELD_KEYS) and all(c.isHidden() for c in controls.values())
    assert all(label.isHidden() for label in field_labels(window).values())
    assert not field_box(window).isVisibleTo(panel(window))
    assert objects.set("scatter_fill", "Rate")
    app.processEvents()
    assert not field_box(window).isVisibleTo(panel(window))


def test_legacy_field_rows_follow_when_the_dock_is_built_after_density(make_window, app):
    """Legacy builds the Field group with the dock when the Density fill was
    chosen first (a Modern-to-Legacy switch): its land rows hide their
    captions all the same, and the box hides with the fill."""
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    window.controllers.objects.provider = window.template_provider
    objects = window.controllers.objects
    window._replace_shell("modern")
    assert objects.set("mode", "Scatter") and objects.set("scatter_fill", "Density")
    app.processEvents()
    window._replace_shell("legacy")
    app.processEvents()
    assert field_box(window) is not None
    controls = field_controls(window, app)
    assert set(controls) == set(FIELD_KEYS) and all(c.isHidden() for c in controls.values())
    assert all(label.isHidden() for label in field_labels(window).values())
    assert field_box(window).isVisibleTo(panel(window))
    assert objects.set("scatter_fill", "Rate")
    app.processEvents()
    assert not field_box(window).isVisibleTo(panel(window))
