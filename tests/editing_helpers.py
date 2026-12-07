"""Real, synthetic documents shared by Phase 2 editing tests."""
import numpy as np
import pytest

from tededit import kernel
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.document import MapDocument
from tededit.session import Session
from test_document_save import fx, make_map  # noqa: F401
from test_ui_shells import app, fake_3d, make_window  # noqa: F401
from test_settings import settings_map  # noqa: F401
from test_materialsets import material_map, incoming_tem  # noqa: F401

LOCKED = 2


def selected_record(objectid, type_crc, position, rotation, owner):
    """A real object record with every verified Selected Object mini."""
    import struct
    record = fx.modern_object_record(objectid, type_crc, position, rotation)
    tree, node = kernel.import_kernel_module("ted_templates").parse_record(record)
    minis = kernel._modules().objects._transform_minis(node)
    payload = b"".join(fx.mini(m.mini_id, bytes(m.payload)) for m in minis)
    # Mini 0x09 is the saved-behaviour count a first Marker Hint flips 0 -> 1.
    extra = (fx.mini(2, struct.pack("<I", owner)) + fx.mini(3, struct.pack("<f", 1.0))
             + fx.mini(0x0B, b"\0") + fx.mini(0x28, b"\1")
             + fx.mini(0x29, b"\0") + fx.mini(0x34, b"\0") + fx.mini(0x09, b"\0" * 4))
    return fx.chunk(0x44C,
        fx.chunk(0x454, fx.mini(0, b"\0"*8) + fx.mini(1, b"\0"*8))
        + fx.chunk(0x459, fx.chunk(0x4B0, payload+extra), container_bit=True), container_bit=True)


def object_map(kind="land", count=6):
    """Independent real records, including every verified Selected Object mini."""
    from pathlib import Path
    crc = kernel.import_kernel_module("crc").eaw_crc32
    records = [selected_record(11+i, crc("PROP_A" if i < 3 else "PROP_B"), (40+i*20, 60, i*5),
                               (3, 4, 15), i % 2) for i in range(count)]
    raw =(fx.land_map(*records, grid=fx.height_grid(33, 33, cells=[0]*1089,
           layers=fx.layer_list(fx.retail_like_names())), extra_terrain=fx.passability_chunk([1]*1089))
           if kind == "land" else fx.space_map(*records))
    return MapDocument.from_bytes(raw, Path("objects.ted"))


def pad_map(kind="land", count=6, pads=(11,)):
    """object_map() whose ``pads`` carry an empty build-pad leaf (0x476/c:1)."""
    from pathlib import Path
    m = kernel._modules()
    synth = kernel.import_kernel_module("ted_object_synth")
    ChunkNode, RawBody, SrcSpan = (getattr(m.format, name) for name in ("ChunkNode", "RawBody", "SrcSpan"))
    tree = m.format.parse(object_map(kind, count).preview_bytes)
    body = synth._chunk(1, synth._BUILD_BODY)
    for objectid in pads:
        record = m.objects._object_records(tree)[m.objects.resolve_objectid(tree, objectid)]
        record.body.children.append(ChunkNode(type_id=0x476, raw_size_word=0x80000000 | len(body),
                                              body=RawBody(body), src_span=SrcSpan(0, 0)))
    tree._source = None
    return MapDocument.from_bytes(tree.to_bytes(), Path("pads.ted"))


def fake_provider(document):
    from tededit.templates import TemplateProvider
    crc = kernel.import_kernel_module("crc").eaw_crc32
    module = kernel.import_kernel_module("ted_templates")
    provider = TemplateProvider(document, {crc(n): n for n in ("PROP_A", "PROP_B")})
    record = module.normalize_record(fx.modern_object_record(1, crc("INDEX_ONLY"), (0,0,0), (0,0,0)))
    template = module.Template("INDEX_ONLY", document.kind, record, False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, {"INDEX_ONLY": template})
    return provider


def retype_provider(document):
    """fake_provider with two more index templates: PROP_C, a record with
    every Selected Object mini and no team entry, and PROP_BARE, a bare
    record without an owner, health or any other 0x4B0 property mini."""
    crc = kernel.import_kernel_module("crc").eaw_crc32
    module = kernel.import_kernel_module("ted_templates")
    provider = fake_provider(document)
    templates = dict(provider.index.templates)
    for name, record in (
            ("PROP_C", selected_record(1, crc("PROP_C"), (0, 0, 0), (0, 0, 0), 0)),
            ("PROP_BARE", fx.modern_object_record(1, crc("PROP_BARE"), (0, 0, 0), (0, 0, 0)))):
        templates[name] = module.Template(name, document.kind, module.normalize_record(record), False)
    provider.index = module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, templates)
    return provider


def make_editable_map(tmp_path, heights, *, layers=None, objects=(), names=None, lock=None, passability=None,
                      bounds=None):
    """``names`` (64 slot names, default the retail-like ones), ``lock`` (64
    lock bytes, default none written), ``passability`` (codes per vertex,
    default every vertex Clear) and ``bounds`` (the playable rectangle
    ((min x, min y), (max x, max y)), default none written) are optional."""
    rows, cols = heights.shape
    layers = np.zeros_like(heights) if layers is None else layers
    cells = ((heights.astype(np.int64) & 0xffff) | (layers.astype(np.int64) << 16)).ravel().tolist()
    codes = [1] * (rows * cols) if passability is None else np.asarray(passability).ravel().tolist()
    extra = fx.passability_chunk(codes)
    if bounds is not None:
        extra += fx.land_bounds((*bounds[0], 0.), (*bounds[1], 0.))
    raw = fx.land_map(*objects, grid=fx.height_grid(cols, rows, cells=cells,
                      layers=fx.layer_list(fx.retail_like_names() if names is None else names, lock=lock)),
                      extra_terrain=extra)
    return MapDocument.from_bytes(raw, tmp_path / "editing.ted")


def path_map(tmp_path, size=65, slope=0, objects=()):
    """A saved ``size``-square editable land map for the Path tool (X4):
    heights rising ``slope`` raw units per column, slots 0-3 named and every
    slot unlocked (a lock can be set), and one fixture track (index 0) in the
    tracks leaf, so new_track, delete_track and the river rule run on it."""
    from test_features import helper
    heights = np.repeat((np.arange(size, dtype=np.int64) * slope)[None, :], size, axis=0).astype(np.int16)
    layers = np.zeros_like(heights)
    cells = ((heights.astype(np.int64) & 0xffff) | (layers.astype(np.int64) << 16)).ravel().tolist()
    raw = fx.land_map(*objects, grid=fx.height_grid(size, size, cells=cells,
                      layers=fx.layer_list(fx.retail_like_names(), lock=[0] * 64)),
                      extra_terrain=fx.passability_chunk([1] * (size * size)))
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    terrain = tree.find_all((("c", 1), ("c", 0x101)))[0]
    terrain.body.children.extend(fmt.parse(fx.chunk(9, helper("test_ted_tracks").track_bytes(),
                                                    container_bit=True)).roots)
    path = tmp_path / "path.ted"
    path.write_bytes(tree.to_bytes(use_cache=False))
    return MapDocument(path)


@pytest.fixture
def flat_map(tmp_path):
    return make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))


@pytest.fixture
def bumpy_map(tmp_path):
    values = np.zeros((33, 33), dtype=np.int16)
    values[16, 16:18] = (4096, 2048)
    return make_editable_map(tmp_path, values)


def selected_document(request):
    names = ("seated_map", "map_with_locked_slot", "land_map", "read_only_map", "big_map",
             "split_map", "two_layer_map", "bumpy_map", "flat_map")
    docs = [request.getfixturevalue(name) for name in names if name in request.fixturenames]
    if not docs:
        return request.getfixturevalue("flat_map")
    assert all(doc is docs[0] for doc in docs), "Multiple distinct editing documents requested"
    return docs[0]


@pytest.fixture
def hub(request, app):
    doc = selected_document(request)
    result = Controllers(Session(), prompts=Prompts())
    result.session.set_document("map", doc)
    result.configure_tools(doc, kernel.known_passability_codes())
    return result


@pytest.fixture
def legacy_window(request, make_window, app):
    window = make_window()
    window.show_document(selected_document(request))
    app.processEvents()
    return window


def heights(doc):
    return doc.heights


def roughness(doc):
    values = heights(doc).astype(np.float64)
    return sum(float(np.sum(np.diff(values, axis=axis) ** 2)) for axis in (0, 1))


@pytest.fixture
def read_only_map(make_map):
    doc, _ = make_map(33, 33, kind=2)
    assert doc.heights is not None and not doc.editable
    return doc


@pytest.fixture
def seated_map(tmp_path):
    return make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), objects=(
        fx.modern_object_record(11, 123, (320, 320, 0), (0, 0, 0)),
        fx.modern_object_record(12, 123, (330, 320, 75), (0, 0, 0)),
        fx.modern_object_record(13, 123, (20, 20, 100), (0, 0, 0))))


def object_offsets(doc):
    from tededit.terrain import sample_height
    world = doc.to_model().heights
    return tuple(o.position[2] - sample_height(world, *o.position[:2])
                 for o in sorted(doc.objects, key=lambda o: o.objectid))


def passability_at(doc, gx, gy):
    return int(doc.passability[gy, gx])


@pytest.fixture
def two_layer_map(tmp_path):
    layers = np.zeros((33, 33), dtype=np.uint8); layers[4:7, 4:7] = 2
    return make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), layers=layers)


@pytest.fixture
def split_map(tmp_path):
    layers = np.zeros((33, 33), dtype=np.uint8); layers[:, 16:] = 1
    return make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), layers=layers)


@pytest.fixture
def big_map(tmp_path):
    return make_editable_map(tmp_path, np.zeros((201, 201), dtype=np.int16))


@pytest.fixture
def map_with_locked_slot(material_map, tmp_path):
    doc, _ = material_map
    doc.set_field("terrain.layer_lock", {"slot": LOCKED}, 1)
    path = tmp_path / "locked.ted"; doc.save(path)
    return MapDocument(path)


@pytest.fixture
def tem_file(material_map, tmp_path):
    path = tmp_path / "incoming.tem"; path.write_bytes(incoming_tem(material_map[1]))
    return path


@pytest.fixture
def reports(hub):
    entries = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def layer_at(doc, gx, gy):
    return int(doc.layers[gy, gx])


def layers_right_half(doc):
    return doc.layers[:, 16:]


@pytest.fixture
def land_map(settings_map):
    return settings_map[0]


@pytest.fixture
def prompts(hub):
    return hub.prompts


@pytest.fixture
def png_65x65(tmp_path):
    from PySide6.QtGui import QColor, QImage
    image = QImage(65, 65, QImage.Format_RGB888)
    for y in range(65):
        for x in range(65):
            image.setPixelColor(x, y, QColor(x * 255 // 64, 0, 0))
    path = tmp_path / "ramp.png"; assert image.save(str(path), "PNG")
    return path


def changed_cells(doc, before, plane="layers"):
    return set(zip(*np.where(getattr(doc, plane) != before)))


def cells_within(gx, gy, radius, shape="circle"):
    return {(y, x) for y in range(max(0, int(gy-radius/20)), int(gy+radius/20)+1)
            for x in range(max(0, int(gx-radius/20)), int(gx+radius/20)+1)
            if (max(abs(x-gx), abs(y-gy)) if shape == "square" else np.hypot(x-gx, y-gy)) * 20 < radius}


from tededit.ui.d3d_view import D3DTerrainView


class TerrainPickingD3DView(D3DTerrainView):
    """Keep real state/picking/input; substitute only GPU scene work."""
    def _initialize_scene(self, renderer): pass
    def _sync_frame(self, renderer): pass
    def _scene_draws(self): return []


def event_pixel(view, world):
    from PySide6.QtCore import QPoint
    camera = view.effective_camera
    _, matrix, projection = camera.matrices(*view.view_size())
    clip = np.array((*world, 1.)) @ matrix @ projection
    ndc = clip[:3]/clip[3]
    width, height = view.view_size()
    return QPoint(round((ndc[0]+1)*width/2), round((1-ndc[1])*height/2))


def layered(doc, *, groups=(), layers=(), auto_layers=(), label="Layers"):
    """Set ``doc``'s groups, user layers and automatic-layer states through
    ``set_sidecar`` (one undo entry), keeping the rest of the sidecar."""
    from dataclasses import replace
    doc.set_sidecar(replace(doc.sidecar, groups=tuple(groups), layers=tuple(layers),
                            auto_layers=tuple(auto_layers)), label=label)
    return doc


def auto_map(doc):
    """object_map's types in automatic layers: PROP_A Props, PROP_B Units."""
    crc = kernel.import_kernel_module("crc").eaw_crc32
    doc.automatic_layers = {crc("PROP_A"): "Other props", crc("PROP_B"): "Units"}
    return doc


MIRROR_OBJECTS = ((11, "PROP_A", (100., 200., 0.)), (12, "PROP_A", (540., 200., 0.)),
                  (13, "Team_00_Base_Position_Marker", (100., 400., 0.)),
                  (14, "Team_01_Base_Position_Marker", (540., 400., 0.)),
                  (15, "PROP_B", (320., 320., 0.)))


def mirror_heights(seed=7):
    """33 x 33 int16 heights and uint8 slots, exactly X-symmetric (and not
    Y-symmetric)."""
    rng = np.random.default_rng(seed)
    heights = rng.integers(0, 400, (33, 33)).astype(np.int16)
    heights[:, 17:] = heights[:, 15::-1]
    layers = rng.integers(0, 3, (33, 33)).astype(np.uint8)
    layers[:, 17:] = layers[:, 15::-1]
    return heights, layers


def mirror_map(tmp_path, *, heights=None, layers=None, objects=MIRROR_OBJECTS, name="mirror.ted",
               bounds=((20., 20.), (620., 620.))):
    """A saved 33 x 33 land map whose heights, slots and objects are exactly
    X-symmetric: PROP_A at (100, 200) and (540, 200), the Team_00 and
    Team_01 base markers at (100, 400) and (540, 400), PROP_B on the axis
    at (320, 320); playable bounds ``bounds`` (symmetric by default)."""
    crc = kernel.import_kernel_module("crc").eaw_crc32
    base_heights, base_layers = mirror_heights()
    heights = base_heights if heights is None else np.asarray(heights, np.int16)
    if layers is None:
        layers = base_layers if heights.shape == base_layers.shape else np.zeros(heights.shape, np.uint8)
    layers = np.asarray(layers, np.uint8)
    rows, cols = heights.shape
    cells = ((heights.astype(np.int64) & 0xffff) | (layers.astype(np.int64) << 16)).ravel().tolist()
    records = [fx.modern_object_record(oid, crc(type_name), position, (0, 0, 0))
               for oid, type_name, position in objects]
    extra = fx.passability_chunk([1] * heights.size)
    if bounds is not None:
        extra += fx.land_bounds((*bounds[0], 0.), (*bounds[1], 0.))
    raw = fx.land_map(*records, grid=fx.height_grid(cols, rows, cells=cells,
                                                           layers=fx.layer_list(fx.retail_like_names())),
                      extra_terrain=extra)
    path = tmp_path / name
    path.write_bytes(raw)
    return MapDocument(path)


def mirror_provider(document):
    """A provider naming mirror_map's types."""
    from tededit.templates import TemplateProvider
    crc = kernel.import_kernel_module("crc").eaw_crc32
    return TemplateProvider(document, {crc(n): n for _, n, _ in MIRROR_OBJECTS})
