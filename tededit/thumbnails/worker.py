"""Line-delimited thumbnail worker. Only this process touches native rendering."""
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from ..d3d.objects import ObjectAssetCache, ObjectRequest, load_object_assets, model_key
from ..gamedata import type_crc
from .cache import YAWS
from .identity import from_policy


def renderer_version(backend):
    if backend == 'fake':
        return 'fake-1'
    from ..d3d.renderer import DLL_PATH, RENDERER_VERSION
    if not DLL_PATH.is_file():
        return f'{RENDERER_VERSION}:unavailable'
    stat = DLL_PATH.stat()
    return f'{RENDERER_VERSION}:{stat.st_size}:{stat.st_mtime_ns}'


def load_job_assets(job, data=None, xml=None, cache=None):
    data = data or from_policy(job['asset_policy'], cache_root=job.get('cache_root'))
    xml = xml or from_policy(job['xml_policy'], cache_root=job.get('cache_root'))
    cache = cache or ObjectAssetCache()
    # Captures use a fixed neutral colour, so never load game faction colours.
    cache.factions = ()
    assets = load_object_assets(data, ObjectRequest(job['kind'], (type_crc(job['type']),)),
                                cache, xml_gamedata=xml)
    otype = assets.types.get(type_crc(job['type']))
    if otype is None or not otype.model or model_key(otype) not in assets.models:
        raise ValueError('No usable model for this type')
    return assets


def _png(image):
    from PySide6.QtCore import QBuffer, QIODevice
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, 'PNG'):
        raise OSError('Could not encode thumbnail PNG')
    return bytes(buffer.data())


def fake_png(assets, type_name, size, yaw, data):
    """Deterministic nonuniform pixels from the resolved bytes and XML scale."""
    import numpy as np
    from PySide6.QtGui import QImage
    otype = assets.types[type_crc(type_name)]
    seed = hashlib.sha256(data.read('DATA/ART/MODELS/' + model_key(otype)))
    for name, raw in sorted(assets.textures.items()):
        seed.update(name.encode('utf-8'))
        seed.update(raw)
    seed.update(json.dumps([otype.scale, yaw], separators=(',', ':')).encode('utf-8'))
    digest = seed.digest()
    y, x = np.indices((size, size))
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    for c in range(3):
        rgba[..., c] = (digest[c] + x * (digest[c + 3] % 7 + 1) + y * (digest[c + 6] % 7 + 1)) % 256
    rgba[..., 3] = 255
    image = QImage(rgba.data, size, size, rgba.strides[0], QImage.Format.Format_RGBA8888)
    image.setDotsPerMeterX(3937)
    image.setDotsPerMeterY(3937)
    return _png(image)


class D3DBackend:
    def __init__(self, data):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QWidget
        from ..d3d.renderer import DLL_PATH, Renderer
        if not DLL_PATH.is_file():
            raise RuntimeError('Thumbnails need the Direct3D 9 renderer')
        self.app = QApplication.instance() or QApplication([])
        if self.app.platformName().lower() != 'windows':
            raise RuntimeError('Thumbnails need the Direct3D 9 renderer')
        self.window = QWidget()
        self.window.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.window.resize(256, 256)
        self.renderer = Renderer(int(self.window.winId()), 256, 256)
        from ..d3d.effects import EffectLibrary
        self.effects = EffectLibrary(data)

    def render(self, assets, name, size, yaw):
        from PySide6.QtGui import QImage
        from ..tools.render_capture import capture_object
        rgba = capture_object(self.renderer, self.effects, assets, name, size, yaw)
        return _png(QImage(rgba.data, size, size, rgba.strides[0], QImage.Format.Format_RGBA8888))

    def close(self):
        self.renderer.close()
        self.window.close()


def _restore_standard_streams():
    """Windowed frozen builds omit Python streams, even with inherited handles."""
    if sys.platform != 'win32':
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.GetStdHandle.argtypes = (wintypes.DWORD,)
    api.GetStdHandle.restype = wintypes.HANDLE
    for name, handle_id, flags, mode in (
            ('stdin', -10, os.O_RDONLY, 'r'), ('stdout', -11, os.O_WRONLY, 'w'),
            ('stderr', -12, os.O_WRONLY, 'w')):
        if getattr(sys, name) is None:
            handle = api.GetStdHandle(handle_id)
            if handle and handle != ctypes.c_void_p(-1).value:
                fd = msvcrt.open_osfhandle(handle, flags | os.O_BINARY)
                setattr(sys, name, os.fdopen(fd, mode, encoding='utf-8', buffering=1))


def main():
    _restore_standard_streams()
    backend_name = os.environ.get('TEDEDIT_THUMBNAIL_BACKEND', 'd3d')
    current_policy = None
    data = xml = cache = backend = None
    try:
        for line in _input_lines():
            job = json.loads(line)
            result = {key: job[key] for key in ('type', 'kind', 'digest', 'generation')}
            fault = os.environ.get('TEDEDIT_THUMBNAIL_FAULT', '')
            if fault == 'crash:' + job['type']:
                os._exit(17)
            if fault == 'hang:' + job['type']:
                while True:
                    time.sleep(60)
            if fault == 'garbage:' + job['type']:
                print('not a JSON result', flush=True)
                continue
            if fault == 'noisy:' + job['type']:
                for _ in range(320):
                    sys.stderr.write('x' * 65536)
                sys.stderr.flush()
            try:
                # Third-party parsers/renderers must never contaminate the protocol.
                with redirect_stdout(sys.stderr):
                    policies = (job['asset_policy'], job['xml_policy'])
                    if policies != current_policy:
                        if backend is not None:
                            backend.close()
                        data = from_policy(job['asset_policy'], cache_root=job.get('cache_root'))
                        xml = from_policy(job['xml_policy'], cache_root=job.get('cache_root'))
                        cache = ObjectAssetCache()
                        backend = D3DBackend(data) if backend_name == 'd3d' else None
                        if backend_name not in ('fake', 'd3d'):
                            raise ValueError('Unknown thumbnail backend')
                        current_policy = policies
                    assets = load_job_assets(job, data, xml, cache)
                    out = Path(job['out'])
                    run_id, separator, generation = out.name.rpartition('-')
                    if (len(run_id) != 32 or any(c not in '0123456789abcdef' for c in run_id)
                            or not separator or generation != str(job['generation'])
                            or out.parent.name != 'staging'):
                        raise ValueError('Worker output must be generation staging')
                    out.mkdir(parents=True, exist_ok=True)
                    for suffix, size, yaw in [('', job['size'], 0)] + [
                            (f'-{yaw}', job['stills'], yaw) for yaw in YAWS]:
                        png = (backend.render(assets, job['type'], size, yaw) if backend is not None
                               else fake_png(assets, job['type'], size, yaw, data))
                        (out / f"{job['digest']}{suffix}.png").write_bytes(png)
                    result['ok'] = True
            except Exception as exc:
                result.update(ok=False, reason=str(exc))
            print(json.dumps(result, ensure_ascii=True), flush=True)
    finally:
        if backend is not None:
            backend.close()
    return 0


def _input_lines():
    """File-channel compatibility for hosts where Qt named pipes are unavailable."""
    follow = os.environ.get('TEDEDIT_THUMBNAIL_TAIL_INPUT') == '1'
    while True:
        line = sys.stdin.readline()
        if line:
            yield line
        elif follow:
            time.sleep(.01)
        else:
            return


if __name__ == '__main__':
    raise SystemExit(main())
