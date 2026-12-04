// Single-device renderer. Call everything on the HWND's GUI thread.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>  // Must precede the legacy DirectX SDK headers.
#include <d3d9.h>
#include <d3dx9.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#define TR_API extern "C" __declspec(dllexport) int __cdecl
#define TR_CATCH catch (const std::exception& e) { return fail(e.what()); } \
                 catch (...) { return fail("Unexpected native exception"); }

namespace {
constexpr int ERROR_NATIVE = -1, UNKNOWN_KEY = -2, INVALID_ARGUMENT = -3;
constexpr int NOT_READY = -4, WINDOW_LOST = -5, FRAME_SKIPPED = 1;
constexpr int kShaderLevelMax = 3, kWaterLevelMax = 2;
constexpr int kShaderFixedFunctionLevel = 0, kShaderDx8Level = 1, kShaderDx8AtiLevel = 2;
constexpr int kWaterLowLevel = 0, kWaterMediumLevel = 1;
int requested_shader_level = kShaderLevelMax, requested_water_level = kWaterLevelMax;
int current_shader_level = kShaderLevelMax, current_water_level = kWaterLevelMax;
char last_error[4096] = {};
// Set when the process is terminating: other DLLs (d3d9, d3dx9) may already be
// gone, so global COM pointers must be abandoned rather than released.
bool process_exiting = false;

void copy_text(char* out, int len, const char* text) {
    if (out && len > 0) {
        const size_t n = std::min(std::strlen(text), static_cast<size_t>(len - 1));
        std::memcpy(out, text, n);
        out[n] = '\0';
    }
}
int fail(const char* text, int status = ERROR_NATIVE) {
    copy_text(last_error, sizeof(last_error), text);
    return status;
}
int result(HRESULT hr, const char* operation) {
    if (SUCCEEDED(hr)) return 0;
    std::snprintf(last_error, sizeof(last_error), "%s failed (HRESULT 0x%08lX)",
                  operation, static_cast<unsigned long>(hr));
    return ERROR_NATIVE;
}
template<class T> struct Com {
    T* p = nullptr;
    Com() = default;
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;
    Com(Com&& other) noexcept : p(other.p) { other.p = nullptr; }
    Com& operator=(Com&& other) noexcept {
        if (this != &other) { reset(); p = other.p; other.p = nullptr; }
        return *this;
    }
    ~Com() { reset(); }
    void reset() { if (p && !process_exiting) p->Release(); p = nullptr; }
    T* operator->() const { return p; }
};
struct Vertex { float position[3], normal[3]; unsigned int colour; };
static_assert(sizeof(Vertex) == 28, "Vertex declaration stride");
static_assert(sizeof(D3DLIGHT9) == 104 && sizeof(D3DMATERIAL9) == 68, "Fixed-function ABI");
// Raw vertex and index bytes. fvf 0 selects the terrain declaration (Vertex)
// unless the mesh carries its own vertex elements (ALO object formats); prims
// use an FVF with their own stride and 16- or 32-bit (or no) indices.
struct Mesh {
    std::vector<unsigned char> vertices, indices;
    std::vector<D3DVERTEXELEMENT9> elements;
    UINT stride = 0, vertex_count = 0, index_count = 0, index_size = 4;
    DWORD fvf = 0;
    Com<IDirect3DVertexBuffer9> vb;
    Com<IDirect3DIndexBuffer9> ib;
    Com<IDirect3DVertexDeclaration9> declaration;
};
// FILE textures hold original DDS/TGA bytes and ALPHA ones a coverage raster.
// TARGET and CUBE are A8R8G8B8 render targets with their own D24S8 depth;
// their contents are lost on reset and are re-rendered by the caller. BAKED
// keeps a SYSTEMMEM mip chain (a 9Ex stand-in for MANAGED) and re-uploads it.
enum { TEXTURE_FILE = 0, TEXTURE_ALPHA = 1, TEXTURE_TARGET = 2, TEXTURE_CUBE = 3, TEXTURE_BAKED = 4 };
struct Texture {
    std::vector<char> bytes;
    std::vector<unsigned char> alpha;
    int width = 0, height = 0, kind = TEXTURE_FILE;
    bool managed = false;
    Com<IDirect3DTexture9> texture;
    Com<IDirect3DCubeTexture9> cube;
    Com<IDirect3DSurface9> depth;
    Com<IDirect3DTexture9> system;
};
IDirect3DBaseTexture9* base(const Texture& t) {
    if (t.cube.p) return t.cube.p;
    return t.texture.p;
}
// Ten int32 fields, exactly matching Python Draw (40 bytes).
// topology 0 draws indexed triangles; 1 draws a non-indexed line list, where
// start_index is the first vertex and primitive_count counts lines; 2 draws
// nothing and clears depth and stencil (the engine's background-to-scene
// Clear(D3DCLEAR_ZBUFFER | D3DCLEAR_STENCIL)), every other field -1 or 0.
// post_preset applies after BeginPass (the engine's prim overrides), texture
// binds device stage 0 and texture_transform sets D3DTS_TEXTURE0; -1 skips each.
// topology 3 draws a non-indexed triangle list (start_index is the first
// vertex) with identity world/view/projection transforms: the shadow darken
// quads, whose vertices are already in clip space. topology 4 draws nothing
// and copies the current render target into the frame-copy texture (the
// engine's StretchRect before StencilDarkenFinalBlur); a later draw's texture
// FRAME_TEXTURE (-2) binds that copy to stages 0..3.
// Phase 7 (post-processing) adds three more records that draw nothing, with
// every field other than those named -1 or 0:
// topology 5 copies the current render target into the 2D render target
// `texture` (StretchRect, point filter: the engine's scene and distortion
// copies); topology 6 clears the current render target's colour only to the
// D3DCOLOR in start_index (the heat phase's Clear(TARGET, 0x008080FF));
// topology 7 makes the 2D render target `texture` the render target with no
// depth surface and a viewport of its size (the bloom chain), or with texture
// -1 restores the frame's own target, depth surface and viewport.
struct Draw {
    int effect, mesh, start_index, primitive_count, block, preset;
    int post_preset, texture, topology, texture_transform;
};
static_assert(sizeof(Draw) == 40, "Draw ABI stride");
enum { TOPOLOGY_TRIANGLES = 0, TOPOLOGY_LINES = 1, TOPOLOGY_CLEAR_DEPTH = 2,
       TOPOLOGY_SCREEN = 3, TOPOLOGY_COPY_FRAME = 4, TOPOLOGY_COPY_TARGET = 5,
       TOPOLOGY_CLEAR_COLOUR = 6, TOPOLOGY_SET_TARGET = 7 };
constexpr int FRAME_TEXTURE = -2;
// STATE_MATERIAL selects one of the fixed-function materials by index;
// STATE_TRANSFORM sets transform `state` (VIEW, PROJECTION or WORLD) to the
// matrix stored with tr_set_texture_transform under id `value` (Phase 8: the
// engine draws prims with a depth-biased projection).
enum { STATE_RENDER = 0, STATE_STAGE = 1, STATE_SAMPLER = 2, STATE_MATERIAL = 3, STATE_TRANSFORM = 4 };
struct StateEntry { DWORD kind, stage, state, value; };
// How a block value was set, so a reset rebuilds it with the same call (a
// float4x3 palette set from 4x4 matrices has no raw-byte equivalent).
enum ValueKind { VALUE_TEXTURE = 0, VALUE_MATRIX = 1, VALUE_MATRIX_ARRAY = 2, VALUE_VECTOR = 3, VALUE_FLOATS = 4 };
struct BlockValue {
    D3DXHANDLE parameter; std::vector<float> data; int texture = -1; ValueKind kind = VALUE_TEXTURE;
};
// A D3DX parameter block (handle), or a direct block (Phase 5b,
// tr_record_blocks): its values only, set with the recorded calls when a
// draw applies it, which records far faster than a D3DX block.
struct ParamBlock {
    int effect = -1; D3DXHANDLE handle = nullptr; std::vector<BlockValue> values; bool direct = false;
};
std::vector<ParamBlock> param_blocks;
std::vector<std::vector<StateEntry>> presets;
std::vector<D3DMATRIX> texture_transforms;
// Per-frame fixed-function inputs for prims: set on every draw after the
// baseline state block is reapplied.
struct FixedFunction {
    bool set = false;
    D3DMATRIX world = {}, view = {}, projection = {};
    std::vector<D3DLIGHT9> lights;
    std::vector<D3DMATERIAL9> materials;
} fixed_function;
int recording_effect = -1;
std::vector<BlockValue> recording_values;
// Keep a value set while recording a block, to rebuild the block after a
// reset with the same call: a texture id, or the floats and the setter.
void record_value(int id, D3DXHANDLE parameter, ValueKind kind, const float* data, size_t count, int texture = -1) {
    if (recording_effect != id) return;
    BlockValue value; value.parameter = parameter; value.texture = texture; value.kind = kind;
    if (data) value.data.assign(data, data + count);
    recording_values.push_back(std::move(value));
}
// passes: the technique's passes a draw runs. The engine (FUN_140127800)
// leaves out a last pass annotated AlamoCleanup, which only resets states the
// frame's state block restores anyway; drawing it would draw the geometry
// again with the previous pass's shaders. only_pass (tr_set_effect_pass)
// restricts draws to one pass, as the engine's post passes do.
struct Effect {
    Com<ID3DXEffect> effect;
    D3DXHANDLE technique = nullptr;
    UINT passes = 0;
    int only_pass = -1;
};
struct TextureBinding { int effect; D3DXHANDLE parameter; int texture; };
Com<IDirect3D9Ex> d3d;
Com<IDirect3DDevice9Ex> device;
using AlphaStagingKey = std::tuple<UINT, UINT, D3DFORMAT>;
std::map<AlphaStagingKey, Com<IDirect3DTexture9>> alpha_staging_textures;
Com<ID3DXEffectPool> pool;
Com<IDirect3DVertexDeclaration9> declaration;
Com<IDirect3DSurface9> capture_target, capture_depth, capture_readback;
int capture_width = 0, capture_height = 0;
// The frame copy (TOPOLOGY_COPY_FRAME), sized lazily to the render target.
Com<IDirect3DTexture9> frame_copy;
UINT frame_copy_width = 0, frame_copy_height = 0;
// A8R8G8B8 keeps destination alpha for soft shadows (StencilDarkenToAlpha);
// D3DFMT_UNKNOWN (the desktop format) is the fallback.
D3DFORMAT back_buffer_format = D3DFMT_A8R8G8B8;
// The device adapter's PCI vendor id (D3DADAPTER_IDENTIFIER9 VendorId), which
// the engine compares with techniques' VENDOR_FILTER_n annotations.
DWORD adapter_vendor = 0;
std::vector<Mesh> meshes;
std::vector<Texture> textures;
std::vector<Effect> effects;
std::vector<TextureBinding> texture_bindings;
HWND window = nullptr;
// View pixels and allocated swap-chain pixels are independent. All scene
// matrices/targets use the view (or an explicit auxiliary target) size.
int width = 1, height = 1;
int back_buffer_width = 1, back_buffer_height = 1;
bool reset_pending = false, effects_lost = false;
// Successful device resets so far: render-target contents are lost on each.
int reset_generation = 0;
// Count actual successful ResetEx calls, even if resource rebuilding fails.
int reset_count = 0;

BOOL CALLBACK monitor_size(HMONITOR monitor, HDC, LPRECT, LPARAM data) {
    auto* size = reinterpret_cast<SIZE*>(data);
    MONITORINFOEXW info = {};
    info.cbSize = sizeof(info);
    DEVMODEW mode = {};
    mode.dmSize = sizeof(mode);
    // Display modes are physical pixels, unaffected by process DPI awareness.
    if (GetMonitorInfoW(monitor, reinterpret_cast<MONITORINFO*>(&info)) &&
        EnumDisplaySettingsExW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode, 0)) {
        size->cx = std::max(size->cx, static_cast<LONG>(mode.dmPelsWidth));
        size->cy = std::max(size->cy, static_cast<LONG>(mode.dmPelsHeight));
    }
    return TRUE;
}
SIZE required_back_buffer() {
    SIZE size = {std::max(width, back_buffer_width), std::max(height, back_buffer_height)};
    EnumDisplayMonitors(nullptr, nullptr, monitor_size, reinterpret_cast<LPARAM>(&size));
    // Keep the high-water allocation when a screen disappears. Shrinking it
    // would introduce a reset even though the view still fits.
    return size;
}
HRESULT set_viewport(const D3DVIEWPORT9& viewport) {
    HRESULT hr = device->SetViewport(&viewport);
    const RECT rect = {static_cast<LONG>(viewport.X), static_cast<LONG>(viewport.Y),
                       static_cast<LONG>(viewport.X + viewport.Width),
                       static_cast<LONG>(viewport.Y + viewport.Height)};
    if (SUCCEEDED(hr)) hr = device->SetScissorRect(&rect);
    return hr;
}
HRESULT view_viewport() {
    const D3DVIEWPORT9 viewport = {0, 0, static_cast<DWORD>(width), static_cast<DWORD>(height), 0.0f, 1.0f};
    return set_viewport(viewport);
}

bool occupied(const Effect& e) { return e.effect.p != nullptr; }
bool occupied(const Mesh& m) { return m.vertex_count > 0; }
bool occupied(const Texture& t) { return !t.bytes.empty() || !t.alpha.empty() || t.kind >= TEXTURE_TARGET; }
template<class T> bool valid_id(int id, const std::vector<T>& values) {
    return id >= 0 && static_cast<size_t>(id) < values.size() && occupied(values[id]);
}
template<class T> int store_resource(T&& value, std::vector<T>& values) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (!occupied(values[i])) { values[i] = std::move(value); return static_cast<int>(i); }
    }
    if (values.size() >= INT_MAX) return fail("Resource ID limit reached");
    const int id = static_cast<int>(values.size());
    values.push_back(std::move(value));
    return id;
}
void release_capture() {
    capture_target.reset(); capture_depth.reset(); capture_readback.reset();
    capture_width = capture_height = 0;
    frame_copy.reset(); frame_copy_width = frame_copy_height = 0;
}
int ready() {
    return device.p && !reset_pending ? 0 : fail("Renderer is not ready", NOT_READY);
}
D3DPRESENT_PARAMETERS presentation() {
    D3DPRESENT_PARAMETERS pp = {};
    const SIZE size = required_back_buffer();
    pp.BackBufferWidth = static_cast<UINT>(size.cx);
    pp.BackBufferHeight = static_cast<UINT>(size.cy);
    pp.BackBufferFormat = back_buffer_format;
    pp.BackBufferCount = 1;
    // PresentEx source/destination rectangles require COPY and one buffer.
    pp.SwapEffect = D3DSWAPEFFECT_COPY;
    pp.hDeviceWindow = window;
    pp.Windowed = TRUE;
    pp.EnableAutoDepthStencil = TRUE;
    pp.AutoDepthStencilFormat = D3DFMT_D24S8;
    pp.PresentationInterval = D3DPRESENT_INTERVAL_IMMEDIATE;
    return pp;
}
HRESULT make_declaration() {
    const D3DVERTEXELEMENT9 elements[] = {
        {0, 0, D3DDECLTYPE_FLOAT3, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
        {0, 12, D3DDECLTYPE_FLOAT3, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_NORMAL, 0},
        {0, 24, D3DDECLTYPE_D3DCOLOR, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_COLOR, 0},
        D3DDECL_END()
    };
    return device->CreateVertexDeclaration(elements, &declaration.p);
}
HRESULT upload(Mesh& mesh) {
    mesh.vb.reset(); mesh.ib.reset(); mesh.declaration.reset();
    if (!mesh.elements.empty()) {
        const HRESULT decl = device->CreateVertexDeclaration(mesh.elements.data(), &mesh.declaration.p);
        if (FAILED(decl)) return decl;
    }
    const UINT vb_size = static_cast<UINT>(mesh.vertices.size());
    HRESULT hr = device->CreateVertexBuffer(vb_size, D3DUSAGE_WRITEONLY, mesh.fvf,
                                            D3DPOOL_DEFAULT, &mesh.vb.p, nullptr);
    if (FAILED(hr)) return hr;
    void* data = nullptr;
    hr = mesh.vb->Lock(0, 0, &data, 0);
    if (FAILED(hr)) return hr;
    std::memcpy(data, mesh.vertices.data(), vb_size);
    hr = mesh.vb->Unlock();
    if (FAILED(hr) || !mesh.index_count) return hr;
    const UINT ib_size = static_cast<UINT>(mesh.indices.size());
    hr = device->CreateIndexBuffer(ib_size, D3DUSAGE_WRITEONLY,
        mesh.index_size == 2 ? D3DFMT_INDEX16 : D3DFMT_INDEX32, D3DPOOL_DEFAULT, &mesh.ib.p, nullptr);
    if (FAILED(hr)) return hr;
    hr = mesh.ib->Lock(0, 0, &data, 0);
    if (FAILED(hr)) return hr;
    std::memcpy(data, mesh.indices.data(), ib_size);
    return mesh.ib->Unlock();
}
HRESULT apply_states(const std::vector<StateEntry>& states) {
    HRESULT hr = S_OK;
    for (const auto& e : states) {
        if (e.kind == STATE_RENDER) hr = device->SetRenderState(static_cast<D3DRENDERSTATETYPE>(e.state), e.value);
        else if (e.kind == STATE_STAGE)
            hr = device->SetTextureStageState(e.stage, static_cast<D3DTEXTURESTAGESTATETYPE>(e.state), e.value);
        else if (e.kind == STATE_MATERIAL)
            hr = e.value < fixed_function.materials.size()
                ? device->SetMaterial(&fixed_function.materials[e.value]) : D3DERR_INVALIDCALL;
        else if (e.kind == STATE_TRANSFORM)
            hr = e.value < texture_transforms.size()
                ? device->SetTransform(static_cast<D3DTRANSFORMSTATETYPE>(e.state), &texture_transforms[e.value])
                : D3DERR_INVALIDCALL;
        else hr = device->SetSamplerState(e.stage, static_cast<D3DSAMPLERSTATETYPE>(e.state), e.value);
        if (FAILED(hr)) break;
    }
    return hr;
}
HRESULT apply_fixed_function() {
    if (!fixed_function.set) return S_OK;
    HRESULT hr = device->SetTransform(D3DTS_WORLD, &fixed_function.world);
    if (SUCCEEDED(hr)) hr = device->SetTransform(D3DTS_VIEW, &fixed_function.view);
    if (SUCCEEDED(hr)) hr = device->SetTransform(D3DTS_PROJECTION, &fixed_function.projection);
    for (DWORD i = 0; i < fixed_function.lights.size() && SUCCEEDED(hr); ++i) {
        hr = device->SetLight(i, &fixed_function.lights[i]);
        if (SUCCEEDED(hr)) hr = device->LightEnable(i, TRUE);
    }
    if (SUCCEEDED(hr)) hr = device->SetMaterial(&fixed_function.materials[0]);
    return hr;
}
bool is_cube_dds(const std::vector<char>& bytes) {
    // "DDS " magic, then DDS_HEADER: dwCaps2 sits at header offset 108.
    if (bytes.size() < 128 || std::memcmp(bytes.data(), "DDS ", 4)) return false;
    DWORD caps2 = 0;
    std::memcpy(&caps2, bytes.data() + 4 + 108, sizeof(caps2));
    return (caps2 & 0x200) != 0;  // DDSCAPS2_CUBEMAP
}
HRESULT upload(Texture& texture) {
    texture.texture.reset(); texture.cube.reset(); texture.depth.reset();
    const UINT w = static_cast<UINT>(texture.width), h = static_cast<UINT>(texture.height);
    if (texture.kind == TEXTURE_TARGET || texture.kind == TEXTURE_CUBE) {
        HRESULT hr = texture.kind == TEXTURE_CUBE
            ? device->CreateCubeTexture(w, 1, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT, &texture.cube.p, nullptr)
            : device->CreateTexture(w, h, 1, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT, &texture.texture.p, nullptr);
        if (SUCCEEDED(hr)) hr = device->CreateDepthStencilSurface(w, h, D3DFMT_D24S8, D3DMULTISAMPLE_NONE, 0, TRUE,
                                                                 &texture.depth.p, nullptr);
        return hr;
    }
    if (texture.kind == TEXTURE_BAKED) {
        HRESULT hr = device->CreateTexture(w, h, texture.system->GetLevelCount(), 0, D3DFMT_A8R8G8B8,
                                           D3DPOOL_DEFAULT, &texture.texture.p, nullptr);
        if (SUCCEEDED(hr)) hr = device->UpdateTexture(texture.system.p, texture.texture.p);
        return hr;
    }
    if (!texture.alpha.empty()) {
        HRESULT hr = E_FAIL;
        D3DFORMAT format = D3DFMT_A4R4G4B4;
        // This renderer only creates 9Ex devices, which reject MANAGED.
        texture.managed = false;
        for (D3DFORMAT candidate : {D3DFMT_A4R4G4B4, D3DFMT_A8R8G8B8}) {
            format = candidate;
            hr = device->CreateTexture(w, h, 1, 0, format, D3DPOOL_DEFAULT, &texture.texture.p, nullptr);
            if (SUCCEEDED(hr)) break;
        }
        if (FAILED(hr)) return hr;
        const auto entry = alpha_staging_textures.try_emplace(AlphaStagingKey{w, h, format}).first;
        Com<IDirect3DTexture9>& staging = entry->second;
        if (!staging.p) {
            hr = device->CreateTexture(w, h, 1, 0, format, D3DPOOL_SYSTEMMEM, &staging.p, nullptr);
            if (FAILED(hr)) {
                alpha_staging_textures.erase(entry);
                return hr;
            }
        }
        D3DLOCKED_RECT lock = {};
        // Lock the entire level to mark it dirty again after each UpdateTexture.
        hr = staging->LockRect(0, &lock, nullptr, 0);
        if (FAILED(hr)) {
            alpha_staging_textures.erase(entry);
            return hr;
        }
        for (int y = 0; y < texture.height; ++y) {
            auto* row = static_cast<unsigned char*>(lock.pBits) + static_cast<size_t>(y) * lock.Pitch;
            for (int x = 0; x < texture.width; ++x) {
                const unsigned char alpha = texture.alpha[static_cast<size_t>(y) * texture.width + x];
                if (format == D3DFMT_A4R4G4B4)
                    reinterpret_cast<unsigned short*>(row)[x] = static_cast<unsigned short>((alpha >> 4) << 12 | 0x0FFF);
                else reinterpret_cast<DWORD*>(row)[x] = (static_cast<DWORD>(alpha) << 24) | 0x00FFFFFF;
            }
        }
        hr = staging->UnlockRect(0);
        if (SUCCEEDED(hr)) hr = device->UpdateTexture(staging.p, texture.texture.p);
        if (FAILED(hr)) alpha_staging_textures.erase(entry);
        return hr;
    }
    // June 2010 D3DX uses DEFAULT (rather than MANAGED) on a 9Ex device.
    // A DDS whose dwCaps2 has DDSCAPS2_CUBEMAP becomes a cube texture
    // (object reflection maps); everything else stays 2D as before.
    if (is_cube_dds(texture.bytes))
        return D3DXCreateCubeTextureFromFileInMemory(device.p, texture.bytes.data(),
            static_cast<UINT>(texture.bytes.size()), &texture.cube.p);
    return D3DXCreateTextureFromFileInMemory(device.p, texture.bytes.data(),
        static_cast<UINT>(texture.bytes.size()), &texture.texture.p);
}
int rebind_textures() {
    // Replaying setter order also restores shared pool parameters after an old
    // effect/texture is unbound during replacement.
    for (const auto& binding : texture_bindings)
        if (result(effects[binding.effect].effect->SetTexture(binding.parameter,
                   base(textures[binding.texture])), "Rebind texture")) return ERROR_NATIVE;
    return 0;
}
void destroy() {
    release_capture();
    alpha_staging_textures.clear();
    texture_bindings.clear();
    for (auto& b : param_blocks)
        if (b.handle) effects[b.effect].effect->DeleteParameterBlock(b.handle);
    param_blocks.clear(); presets.clear(); recording_values.clear(); recording_effect = -1;
    texture_transforms.clear(); fixed_function = FixedFunction{};
    effects.clear(); meshes.clear(); textures.clear(); declaration.reset();
    pool.reset(); device.reset(); d3d.reset(); window = nullptr;
    reset_pending = effects_lost = false;
}
HRESULT replay_value(ID3DXEffect* e, const BlockValue& value) {
    const float* data = value.data.data();
    const UINT count = static_cast<UINT>(value.data.size());
    switch (value.kind) {
    case VALUE_TEXTURE: return e->SetTexture(value.parameter, base(textures[value.texture]));
    case VALUE_MATRIX: return e->SetMatrix(value.parameter, reinterpret_cast<const D3DXMATRIX*>(data));
    case VALUE_MATRIX_ARRAY:
        return e->SetMatrixArray(value.parameter, reinterpret_cast<const D3DXMATRIX*>(data), count / 16);
    case VALUE_VECTOR: return e->SetVector(value.parameter, reinterpret_cast<const D3DXVECTOR4*>(data));
    case VALUE_FLOATS: return e->SetFloatArray(value.parameter, data, count);
    }
    return E_FAIL;
}
int reset_device() {
    if (!IsWindow(window)) return fail("Renderer window was destroyed", WINDOW_LOST);
    if (recording_effect >= 0) return fail("End parameter recording before reset", INVALID_ARGUMENT);
    reset_pending = true;
    alpha_staging_textures.clear();
    // Repeat this cleanup on retries too: a failed reconstruction may have
    // created some new blocks/textures after the previous successful ResetEx.
    for (auto& b : param_blocks) {
        if (b.effect < 0) continue;
        for (const auto& value : b.values)
            if (value.texture >= 0) effects[b.effect].effect->SetTexture(value.parameter, nullptr);
        if (b.handle) effects[b.effect].effect->DeleteParameterBlock(b.handle);
        b.handle = nullptr;
    }
    for (const auto& binding : texture_bindings)
        effects[binding.effect].effect->SetTexture(binding.parameter, nullptr);
    if (!effects_lost) {
        for (auto& e : effects) {
            if (occupied(e)) e.effect->OnLostDevice();
        }
        effects_lost = true;
    }
    device->SetStreamSource(0, nullptr, 0, 0);
    device->SetIndices(nullptr);
    device->SetVertexDeclaration(nullptr);
    for (DWORD i = 0; i < 16; ++i) device->SetTexture(i, nullptr);
    for (DWORD i = 0; i < 4; ++i) device->SetTexture(D3DVERTEXTEXTURESAMPLER0 + i, nullptr);
    declaration.reset();
    // Cached render targets/depth are DEFAULT pool and cannot survive ResetEx.
    release_capture();
    for (auto& m : meshes) { m.vb.reset(); m.ib.reset(); m.declaration.reset(); }
    for (auto& t : textures) if (!t.managed) { t.texture.reset(); t.cube.reset(); t.depth.reset(); }
    auto pp = presentation();
    // ResetEx clears these in/out fields on return; retain the requested size.
    const UINT allocated_width = pp.BackBufferWidth, allocated_height = pp.BackBufferHeight;
    HRESULT hr = device->ResetEx(&pp, nullptr);
    if (hr == D3DERR_DEVICELOST || hr == S_PRESENT_OCCLUDED) return FRAME_SKIPPED;
    if (result(hr, "ResetEx")) return ERROR_NATIVE;
    // Only successful allocations advance the high-water size. A rejected
    // oversized resize must be recoverable by a later valid tr_resize.
    back_buffer_width = static_cast<int>(allocated_width);
    back_buffer_height = static_cast<int>(allocated_height);
    if (reset_count < INT_MAX) ++reset_count;
    if (result(view_viewport(), "Set view viewport after reset")) return ERROR_NATIVE;
    if (result(make_declaration(), "CreateVertexDeclaration")) return ERROR_NATIVE;
    for (auto& m : meshes) if (occupied(m) && result(upload(m), "Recreate mesh")) return ERROR_NATIVE;
    for (auto& t : textures) if (occupied(t) && !base(t) && result(upload(t), "Recreate texture")) return ERROR_NATIVE;
    for (auto& e : effects) {
        if (occupied(e) && result(e.effect->OnResetDevice(), "Effect OnResetDevice")) {
            // A preceding effect may already have recreated state blocks.
            for (auto& lost : effects) if (occupied(lost)) lost.effect->OnLostDevice();
            return ERROR_NATIVE;
        }
    }
    effects_lost = false;
    if (rebind_textures()) return ERROR_NATIVE;
    // Parameter blocks retain texture pointers: recreate with the new DEFAULT resources.
    for (auto& b : param_blocks) {
        if (b.effect < 0 || b.direct) continue;
        auto* e = effects[b.effect].effect.p;
        if (result(e->BeginParameterBlock(), "Rebuild BeginParameterBlock")) return ERROR_NATIVE;
        HRESULT block_hr = S_OK;
        for (const auto& value : b.values) {
            if (FAILED(block_hr)) break;
            block_hr = replay_value(e, value);
        }
        b.handle = e->EndParameterBlock();
        if (result(block_hr, "Rebuild parameter value")) return ERROR_NATIVE;
        if (!b.handle) return fail("Rebuild EndParameterBlock failed");
    }
    effects_lost = reset_pending = false;
    if (reset_generation < INT_MAX) ++reset_generation;
    return 0;
}
int parameter(int id, const char* key, ID3DXEffect*& effect, D3DXHANDLE& handle) {
    if (ready()) return NOT_READY;
    if (!valid_id(id, effects) || !key || !*key)
        return fail("Invalid effect id or parameter key", INVALID_ARGUMENT);
    effect = effects[id].effect.p;
    handle = effect->GetParameterBySemantic(nullptr, key);
    if (!handle) handle = effect->GetParameterByName(nullptr, key);
    if (!handle) {
        std::snprintf(last_error, sizeof(last_error), "Unknown effect parameter: %s", key);
        return UNKNOWN_KEY;
    }
    return 0;
}
int frame_result(HRESULT hr, const char* operation) {
    if (hr != S_OK) std::snprintf(last_error, sizeof(last_error), "%s returned 0x%08lX", operation, static_cast<unsigned long>(hr));
    if (hr == S_PRESENT_OCCLUDED) return FRAME_SKIPPED;
    if (hr == D3DERR_DEVICELOST || hr == D3DERR_DEVICENOTRESET || hr == S_PRESENT_MODE_CHANGED) {
        reset_pending = true;
        alpha_staging_textures.clear();
        return FRAME_SKIPPED;
    }
    return result(hr, operation);
}
// Select a technique and count the passes a draw runs: all of them but a
// last pass annotated AlamoCleanup (DECOMPILED FUN_140127800: +0x9c holds
// the pass count less the cleanup pass, +0xa0 the cleanup pass index).
HRESULT use_technique(Effect& e, D3DXHANDLE technique) {
    D3DXTECHNIQUE_DESC desc = {};
    HRESULT hr = e.effect->GetTechniqueDesc(technique, &desc);
    if (SUCCEEDED(hr)) hr = e.effect->SetTechnique(technique);
    if (FAILED(hr)) return hr;
    UINT passes = desc.Passes;
    if (passes > 1) {
        D3DXHANDLE last = e.effect->GetPass(technique, passes - 1);
        D3DXHANDLE cleanup = last ? e.effect->GetAnnotationByName(last, "AlamoCleanup") : nullptr;
        BOOL value = FALSE;
        if (cleanup && SUCCEEDED(e.effect->GetBool(cleanup, &value)) && value) --passes;
    }
    e.technique = technique;
    e.passes = passes;
    e.only_pass = -1;  // a pass chosen for the previous technique may not exist
    return S_OK;
}
} // namespace

TR_API tr_create(HWND hwnd, int w, int h) try {
    if (device.p) return fail("Only one renderer may exist", INVALID_ARGUMENT);
    if (!IsWindow(hwnd) || w < 1 || h < 1) return fail("Invalid HWND or size", INVALID_ARGUMENT);
    window = hwnd; width = w; height = h;
    back_buffer_width = back_buffer_height = 1;
    HRESULT hr = Direct3DCreate9Ex(D3D_SDK_VERSION, &d3d.p);
    // Prefer an A8R8G8B8 back buffer (destination alpha), then the desktop format.
    for (D3DFORMAT format : {D3DFMT_A8R8G8B8, D3DFMT_UNKNOWN}) {
        if (!d3d.p) break;
        back_buffer_format = format;
        auto pp = presentation();
        hr = d3d->CreateDeviceEx(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd,
            D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_FPU_PRESERVE, &pp, nullptr, &device.p);
        if (FAILED(hr)) {
            pp = presentation();
            hr = d3d->CreateDeviceEx(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd,
                D3DCREATE_SOFTWARE_VERTEXPROCESSING | D3DCREATE_FPU_PRESERVE, &pp, nullptr, &device.p);
        }
        if (SUCCEEDED(hr)) {
            back_buffer_width = static_cast<int>(pp.BackBufferWidth);
            back_buffer_height = static_cast<int>(pp.BackBufferHeight);
            break;
        }
    }
    if (SUCCEEDED(hr)) hr = D3DXCreateEffectPool(&pool.p);
    if (SUCCEEDED(hr)) hr = make_declaration();
    if (SUCCEEDED(hr)) hr = view_viewport();
    if (SUCCEEDED(hr)) {
        D3DADAPTER_IDENTIFIER9 identifier = {};
        hr = d3d->GetAdapterIdentifier(D3DADAPTER_DEFAULT, 0, &identifier);
        adapter_vendor = SUCCEEDED(hr) ? identifier.VendorId : 0;
    }
    if (FAILED(hr)) { result(hr, "Create D3D9Ex renderer (D24S8)"); destroy(); return ERROR_NATIVE; }
    last_error[0] = '\0';
    return 0;
} TR_CATCH

// 1 when the back buffer keeps destination alpha (A8R8G8B8), which the
// soft-shadow path needs; 0 on the desktop-format fallback.
TR_API tr_back_buffer_alpha() try {
    if (!device.p) return fail("No renderer", NOT_READY);
    return back_buffer_format == D3DFMT_A8R8G8B8 ? 1 : 0;
} TR_CATCH

TR_API tr_resize(int w, int h) try {
    if (!device.p) return fail("No renderer", NOT_READY);
    // Qt can replace a native child window (reparenting); ResetEx would use the dead HWND.
    if (!IsWindow(window)) return fail("Renderer window was destroyed", WINDOW_LOST);
    if (w < 1 || h < 1) return FRAME_SKIPPED;
    width = w; height = h;
    const SIZE required = required_back_buffer();
    if (reset_pending || required.cx > back_buffer_width || required.cy > back_buffer_height)
        return reset_device();
    // Projection, picking, water, particles and post targets are supplied by
    // the scene layer from the view's pixel size before the next draw.
    return frame_result(view_viewport(), "Set resized view viewport");
} TR_CATCH

TR_API tr_destroy() try { destroy(); return 0; } TR_CATCH

// The number of successful device resets (each loses render-target contents),
// so callers can re-render a target only when its contents went.
TR_API tr_reset_generation() try { return reset_generation; } TR_CATCH

TR_API tr_reset_count() try { return reset_count; } TR_CATCH

// Native allocation evidence for lifecycle tests and diagnostics.
TR_API tr_get_sizes(int* view_w, int* view_h, int* buffer_w, int* buffer_h) try {
    if (ready()) return NOT_READY;  // pending dimensions are not an allocation yet
    if (!view_w || !view_h || !buffer_w || !buffer_h) return fail("Missing size output", INVALID_ARGUMENT);
    *view_w = width; *view_h = height;
    *buffer_w = back_buffer_width; *buffer_h = back_buffer_height;
    return 0;
} TR_CATCH


TR_API tr_effect_technique(int id, char* name, int len) try {
    if (!valid_id(id, effects) || !name || len < 1) return fail("Invalid technique query", INVALID_ARGUMENT);
    D3DXTECHNIQUE_DESC desc = {};
    if (result(effects[id].effect->GetTechniqueDesc(effects[id].technique, &desc), "GetTechniqueDesc"))
        return ERROR_NATIVE;
    copy_text(name, len, desc.Name ? desc.Name : "(unnamed)");
    return 0;
} TR_CATCH

// 1 when the current technique's first pass has no vertex shader (the
// fixed-function vertex pipeline, as MeshAlpha's sph_t1), else 0. The engine
// then supplies world, view and projection transforms, lights and fog.
TR_API tr_effect_fixed_function(int id) try {
    if (!valid_id(id, effects)) return fail("Invalid effect", INVALID_ARGUMENT);
    auto& e = effects[id];
    D3DXHANDLE pass = e.technique ? e.effect->GetPass(e.technique, 0) : nullptr;
    D3DXPASS_DESC desc = {};
    if (!pass) return fail("Effect technique has no pass", INVALID_ARGUMENT);
    if (result(e.effect->GetPassDesc(pass, &desc), "GetPassDesc")) return ERROR_NATIVE;
    return desc.pVertexShaderFunction ? 0 : 1;
} TR_CATCH

// Copy a global string parameter (for example _ALAMO_RENDER_PHASE or
// _ALAMO_VERTEX_TYPE). UNKNOWN_KEY when the effect does not declare it.
TR_API tr_effect_string(int id, const char* key, char* out, int len) try {
    if (!valid_id(id, effects) || !key || !out || len < 1) return fail("Invalid effect string query", INVALID_ARGUMENT);
    auto* e = effects[id].effect.p;
    D3DXHANDLE h = e->GetParameterByName(nullptr, key);
    D3DXPARAMETER_DESC desc = {};
    if (!h || FAILED(e->GetParameterDesc(h, &desc)) || desc.Type != D3DXPT_STRING) {
        std::snprintf(last_error, sizeof(last_error), "Unknown effect string: %s", key);
        return UNKNOWN_KEY;
    }
    LPCSTR value = nullptr;
    if (result(e->GetString(h, &value), "GetString")) return ERROR_NATIVE;
    copy_text(out, len, value ? value : "");
    return 0;
} TR_CATCH

namespace {
// FUN_1400be490: the "LOD" annotation maps FIXEDFUNCTION 0, DX8 1, DX8ATI 2,
// anything else (DX9, missing) 3.
int technique_lod(ID3DXEffect* e, D3DXHANDLE technique) {
    D3DXHANDLE a = e->GetAnnotationByName(technique, "LOD");
    LPCSTR value = nullptr;
    if (!a || FAILED(e->GetString(a, &value)) || !value) return kShaderLevelMax;
    if (!_stricmp(value, "FIXEDFUNCTION")) return kShaderFixedFunctionLevel;
    if (!_stricmp(value, "DX8")) return kShaderDx8Level;
    if (!_stricmp(value, "DX8ATI")) return kShaderDx8AtiLevel;
    return kShaderLevelMax;
}
bool exceeds_water_quality(ID3DXEffect* effect, D3DXHANDLE technique) {
    D3DXHANDLE annotation = effect->GetAnnotationByName(technique, "WaterLOD");
    int level = kWaterLowLevel;
    return annotation && SUCCEEDED(effect->GetInt(annotation, &level)) && level > current_water_level;
}
// FUN_140127800: a technique annotated VENDOR_FILTER_n (n = 0..9) with the
// adapter's VendorId is skipped (SceneHeat's t0 is filtered on AMD, 0x1002,
// whose t1_ati keeps a quarter-pixel y offset; PrimDepthSprite* on NVIDIA).
bool vendor_filtered(ID3DXEffect* e, D3DXHANDLE technique) {
    for (int n = 0; n < 10; ++n) {
        char name[32];
        std::snprintf(name, sizeof(name), "VENDOR_FILTER_%d", n);
        D3DXHANDLE a = e->GetAnnotationByName(technique, name);
        INT value = 0;
        if (a && SUCCEEDED(e->GetInt(a, &value)) && static_cast<DWORD>(value) == adapter_vendor) return true;
    }
    return false;
}
} // namespace

// The engine's choice (FUN_140127800): techniques in order, skipping
// "max_viewport", any whose LOD exceeds max_lod and any whose VENDOR_FILTER_n
// names the adapter's vendor; the first that validates wins.
TR_API tr_select_engine_technique(int id, int max_lod) try {
    if (ready()) return NOT_READY;
    if (!valid_id(id, effects)) return fail("Invalid effect id", INVALID_ARGUMENT);
    auto& e = effects[id];
    D3DXEFFECT_DESC desc = {};
    if (result(e.effect->GetDesc(&desc), "GetDesc")) return ERROR_NATIVE;
    for (UINT i = 0; i < desc.Techniques; ++i) {
        D3DXHANDLE t = e.effect->GetTechnique(i);
        D3DXTECHNIQUE_DESC td = {};
        if (!t || FAILED(e.effect->GetTechniqueDesc(t, &td))) continue;
        if (td.Name && !_stricmp(td.Name, "max_viewport")) continue;
        if (technique_lod(e.effect.p, t) > std::min(max_lod, current_shader_level)) continue;
        if (exceeds_water_quality(e.effect.p, t)) continue;
        if (vendor_filtered(e.effect.p, t)) continue;
        if (FAILED(e.effect->ValidateTechnique(t))) continue;
        return result(use_technique(e, t), "SetTechnique");
    }
    return fail("No technique passes the engine selection", UNKNOWN_KEY);
} TR_CATCH

TR_API tr_load_effect(const void* bytes, int size, char* err, int errlen) try {
    if (err && errlen > 0) err[0] = '\0';
    int status = ready();
    if (!status && (!bytes || size <= 0)) status = fail("Empty effect binary", INVALID_ARGUMENT);
    if (status) { copy_text(err, errlen, last_error); return status; }
    Effect e;
    Com<ID3DXBuffer> diagnostics;
    HRESULT hr = D3DXCreateEffect(device.p, bytes, static_cast<UINT>(size), nullptr,
                                 nullptr, 0, pool.p, &e.effect.p, &diagnostics.p);
    if (FAILED(hr)) {
        result(hr, "D3DXCreateEffect (.fxo)");
        if (diagnostics.p) {
            const size_t offset = std::strlen(last_error);
            const size_t n = std::min(static_cast<size_t>(diagnostics->GetBufferSize()),
                                      sizeof(last_error) - offset - 2);
            last_error[offset] = '\n';
            std::memcpy(last_error + offset + 1, diagnostics->GetBufferPointer(), n);
            last_error[offset + 1 + n] = '\0';
        }
    } else {
        // Select at the shared load boundary: prims, particles and overlays do
        // not all request a technique again after loading their material.
        const int id = store_resource(std::move(e), effects);
        status = tr_select_engine_technique(id, current_shader_level);
        if (status) {
            effects[id] = Effect{};
            copy_text(err, errlen, last_error);
            return status;
        }
        return id;
    }
    copy_text(err, errlen, last_error);
    return ERROR_NATIVE;
} catch (const std::exception& e) {
    fail(e.what()); copy_text(err, errlen, last_error); return ERROR_NATIVE;
} catch (...) {
    fail("Unexpected effect exception"); copy_text(err, errlen, last_error); return ERROR_NATIVE;
}


// Requested levels are retained separately from the device/preset-limited levels.
TR_API tr_set_quality(int shader_level, int water_level, int shader_limit) try {
    if (ready()) return NOT_READY;
    if (shader_level < 0 || shader_level > kShaderLevelMax || water_level < 0 || water_level > kWaterLevelMax ||
        shader_limit < 0 || shader_limit > kShaderLevelMax) return fail("Invalid graphics quality", INVALID_ARGUMENT);
    D3DCAPS9 capabilities = {};
    if (result(device->GetDeviceCaps(&capabilities), "Get graphics capabilities")) return ERROR_NATIVE;
    const DWORD kPixelShaderDx9 = D3DPS_VERSION(2, 0), kPixelShaderDx8Ati = D3DPS_VERSION(1, 4);
    const DWORD kPixelShaderDx8 = D3DPS_VERSION(1, 1);
    const int supported = capabilities.PixelShaderVersion >= kPixelShaderDx9 ? kShaderLevelMax :
        (capabilities.PixelShaderVersion >= kPixelShaderDx8Ati ? kShaderDx8AtiLevel :
         capabilities.PixelShaderVersion >= kPixelShaderDx8 ? kShaderDx8Level : kShaderFixedFunctionLevel);
    requested_shader_level = shader_level;
    requested_water_level = water_level;
    current_shader_level = std::min(std::min(shader_level, shader_limit), supported);
    const int supported_water = current_shader_level == kShaderLevelMax ? kWaterLevelMax : (current_shader_level > kShaderFixedFunctionLevel ? kWaterMediumLevel : kWaterLowLevel);
    current_water_level = std::min(water_level, supported_water);
    return 0;
} TR_CATCH

TR_API tr_get_quality(int* levels) try {
    if (ready()) return NOT_READY;
    if (!levels) return fail("Missing graphics quality output", INVALID_ARGUMENT);
    levels[0] = requested_shader_level; levels[1] = requested_water_level;
    levels[2] = current_shader_level; levels[3] = current_water_level;
    return 0;
} TR_CATCH

TR_API tr_load_texture(const void* bytes, int size) try {
    if (ready()) return NOT_READY;
    if (!bytes || size <= 0) return fail("Empty texture", INVALID_ARGUMENT);
    Texture t;
    const char* data = static_cast<const char*>(bytes);
    t.bytes.assign(data, data + size);
    if (result(upload(t), "D3DXCreate(Cube)TextureFromFileInMemory")) return ERROR_NATIVE;
    return store_resource(std::move(t), textures);
} TR_CATCH

TR_API tr_create_alpha_texture(int w, int h, const unsigned char* alpha) try {
    if (ready()) return NOT_READY;
    if (w <= 0 || h <= 0 || !alpha || static_cast<size_t>(w) > UINT_MAX / 4 / static_cast<size_t>(h))
        return fail("Invalid alpha texture", INVALID_ARGUMENT);
    Texture t; t.width = w; t.height = h;
    t.alpha.assign(alpha, alpha + static_cast<size_t>(w) * h);
    if (result(upload(t), "Create alpha texture")) return ERROR_NATIVE;
    return store_resource(std::move(t), textures);
} TR_CATCH

TR_API tr_set_technique(int id, const char* name) try {
    if (ready()) return NOT_READY;
    if (!valid_id(id, effects) || !name) return fail("Invalid technique", INVALID_ARGUMENT);
    auto& e = effects[id];
    D3DXHANDLE h = e.effect->GetTechniqueByName(name);
    if (!h) return fail("Unknown effect technique", UNKNOWN_KEY);
    const bool water_too_high = exceeds_water_quality(e.effect.p, h);
    const bool shader_too_high = e.effect->GetAnnotationByName(h, "LOD") && technique_lod(e.effect.p, h) > current_shader_level;
    if (water_too_high || shader_too_high) return tr_select_engine_technique(id, current_shader_level);
    if (result(e.effect->ValidateTechnique(h), "ValidateTechnique")) return ERROR_NATIVE;
    return result(use_technique(e, h), "SetTechnique");
} TR_CATCH

// Restrict the effect's draws to one pass of its technique (-1: every pass
// but a trailing AlamoCleanup pass). The engine runs SceneBloom's bright,
// blur and combine passes one at a time (DECOMPILED FUN_1400effc0).
TR_API tr_set_effect_pass(int id, int pass) try {
    if (ready()) return NOT_READY;
    if (!valid_id(id, effects)) return fail("Invalid effect id", INVALID_ARGUMENT);
    D3DXTECHNIQUE_DESC desc = {};
    auto& e = effects[id];
    if (result(e.effect->GetTechniqueDesc(e.technique, &desc), "GetTechniqueDesc")) return ERROR_NATIVE;
    if (pass < -1 || (pass >= 0 && static_cast<UINT>(pass) >= desc.Passes))
        return fail("Invalid effect pass", INVALID_ARGUMENT);
    e.only_pass = pass;
    return 0;
} TR_CATCH

// The device adapter's PCI vendor id (0x1002 AMD, 0x10DE NVIDIA, 0x8086 Intel).
TR_API tr_adapter_vendor() try {
    if (!device.p) return fail("No renderer", NOT_READY);
    return static_cast<int>(adapter_vendor & 0xFFFF);
} TR_CATCH

TR_API tr_begin_param_block(int id) try {
    if (ready()) return NOT_READY;
    if (!valid_id(id, effects) || recording_effect >= 0)
        return fail("Invalid/nested parameter block", INVALID_ARGUMENT);
    if (result(effects[id].effect->BeginParameterBlock(), "BeginParameterBlock")) return ERROR_NATIVE;
    recording_effect = id; recording_values.clear(); return 0;
} TR_CATCH

TR_API tr_end_param_block(int id) try {
    if (id != recording_effect || id < 0) return fail("No matching parameter block", INVALID_ARGUMENT);
    ParamBlock b; b.effect = id; b.handle = effects[id].effect->EndParameterBlock();
    b.values = std::move(recording_values); recording_effect = -1;
    if (!b.handle) return fail("EndParameterBlock failed");
    for (size_t i = 0; i < param_blocks.size(); ++i) {
        if (param_blocks[i].effect < 0) { param_blocks[i] = std::move(b); return static_cast<int>(i); }
    }
    if (param_blocks.size() >= INT_MAX) {
        effects[id].effect->DeleteParameterBlock(b.handle);
        return fail("Parameter block ID limit reached");
    }
    const int block_id = static_cast<int>(param_blocks.size());
    param_blocks.push_back(std::move(b)); return block_id;
} TR_CATCH

namespace {
// A block value's parameter, looked up once per effect for a batch of rows.
struct BlockKey { D3DXHANDLE handle = nullptr; bool matrix_class = false; };

std::vector<BlockKey> block_keys(ID3DXEffect* e, int count, const char* keys) {
    std::vector<BlockKey> out(static_cast<size_t>(count));
    const char* key = keys;
    for (int i = 0; i < count; ++i) {
        D3DXHANDLE h = e->GetParameterBySemantic(nullptr, key);
        if (!h) h = e->GetParameterByName(nullptr, key);
        D3DXPARAMETER_DESC desc = {};
        out[i].handle = h;
        out[i].matrix_class = h && SUCCEEDED(e->GetParameterDesc(h, &desc))
            && (desc.Class == D3DXPC_MATRIX_ROWS || desc.Class == D3DXPC_MATRIX_COLUMNS);
        key += std::strlen(key) + 1;
    }
    return out;
}

int check_block_args(int count, const char* keys, const int* sizes, const float* values) {
    if (count <= 0 || count > 256 || !keys || !sizes || !values)
        return fail("Invalid parameter block values", INVALID_ARGUMENT);
    for (int i = 0; i < count; ++i)
        if (sizes[i] <= 0 || sizes[i] > 1024) return fail("Invalid parameter block value size", INVALID_ARGUMENT);
    return 0;
}

// Set the looked-up keys' values on effect id (16 floats SetMatrix, a
// multiple of 16 on a matrix parameter SetMatrixArray, 4 SetVector,
// otherwise SetFloatArray; keys the effect lacks are skipped), recording them
// when a block of the effect is being recorded.
HRESULT apply_values(int id, const std::vector<BlockKey>& keys, const int* sizes, const float* values) {
    auto* e = effects[id].effect.p;
    HRESULT hr = S_OK;
    const float* data = values;
    for (size_t i = 0; i < keys.size() && SUCCEEDED(hr); ++i) {
        const D3DXHANDLE h = keys[i].handle;
        const int n = sizes[i];
        if (h) {
            if (n == 16) {
                D3DXMATRIX matrix; std::memcpy(&matrix, data, sizeof(matrix));
                record_value(id, h, VALUE_MATRIX, data, 16);
                hr = e->SetMatrix(h, &matrix);
            } else if (keys[i].matrix_class && n % 16 == 0) {
                // A matrix array (the sph constants, a skin palette): as tr_set_matrix_array.
                std::vector<D3DXMATRIX> matrices(static_cast<size_t>(n / 16));
                std::memcpy(matrices.data(), data, static_cast<size_t>(n) * sizeof(float));
                record_value(id, h, VALUE_MATRIX_ARRAY, data, static_cast<size_t>(n));
                hr = e->SetMatrixArray(h, matrices.data(), static_cast<UINT>(n / 16));
            } else if (n == 4) {
                D3DXVECTOR4 vector(data[0], data[1], data[2], data[3]);
                record_value(id, h, VALUE_VECTOR, data, 4);
                hr = e->SetVector(h, &vector);
            } else {
                record_value(id, h, VALUE_FLOATS, data, static_cast<size_t>(n));
                hr = e->SetFloatArray(h, data, static_cast<UINT>(n));
            }
        }
        data += n;
    }
    return hr;
}

// A direct block of effect id from the looked-up keys: the values and the
// setter each would use in apply_values.
void collect_values(int id, const std::vector<BlockKey>& keys, const int* sizes, const float* values,
                    ParamBlock& out) {
    out = ParamBlock{}; out.effect = id; out.direct = true;
    out.values.reserve(keys.size());
    const float* data = values;
    for (size_t i = 0; i < keys.size(); ++i) {
        const int n = sizes[i];
        if (keys[i].handle) {
            BlockValue value; value.parameter = keys[i].handle;
            value.kind = n == 16 ? VALUE_MATRIX : keys[i].matrix_class && n % 16 == 0 ? VALUE_MATRIX_ARRAY
                       : n == 4 ? VALUE_VECTOR : VALUE_FLOATS;
            value.data.assign(data, data + n);
            out.values.push_back(std::move(value));
        }
        data += n;
    }
}

// Record one block of effect id from the looked-up keys (see apply_values).
int record_values(int id, const std::vector<BlockKey>& keys, const int* sizes, const float* values,
                  ParamBlock& out) {
    auto* e = effects[id].effect.p;
    if (result(e->BeginParameterBlock(), "BeginParameterBlock")) return ERROR_NATIVE;
    recording_effect = id; recording_values.clear();
    const HRESULT hr = apply_values(id, keys, sizes, values);
    out = ParamBlock{}; out.effect = id; out.handle = e->EndParameterBlock();
    out.values = std::move(recording_values); recording_effect = -1;
    if (FAILED(hr)) {
        if (out.handle) e->DeleteParameterBlock(out.handle);
        out = ParamBlock{};
        return result(hr, "Record parameter block value");
    }
    if (!out.handle) { out = ParamBlock{}; return fail("EndParameterBlock failed"); }
    return 0;
}

int free_block(ParamBlock& b) {
    if (b.handle && result(effects[b.effect].effect->DeleteParameterBlock(b.handle), "DeleteParameterBlock"))
        return ERROR_NATIVE;
    for (const auto& value : b.values)
        if (value.texture >= 0) effects[b.effect].effect->SetTexture(value.parameter, nullptr);
    b = ParamBlock{};
    return 0;
}

// Store a recorded block in a free slot, or in place of block replace (an
// existing block of the same effect, freed first); returns the id.
int store_block(ParamBlock&& b, int replace) {
    if (replace >= 0) {
        int status = free_block(param_blocks[replace]);
        if (status) { if (b.handle) effects[b.effect].effect->DeleteParameterBlock(b.handle); return status; }
        param_blocks[replace] = std::move(b);
        return replace;
    }
    for (size_t i = 0; i < param_blocks.size(); ++i) {
        if (param_blocks[i].effect < 0) { param_blocks[i] = std::move(b); return static_cast<int>(i); }
    }
    if (param_blocks.size() >= INT_MAX) {
        if (b.handle) effects[b.effect].effect->DeleteParameterBlock(b.handle);
        return fail("Parameter block ID limit reached");
    }
    const int block_id = static_cast<int>(param_blocks.size());
    param_blocks.push_back(std::move(b)); return block_id;
}
} // namespace

// Record one parameter block from count values in a single call (the
// per-object constants of a shared mesh effect). keys: count NUL-terminated
// semantics or names, back to back; sizes: floats per value (16 SetMatrix, a
// multiple of 16 on a matrix parameter SetMatrixArray, 4 SetVector, otherwise
// SetFloatArray); values: the floats, concatenated.
// Keys the effect lacks are skipped. Returns the block id.
TR_API tr_record_block(int id, int count, const char* keys, const int* sizes, const float* values) try {
    if (ready()) return NOT_READY;
    if (!valid_id(id, effects) || recording_effect >= 0) return fail("Invalid parameter block values", INVALID_ARGUMENT);
    if (int status = check_block_args(count, keys, sizes, values)) return status;
    ParamBlock b;
    if (int status = record_values(id, block_keys(effects[id].effect.p, count, keys), sizes, values, b)) return status;
    return store_block(std::move(b), -1);
} TR_CATCH

// Set count values on the effect itself, as tr_record_block lays them out but
// without a block (Phase 5b: the frame constants every object draw of an
// effect shares, set once per effect rather than in every draw's block).
TR_API tr_set_values(int id, int count, const char* keys, const int* sizes, const float* values) try {
    if (ready()) return NOT_READY;
    if (!valid_id(id, effects) || recording_effect >= 0) return fail("Invalid effect values", INVALID_ARGUMENT);
    if (int status = check_block_args(count, keys, sizes, values)) return status;
    return result(apply_values(id, block_keys(effects[id].effect.p, count, keys), sizes, values), "Set effect value");
} TR_CATCH

// Record rows direct blocks with one layout (Phase 5b: the objects' per-draw
// constants): row i belongs to effect_ids[i] and its floats start at
// values + i * (sum of sizes). ids[i] is -1 for a new block or an existing
// block of the same effect, replaced in place so its id is kept; ids receive
// the block ids. Keys are looked up once per run of rows with one effect, and
// the run's first row is set on the effect to surface a bad value here rather
// than at draw time (the values are set again by every draw that applies a
// block). *done counts the rows recorded: on a failure it is the failing row,
// whose old block (if any) is left as it was, and later rows are not recorded.
TR_API tr_record_blocks(int rows, const int* effect_ids, int count, const char* keys, const int* sizes,
                        const float* values, int* ids, int* done) try {
    if (!done) return fail("Invalid parameter block rows", INVALID_ARGUMENT);
    *done = 0;
    if (ready()) return NOT_READY;
    if (rows < 0 || (rows && (!effect_ids || !ids)) || recording_effect >= 0)
        return fail("Invalid parameter block rows", INVALID_ARGUMENT);
    if (int status = check_block_args(count, keys, sizes, values)) return status;
    size_t total = 0;
    for (int i = 0; i < count; ++i) total += static_cast<size_t>(sizes[i]);
    std::vector<BlockKey> handles;
    int handles_effect = -1;
    for (int row = 0; row < rows; ++row) {
        const int id = effect_ids[row];
        const int replace = ids[row];
        if (!valid_id(id, effects)) return fail("Invalid effect in parameter block rows", INVALID_ARGUMENT);
        if (replace < -1 || (replace >= 0 && (static_cast<size_t>(replace) >= param_blocks.size()
                                              || param_blocks[replace].effect != id)))
            return fail("Invalid parameter block to replace", INVALID_ARGUMENT);
        const float* row_values = values + static_cast<size_t>(row) * total;
        if (id != handles_effect) {
            handles = block_keys(effects[id].effect.p, count, keys); handles_effect = id;
            if (result(apply_values(id, handles, sizes, row_values), "Set parameter block value")) return ERROR_NATIVE;
        }
        ParamBlock b;
        collect_values(id, handles, sizes, row_values, b);
        const int block_id = store_block(std::move(b), replace);
        if (block_id < 0) return block_id;
        ids[row] = block_id;
        *done = row + 1;
    }
    return 0;
} TR_CATCH

TR_API tr_delete_param_block(int id) try {
    if (id < 0 || static_cast<size_t>(id) >= param_blocks.size() || param_blocks[id].effect < 0)
        return fail("Invalid parameter block", INVALID_ARGUMENT);
    return free_block(param_blocks[id]);
} TR_CATCH

TR_API tr_set_render_state_preset(int id, const unsigned int* pairs, int count) try {
    if (id < 0 || count < 0 || count > INT_MAX / 2 || (count && !pairs))
        return fail("Invalid render state preset", INVALID_ARGUMENT);
    std::vector<StateEntry> states;
    for (int i = 0; i < count; ++i)
        states.push_back({STATE_RENDER, 0, pairs[2*i], pairs[2*i+1]});
    if (static_cast<size_t>(id) >= presets.size()) presets.resize(static_cast<size_t>(id) + 1);
    presets[id] = std::move(states); return 0;
} TR_CATCH

// quads: count (kind, stage, state, value) records; kind 0 render state,
// 1 texture stage state, 2 sampler state, 3 fixed-function material (value
// indexes the materials of tr_set_fixed_function), 4 transform (state is
// D3DTS_VIEW, D3DTS_PROJECTION or D3DTS_WORLD; value is a stored matrix id).
TR_API tr_set_state_preset(int id, const unsigned int* quads, int count) try {
    if (id < 0 || count < 0 || count > INT_MAX / 4 || (count && !quads))
        return fail("Invalid state preset", INVALID_ARGUMENT);
    std::vector<StateEntry> states;
    for (int i = 0; i < count; ++i) {
        const StateEntry e{quads[4*i], quads[4*i+1], quads[4*i+2], quads[4*i+3]};
        if (e.kind > STATE_TRANSFORM || e.stage > 15
            || (e.kind == STATE_TRANSFORM && e.state != D3DTS_VIEW && e.state != D3DTS_PROJECTION
                && e.state != 256u))  // D3DTS_WORLD
            return fail("Invalid state preset entry", INVALID_ARGUMENT);
        states.push_back(e);
    }
    if (static_cast<size_t>(id) >= presets.size()) presets.resize(static_cast<size_t>(id) + 1);
    presets[id] = std::move(states); return 0;
} TR_CATCH

// world/view/projection: 16 floats each, row-major D3DMATRIX order. lights:
// light_count raw D3DLIGHT9 records (104 bytes); materials: material_count
// raw D3DMATERIAL9 records (68 bytes). Every draw starts with material 0.
TR_API tr_set_fixed_function(const float* world, const float* view, const float* projection,
                             const void* lights, int light_count, const void* materials, int material_count) try {
    if (!world || !view || !projection || !materials || light_count < 0 || light_count > 8
        || material_count < 1 || material_count > 16 || (light_count && !lights))
        return fail("Invalid fixed-function inputs", INVALID_ARGUMENT);
    FixedFunction f;
    std::memcpy(&f.world, world, sizeof(D3DMATRIX));
    std::memcpy(&f.view, view, sizeof(D3DMATRIX));
    std::memcpy(&f.projection, projection, sizeof(D3DMATRIX));
    f.lights.resize(static_cast<size_t>(light_count));
    if (light_count) std::memcpy(f.lights.data(), lights, sizeof(D3DLIGHT9) * static_cast<size_t>(light_count));
    f.materials.resize(static_cast<size_t>(material_count));
    std::memcpy(f.materials.data(), materials, sizeof(D3DMATERIAL9) * static_cast<size_t>(material_count));
    f.set = true;
    fixed_function = std::move(f);
    return 0;
} TR_CATCH

TR_API tr_set_texture_transform(int id, const float* values) try {
    if (id < 0 || id > 65535 || !values) return fail("Invalid texture transform", INVALID_ARGUMENT);
    if (static_cast<size_t>(id) >= texture_transforms.size()) texture_transforms.resize(static_cast<size_t>(id) + 1);
    std::memcpy(&texture_transforms[id], values, sizeof(D3DMATRIX));
    return 0;
} TR_CATCH

TR_API tr_set_mesh(const float* positions, const float* normals, const unsigned int* colours,
                   int vertex_count, const unsigned int* indices, int index_count) try {
    if (ready()) return NOT_READY;
    if (!positions || !normals || !colours || !indices || vertex_count <= 0 || index_count <= 0
        || index_count % 3 || static_cast<size_t>(vertex_count) > UINT_MAX / sizeof(Vertex)
        || static_cast<size_t>(index_count) > UINT_MAX / sizeof(unsigned int))
        return fail("Invalid triangle mesh arrays/counts", INVALID_ARGUMENT);
    for (int i = 0; i < index_count; ++i)
        if (indices[i] >= static_cast<unsigned int>(vertex_count)) return fail("Mesh index out of bounds", INVALID_ARGUMENT);
    std::vector<Vertex> vertices(static_cast<size_t>(vertex_count));
    for (int i = 0; i < vertex_count; ++i) {
        std::memcpy(vertices[i].position, positions + static_cast<size_t>(i) * 3, 3 * sizeof(float));
        std::memcpy(vertices[i].normal, normals + static_cast<size_t>(i) * 3, 3 * sizeof(float));
        vertices[i].colour = colours[i];
    }
    Mesh m;
    const auto* vb = reinterpret_cast<const unsigned char*>(vertices.data());
    m.vertices.assign(vb, vb + vertices.size() * sizeof(Vertex));
    const auto* ib = reinterpret_cast<const unsigned char*>(indices);
    m.indices.assign(ib, ib + static_cast<size_t>(index_count) * sizeof(unsigned int));
    m.stride = sizeof(Vertex); m.vertex_count = static_cast<UINT>(vertex_count);
    m.index_count = static_cast<UINT>(index_count); m.index_size = 4;
    if (result(upload(m), "Upload mesh")) return ERROR_NATIVE;
    return store_resource(std::move(m), meshes);
} TR_CATCH

// Raw FVF vertex bytes (stride bytes each) with 16- or 32-bit indices, or no
// indices (index_count 0) for line lists.
TR_API tr_set_prim_mesh(const void* vertices, int vertex_count, int stride, unsigned int fvf,
                        const void* indices, int index_count, int index_size) try {
    if (ready()) return NOT_READY;
    if (!vertices || vertex_count <= 0 || stride < 12 || stride > 256 || !fvf || index_count < 0
        || (index_count && (!indices || (index_size != 2 && index_size != 4)))
        || static_cast<size_t>(vertex_count) > UINT_MAX / static_cast<size_t>(stride)
        || static_cast<size_t>(index_count) > UINT_MAX / 4
        || (index_count && index_size == 2 && vertex_count > 65536))
        return fail("Invalid prim mesh arrays/counts", INVALID_ARGUMENT);
    for (int i = 0; i < index_count; ++i) {
        const unsigned int index = index_size == 2 ? static_cast<const unsigned short*>(indices)[i]
                                                   : static_cast<const unsigned int*>(indices)[i];
        if (index >= static_cast<unsigned int>(vertex_count)) return fail("Prim index out of bounds", INVALID_ARGUMENT);
    }
    Mesh m;
    const auto* vb = static_cast<const unsigned char*>(vertices);
    m.vertices.assign(vb, vb + static_cast<size_t>(vertex_count) * static_cast<size_t>(stride));
    if (index_count) {
        const auto* ib = static_cast<const unsigned char*>(indices);
        m.indices.assign(ib, ib + static_cast<size_t>(index_count) * static_cast<size_t>(index_size));
    }
    m.stride = static_cast<UINT>(stride); m.fvf = fvf;
    m.vertex_count = static_cast<UINT>(vertex_count); m.index_count = static_cast<UINT>(index_count);
    m.index_size = index_count ? static_cast<UINT>(index_size) : 4;
    if (result(upload(m), "Upload prim mesh")) return ERROR_NATIVE;
    return store_resource(std::move(m), meshes);
} TR_CATCH

// Raw vertex bytes described by element_count (offset, type, usage,
// usage_index) quads on stream 0 (method DEFAULT), with 16- or 32-bit indices.
// Used for the ALO formats, whose tangent/binormal and SHORT4 normals have no
// FVF equivalent.
TR_API tr_set_decl_mesh(const void* vertices, int vertex_count, int stride, const int* elements,
                        int element_count, const void* indices, int index_count, int index_size) try {
    if (ready()) return NOT_READY;
    if (!vertices || vertex_count <= 0 || stride < 4 || stride > 256 || !elements || element_count <= 0
        || element_count > 16 || !indices || index_count <= 0 || index_count % 3
        || (index_size != 2 && index_size != 4)
        || static_cast<size_t>(vertex_count) > UINT_MAX / static_cast<size_t>(stride)
        || static_cast<size_t>(index_count) > UINT_MAX / 4
        || (index_size == 2 && vertex_count > 65536))
        return fail("Invalid declaration mesh arrays/counts", INVALID_ARGUMENT);
    Mesh m;
    for (int i = 0; i < element_count; ++i) {
        const int* q = elements + 4 * static_cast<size_t>(i);
        // Bytes per D3DDECLTYPE, FLOAT1 (0) .. FLOAT16_4 (16).
        static const int type_size[] = {4, 8, 12, 16, 4, 4, 4, 8, 4, 4, 8, 4, 8, 4, 4, 4, 8};
        if (q[0] < 0 || q[0] >= stride || q[1] < 0 || q[1] > D3DDECLTYPE_FLOAT16_4 || q[0] + type_size[q[1]] > stride
            || q[2] < 0 || q[2] > D3DDECLUSAGE_SAMPLE || q[3] < 0 || q[3] > 15)
            return fail("Invalid vertex element", INVALID_ARGUMENT);
        m.elements.push_back({0, static_cast<WORD>(q[0]), static_cast<BYTE>(q[1]), D3DDECLMETHOD_DEFAULT,
                              static_cast<BYTE>(q[2]), static_cast<BYTE>(q[3])});
    }
    m.elements.push_back(D3DDECL_END());
    for (int i = 0; i < index_count; ++i) {
        const unsigned int index = index_size == 2 ? static_cast<const unsigned short*>(indices)[i]
                                                   : static_cast<const unsigned int*>(indices)[i];
        if (index >= static_cast<unsigned int>(vertex_count)) return fail("Mesh index out of bounds", INVALID_ARGUMENT);
    }
    const auto* vb = static_cast<const unsigned char*>(vertices);
    m.vertices.assign(vb, vb + static_cast<size_t>(vertex_count) * static_cast<size_t>(stride));
    const auto* ib = static_cast<const unsigned char*>(indices);
    m.indices.assign(ib, ib + static_cast<size_t>(index_count) * static_cast<size_t>(index_size));
    m.stride = static_cast<UINT>(stride);
    m.vertex_count = static_cast<UINT>(vertex_count); m.index_count = static_cast<UINT>(index_count);
    m.index_size = static_cast<UINT>(index_size);
    if (result(upload(m), "Upload declaration mesh")) return ERROR_NATIVE;
    return store_resource(std::move(m), meshes);
} TR_CATCH

TR_API tr_set_matrix(int id, const char* key, const float* values) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values) return fail("Null matrix", INVALID_ARGUMENT);
    D3DXMATRIX matrix; std::memcpy(&matrix, values, sizeof(matrix));
    record_value(id, h, VALUE_MATRIX, values, 16);
    return result(e->SetMatrix(h, &matrix), "SetMatrix");
} TR_CATCH

TR_API tr_set_matrix_array(int id, const char* key, const float* values, int count) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values || count <= 0) return fail("Invalid matrix array", INVALID_ARGUMENT);
    std::vector<D3DXMATRIX> matrices(count);
    std::memcpy(matrices.data(), values, static_cast<size_t>(count) * sizeof(D3DXMATRIX));
    record_value(id, h, VALUE_MATRIX_ARRAY, values, static_cast<size_t>(count) * 16);
    return result(e->SetMatrixArray(h, matrices.data(), static_cast<UINT>(count)), "SetMatrixArray");
} TR_CATCH

TR_API tr_set_vector(int id, const char* key, const float* values) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values) return fail("Null vector", INVALID_ARGUMENT);
    D3DXVECTOR4 vector(values[0], values[1], values[2], values[3]);
    record_value(id, h, VALUE_VECTOR, values, 4);
    return result(e->SetVector(h, &vector), "SetVector");
} TR_CATCH

TR_API tr_set_float_array(int id, const char* key, const float* values, int count) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values || count <= 0) return fail("Invalid float array", INVALID_ARGUMENT);
    record_value(id, h, VALUE_FLOATS, values, static_cast<size_t>(count));
    return result(e->SetFloatArray(h, values, static_cast<UINT>(count)), "SetFloatArray");
} TR_CATCH

TR_API tr_set_texture(int id, const char* key, int texture_id) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!valid_id(texture_id, textures)) return fail("Invalid texture id", INVALID_ARGUMENT);
    if (result(e->SetTexture(h, base(textures[texture_id])), "SetTexture")) return ERROR_NATIVE;
    record_value(id, h, VALUE_TEXTURE, nullptr, 0, texture_id);
    if (recording_effect == id) return 0;
    texture_bindings.erase(std::remove_if(texture_bindings.begin(), texture_bindings.end(),
        [id, h](const TextureBinding& binding) { return binding.effect == id && binding.parameter == h; }),
        texture_bindings.end());
    texture_bindings.push_back({id, h, texture_id});
    return 0;
} TR_CATCH

TR_API tr_release_effect(int id) try {
    if (!valid_id(id, effects)) return fail("Invalid effect id", INVALID_ARGUMENT);
    if (recording_effect == id) return fail("End parameter recording before releasing effect", INVALID_ARGUMENT);
    for (auto& b : param_blocks) {
        if (b.effect != id) continue;
        if (b.handle) effects[id].effect->DeleteParameterBlock(b.handle);
        for (const auto& value : b.values)
            if (value.texture >= 0) effects[id].effect->SetTexture(value.parameter, nullptr);
        b = ParamBlock{};
    }
    // Clear pool references even when the replacement omits this parameter.
    // Rebind surviving effects afterward because the parameter may be shared.
    for (const auto& binding : texture_bindings)
        if (binding.effect == id && result(effects[id].effect->SetTexture(binding.parameter, nullptr),
                                          "Unbind released effect texture")) return ERROR_NATIVE;
    texture_bindings.erase(std::remove_if(texture_bindings.begin(), texture_bindings.end(),
        [id](const TextureBinding& binding) { return binding.effect == id; }), texture_bindings.end());
    effects[id] = Effect{};
    return rebind_textures();
} TR_CATCH

TR_API tr_release_mesh(int id) try {
    if (!valid_id(id, meshes)) return fail("Invalid mesh id", INVALID_ARGUMENT);
    // Remove device references as well as our ownership of the buffers.
    device->SetStreamSource(0, nullptr, 0, 0);
    device->SetIndices(nullptr);
    meshes[id] = Mesh{};
    return 0;
} TR_CATCH

TR_API tr_release_texture(int id) try {
    if (!valid_id(id, textures)) return fail("Invalid texture id", INVALID_ARGUMENT);
    for (const auto& b : param_blocks) {
        if (b.effect < 0) continue;
        for (const auto& value : b.values)
            if (value.texture == id) return fail("Delete parameter blocks before their textures", INVALID_ARGUMENT);
    }
    for (const auto& binding : texture_bindings) {
        if (binding.texture == id) {
            if (result(effects[binding.effect].effect->SetTexture(binding.parameter, nullptr),
                       "Unbind released texture")) return ERROR_NATIVE;
        }
    }
    texture_bindings.erase(std::remove_if(texture_bindings.begin(), texture_bindings.end(),
        [id](const TextureBinding& binding) { return binding.texture == id; }), texture_bindings.end());
    for (DWORD i = 0; i < 16; ++i) device->SetTexture(i, nullptr);
    for (DWORD i = 0; i < 4; ++i) device->SetTexture(D3DVERTEXTEXTURESAMPLER0 + i, nullptr);
    textures[id] = Texture{};
    return rebind_textures();
} TR_CATCH

namespace {
bool is_2d_target(int id) {
    return valid_id(id, textures) && textures[id].kind == TEXTURE_TARGET;
}
// Whether a draw reads texture id `texture`: as its stage 0 texture, a value
// of its parameter block or a binding (tr_set_texture) on its effect.
// Target copies and switches use only their texture field. Call after the
// record's block id is validated.
bool samples(const Draw& d, int texture) {
    if (d.topology == TOPOLOGY_COPY_TARGET || d.topology == TOPOLOGY_SET_TARGET) return d.texture == texture;
    if (d.topology == TOPOLOGY_CLEAR_DEPTH || d.topology == TOPOLOGY_CLEAR_COLOUR
        || d.topology == TOPOLOGY_COPY_FRAME) return false;
    if (d.texture == texture) return true;
    if (d.block >= 0)
        for (const auto& value : param_blocks[d.block].values)
            if (value.kind == VALUE_TEXTURE && value.texture == texture) return true;
    for (const auto& binding : texture_bindings)
        if (binding.effect == d.effect && binding.texture == texture) return true;
    return false;
}
int validate_draws(const Draw* draws, int draw_count) {
    if (draw_count < 0 || (!draws && draw_count) || draw_count > INT_MAX / 10)
        return fail("Invalid draw list", INVALID_ARGUMENT);
    bool copied = false;
    int bound = -1;  // the 2D target a topology 7 record made the render target
    for (int i = 0; i < draw_count; ++i) {
        const auto& d = draws[i];
        if (d.topology == TOPOLOGY_CLEAR_COLOUR) continue;
        if (d.topology == TOPOLOGY_CLEAR_DEPTH) {
            if (bound >= 0) return fail("A depth clear while a 2D target has no depth surface", INVALID_ARGUMENT);
            continue;
        }
        if (d.topology == TOPOLOGY_COPY_FRAME) {
            if (bound >= 0) return fail("A frame copy while a 2D target is the render target", INVALID_ARGUMENT);
            copied = true;
            continue;
        }
        if (d.topology == TOPOLOGY_COPY_TARGET || d.topology == TOPOLOGY_SET_TARGET) {
            const bool restore = d.topology == TOPOLOGY_SET_TARGET && d.texture == -1;
            if (!restore && !is_2d_target(d.texture))
                return fail("A target copy or switch needs a 2D render target id", INVALID_ARGUMENT);
            if (d.texture == bound && !restore)
                return fail("A target is copied into or bound while it is the render target", INVALID_ARGUMENT);
            if (d.topology == TOPOLOGY_SET_TARGET) bound = d.texture;
            continue;
        }
        if (!valid_id(d.effect, effects) || !valid_id(d.mesh, meshes))
            return fail("Invalid effect/mesh in draw list", INVALID_ARGUMENT);
        const auto& m = meshes[d.mesh];
        if (d.topology != TOPOLOGY_TRIANGLES && d.topology != TOPOLOGY_LINES && d.topology != TOPOLOGY_SCREEN)
            return fail("Invalid draw topology", INVALID_ARGUMENT);
        if (d.texture == FRAME_TEXTURE && !copied)
            return fail("A frame-copy draw precedes its frame copy", INVALID_ARGUMENT);
        // Triangles count indices (three per primitive); lines count vertices
        // (two); screen quads count vertices (three).
        const bool lines = d.topology == TOPOLOGY_LINES, screen = d.topology == TOPOLOGY_SCREEN;
        const size_t count = lines || screen ? m.vertex_count : m.index_count;
        const size_t per = lines ? 2 : 3;
        if ((d.topology == TOPOLOGY_TRIANGLES && !m.index_count) || d.start_index < 0 || d.primitive_count < -1
            || d.block < -1 || d.preset < -1 || d.post_preset < -1
            || (d.texture < -1 && d.texture != FRAME_TEXTURE) || d.texture_transform < -1
            || static_cast<size_t>(d.start_index) > count
            || (d.primitive_count >= 0 && static_cast<size_t>(d.primitive_count) > (count - d.start_index) / per)
            || (d.primitive_count == -1 && d.start_index != 0)) {
            // Name the draw and the mesh it reached: a scene that kept a released mesh id
            // reaches whichever mesh took the slot next.
            std::snprintf(last_error, sizeof(last_error),
                          "Invalid draw index range: draw %d (mesh %d, topology %d, start %d, count %d); "
                          "the mesh has %u vertices, %u indices",
                          i, d.mesh, d.topology, d.start_index, d.primitive_count, m.vertex_count, m.index_count);
            return INVALID_ARGUMENT;
        }
        if (d.block >= 0 && (static_cast<size_t>(d.block) >= param_blocks.size()
            || param_blocks[d.block].effect != d.effect))
            return fail("Invalid parameter block", INVALID_ARGUMENT);
        if ((d.preset >= 0 && static_cast<size_t>(d.preset) >= presets.size())
            || (d.post_preset >= 0 && static_cast<size_t>(d.post_preset) >= presets.size()))
            return fail("Invalid render state preset", INVALID_ARGUMENT);
        if (d.texture >= 0 && !valid_id(d.texture, textures))
            return fail("Invalid draw texture", INVALID_ARGUMENT);
        if (d.texture_transform >= 0 && static_cast<size_t>(d.texture_transform) >= texture_transforms.size())
            return fail("Invalid texture transform", INVALID_ARGUMENT);
        if (bound >= 0 && samples(d, bound))
            return fail("A draw samples the render target it draws into", INVALID_ARGUMENT);
    }
    return 0;
}

DWORD clear_colour(float r, float g, float b) {
    const auto byte = [](float value) { return static_cast<DWORD>(std::clamp(value, 0.0f, 1.0f) * 255.0f); };
    return D3DCOLOR_XRGB(byte(r), byte(g), byte(b));
}

HRESULT apply_block(ID3DXEffect* e, const ParamBlock& b) {
    if (!b.direct) return e->ApplyParameterBlock(b.handle);
    for (const auto& value : b.values) {
        const HRESULT hr = replay_value(e, value);
        if (FAILED(hr)) return hr;
    }
    return S_OK;
}

// Copy the bound render target into frame_copy (A8R8G8B8, DEFAULT pool,
// recreated when the target size changes) outside the scene, as the engine's
// FUN_140106eb0 does (point filter).
HRESULT stretch_into(IDirect3DSurface9* source, IDirect3DSurface9* destination) {
    // The active viewport is the source area, including captures and bloom
    // targets. Never scale the unused part of a monitor-sized back buffer.
    D3DVIEWPORT9 viewport = {};
    HRESULT hr = device->GetViewport(&viewport);
    if (FAILED(hr)) return hr;
    const RECT rect = {static_cast<LONG>(viewport.X), static_cast<LONG>(viewport.Y),
                       static_cast<LONG>(viewport.X + viewport.Width),
                       static_cast<LONG>(viewport.Y + viewport.Height)};
    hr = device->EndScene();
    if (SUCCEEDED(hr)) {
        hr = device->StretchRect(source, &rect, destination, nullptr, D3DTEXF_POINT);
        const HRESULT begin = device->BeginScene();
        if (SUCCEEDED(hr)) hr = begin;
    }
    return hr;
}

HRESULT copy_frame() {
    Com<IDirect3DSurface9> source, destination;
    D3DVIEWPORT9 viewport = {};
    HRESULT hr = device->GetRenderTarget(0, &source.p);
    if (SUCCEEDED(hr)) hr = device->GetViewport(&viewport);
    if (SUCCEEDED(hr) && (!frame_copy.p || frame_copy_width != viewport.Width || frame_copy_height != viewport.Height)) {
        frame_copy.reset(); frame_copy_width = frame_copy_height = 0;
        hr = device->CreateTexture(viewport.Width, viewport.Height, 1, D3DUSAGE_RENDERTARGET, D3DFMT_A8R8G8B8,
                                   D3DPOOL_DEFAULT, &frame_copy.p, nullptr);
        if (SUCCEEDED(hr)) { frame_copy_width = viewport.Width; frame_copy_height = viewport.Height; }
    }
    if (SUCCEEDED(hr)) hr = frame_copy->GetSurfaceLevel(0, &destination.p);
    if (SUCCEEDED(hr)) hr = stretch_into(source.p, destination.p);
    return hr;
}

// Copy the bound render target into a 2D target (topology 5), stretched to
// the target's size: the engine's scene and distortion copies (FUN_140106eb0,
// point filter) into its full-size A8R8G8B8 textures (FUN_1400ea210).
HRESULT copy_to_target(int target) {
    Com<IDirect3DSurface9> source, destination;
    HRESULT hr = device->GetRenderTarget(0, &source.p);
    if (SUCCEEDED(hr)) hr = textures[target].texture->GetSurfaceLevel(0, &destination.p);
    if (SUCCEEDED(hr)) hr = stretch_into(source.p, destination.p);
    return hr;
}

// The frame's own render target, depth surface and viewport while topology 7
// records draw into 2D targets (the engine's bloom chain, FUN_1400effc0).
struct FrameTarget {
    Com<IDirect3DSurface9> target, depth;
    D3DVIEWPORT9 viewport = {};
    int bound = -1;
    D3DVIEWPORT9 bound_viewport = {};
    HRESULT save() {
        HRESULT hr = device->GetRenderTarget(0, &target.p);
        if (SUCCEEDED(hr)) {
            hr = device->GetDepthStencilSurface(&depth.p);
            if (hr == D3DERR_NOTFOUND) hr = S_OK;
        }
        if (SUCCEEDED(hr)) hr = device->GetViewport(&viewport);
        return hr;
    }
    HRESULT bind(int id) {
        if (id < 0) return restore();
        Com<IDirect3DSurface9> surface;
        const Texture& t = textures[id];
        HRESULT hr = t.texture->GetSurfaceLevel(0, &surface.p);
        if (SUCCEEDED(hr)) hr = device->SetRenderTarget(0, surface.p);
        if (FAILED(hr)) return hr;
        bound = id;  // the frame target is no longer bound: restore() must run
        hr = device->SetDepthStencilSurface(nullptr);
        bound_viewport = {0, 0, static_cast<DWORD>(t.width), static_cast<DWORD>(t.height), 0.0f, 1.0f};
        if (SUCCEEDED(hr)) hr = set_viewport(bound_viewport);
        return hr;
    }
    HRESULT restore() {
        if (bound < 0) return S_OK;
        HRESULT hr = device->SetRenderTarget(0, target.p);
        const HRESULT ds = device->SetDepthStencilSurface(depth.p);
        const HRESULT vp = set_viewport(viewport);
        bound = -1;
        if (FAILED(hr)) return hr;
        return FAILED(ds) ? ds : vp;
    }
    // The frame's state block restores the frame viewport before each draw.
    HRESULT reapply_viewport() { return bound >= 0 ? set_viewport(bound_viewport) : S_OK; }
};

int draw_frame(DWORD colour, const Draw* draws, int draw_count) {
    int status = frame_result(device->Clear(0, nullptr, D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER | D3DCLEAR_STENCIL,
                           colour, 1.0f, 0), "Clear");
    if (status) return status;
    status = frame_result(device->BeginScene(), "BeginScene");
    if (status) return status;
    Com<IDirect3DStateBlock9> previous;
    FrameTarget frame;
    HRESULT hr = device->CreateStateBlock(D3DSBT_ALL, &previous.p);
    if (SUCCEEDED(hr)) hr = frame.save();
    for (int i = 0; i < draw_count && SUCCEEDED(hr); ++i) {
        const auto& d = draws[i];
        if (d.topology == TOPOLOGY_CLEAR_DEPTH) {
            hr = device->Clear(0, nullptr, D3DCLEAR_ZBUFFER | D3DCLEAR_STENCIL, 0, 1.0f, 0);
            continue;
        }
        if (d.topology == TOPOLOGY_CLEAR_COLOUR) {
            hr = device->Clear(0, nullptr, D3DCLEAR_TARGET, static_cast<D3DCOLOR>(static_cast<unsigned>(d.start_index)),
                               1.0f, 0);
            continue;
        }
        if (d.topology == TOPOLOGY_COPY_FRAME || d.topology == TOPOLOGY_COPY_TARGET
            || d.topology == TOPOLOGY_SET_TARGET) {
            // Unbind the previous draw's textures first: the copy or the new
            // render target may be one of them.
            hr = previous->Apply();
            if (SUCCEEDED(hr)) hr = frame.reapply_viewport();
            if (SUCCEEDED(hr)) hr = d.topology == TOPOLOGY_COPY_FRAME ? copy_frame()
                                  : d.topology == TOPOLOGY_COPY_TARGET ? copy_to_target(d.texture)
                                  : frame.bind(d.texture);
            continue;
        }
        auto& e = effects[d.effect];
        auto& m = meshes[d.mesh];
        // External presets are not necessarily states saved by ID3DXEffect.
        // Restore the baseline between draws as well as after the frame.
        hr = previous->Apply();
        if (SUCCEEDED(hr)) hr = frame.reapply_viewport();
        if (SUCCEEDED(hr)) hr = apply_fixed_function();
        if (FAILED(hr)) break;
        if (d.topology == TOPOLOGY_SCREEN) {
            D3DXMATRIX identity;
            D3DXMatrixIdentity(&identity);
            hr = device->SetTransform(D3DTS_WORLD, &identity);
            if (SUCCEEDED(hr)) hr = device->SetTransform(D3DTS_VIEW, &identity);
            if (SUCCEEDED(hr)) hr = device->SetTransform(D3DTS_PROJECTION, &identity);
        }
        if (SUCCEEDED(hr) && d.block >= 0) hr = apply_block(e.effect.p, param_blocks[d.block]);
        if (SUCCEEDED(hr) && d.texture >= 0) hr = device->SetTexture(0, base(textures[d.texture]));
        for (DWORD stage = 0; stage < 4 && SUCCEEDED(hr) && d.texture == FRAME_TEXTURE; ++stage)
            hr = device->SetTexture(stage, frame_copy.p);
        if (SUCCEEDED(hr) && d.texture_transform >= 0)
            hr = device->SetTransform(D3DTS_TEXTURE0, &texture_transforms[d.texture_transform]);
        if (FAILED(hr)) break;
        hr = m.fvf ? device->SetFVF(m.fvf)
                   : device->SetVertexDeclaration(m.declaration.p ? m.declaration.p : declaration.p);
        if (SUCCEEDED(hr)) hr = device->SetStreamSource(0, m.vb.p, 0, m.stride);
        if (SUCCEEDED(hr) && m.index_count && d.topology != TOPOLOGY_SCREEN) hr = device->SetIndices(m.ib.p);
        if (SUCCEEDED(hr)) hr = device->SetRenderState(D3DRS_ZENABLE, D3DZB_TRUE);
        if (SUCCEEDED(hr)) hr = device->SetRenderState(D3DRS_ZWRITEENABLE, TRUE);
        if (SUCCEEDED(hr)) hr = device->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
        if (SUCCEEDED(hr)) hr = device->SetRenderState(D3DRS_ZFUNC, D3DCMP_LESSEQUAL);
        if (SUCCEEDED(hr)) hr = e.effect->SetTechnique(e.technique);
        UINT passes = 0;
        if (SUCCEEDED(hr)) hr = e.effect->Begin(&passes, 0);
        if (FAILED(hr)) break;
        // Every pass but a trailing AlamoCleanup pass, or the one pass chosen.
        UINT first = 0, last = std::min(passes, e.passes);
        if (e.only_pass >= 0) {
            first = static_cast<UINT>(e.only_pass);
            last = first < passes ? first + 1 : first;
        }
        for (UINT pass = first; pass < last && SUCCEEDED(hr); ++pass) {
            // Presets apply before BeginPass, so the effect's states win;
            // post presets follow BeginPass, as the engine's prim overrides do.
            if (d.preset >= 0) hr = apply_states(presets[d.preset]);
            if (SUCCEEDED(hr)) hr = e.effect->BeginPass(pass);
            if (FAILED(hr)) break;
            if (d.post_preset >= 0) hr = apply_states(presets[d.post_preset]);
            if (SUCCEEDED(hr) && d.topology == TOPOLOGY_LINES)
                hr = device->DrawPrimitive(D3DPT_LINELIST, static_cast<UINT>(d.start_index),
                    d.primitive_count < 0 ? m.vertex_count / 2 : static_cast<UINT>(d.primitive_count));
            else if (SUCCEEDED(hr) && d.topology == TOPOLOGY_SCREEN)
                hr = device->DrawPrimitive(D3DPT_TRIANGLELIST, static_cast<UINT>(d.start_index),
                    d.primitive_count < 0 ? m.vertex_count / 3 : static_cast<UINT>(d.primitive_count));
            else if (SUCCEEDED(hr))
                hr = device->DrawIndexedPrimitive(D3DPT_TRIANGLELIST, 0, 0, m.vertex_count,
                    static_cast<UINT>(d.start_index),
                    d.primitive_count < 0 ? m.index_count / 3 : static_cast<UINT>(d.primitive_count));
            const HRESULT end = e.effect->EndPass();
            if (SUCCEEDED(hr)) hr = end;
        }
        const HRESULT end = e.effect->End();
        if (SUCCEEDED(hr)) hr = end;
    }
    const HRESULT target = frame.restore();
    if (SUCCEEDED(hr)) hr = target;
    const HRESULT restored = previous.p ? previous->Apply() : S_OK;
    if (SUCCEEDED(hr)) hr = restored;
    const HRESULT end = device->EndScene();
    if (SUCCEEDED(hr)) hr = end;
    return frame_result(hr, "Effect pass / Draw(Indexed)Primitive / EndScene");
}

int ensure_capture(int w, int h) {
    if (capture_width == w && capture_height == h && capture_target.p) return 0;
    Com<IDirect3DSurface9> target, depth, readback;
    HRESULT hr = device->CreateRenderTarget(static_cast<UINT>(w), static_cast<UINT>(h),
        D3DFMT_A8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE, &target.p, nullptr);
    if (SUCCEEDED(hr)) hr = device->CreateDepthStencilSurface(static_cast<UINT>(w), static_cast<UINT>(h),
        D3DFMT_D24S8, D3DMULTISAMPLE_NONE, 0, TRUE, &depth.p, nullptr);
    if (SUCCEEDED(hr)) hr = device->CreateOffscreenPlainSurface(static_cast<UINT>(w), static_cast<UINT>(h),
        D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &readback.p, nullptr);
    if (result(hr, "Create capture surfaces (A8R8G8B8/D24S8)")) return ERROR_NATIVE;
    capture_target = std::move(target); capture_depth = std::move(depth);
    capture_readback = std::move(readback); capture_width = w; capture_height = h;
    return 0;
}

struct CaptureState {
    Com<IDirect3DSurface9> target, depth;
    D3DVIEWPORT9 viewport = {};
    RECT scissor = {};
    bool saved = false;
    HRESULT save() {
        HRESULT hr = device->GetRenderTarget(0, &target.p);
        if (SUCCEEDED(hr)) {
            hr = device->GetDepthStencilSurface(&depth.p);
            if (hr == D3DERR_NOTFOUND) hr = S_OK;
        }
        if (SUCCEEDED(hr)) hr = device->GetViewport(&viewport);
        if (SUCCEEDED(hr)) hr = device->GetScissorRect(&scissor);
        saved = SUCCEEDED(hr);
        return hr;
    }
    HRESULT restore() {
        if (!saved) return S_OK;
        // Temporarily detach depth so different target sizes are compatible.
        HRESULT hr = device->SetDepthStencilSurface(nullptr);
        const HRESULT rt = device->SetRenderTarget(0, target.p);
        const HRESULT ds = device->SetDepthStencilSurface(depth.p);
        const HRESULT vp = device->SetViewport(&viewport);
        const HRESULT sr = device->SetScissorRect(&scissor);
        saved = false;
        if (FAILED(hr)) return hr;
        if (FAILED(rt)) return rt;
        if (FAILED(ds)) return ds;
        return FAILED(vp) ? vp : sr;
    }
    ~CaptureState() { if (saved) restore(); }
};
} // namespace

TR_API tr_render(float r, float g, float b, const Draw* draws, int draw_count) try {
    if (!device.p) return fail("No renderer", NOT_READY);
    // Qt can replace a native child window (reparenting); ResetEx would use the dead HWND.
    if (!IsWindow(window)) return fail("Renderer window was destroyed", WINDOW_LOST);
    int status = validate_draws(draws, draw_count);
    if (status) return status;
    if (reset_pending) { status = reset_device(); if (status) return status; }
    status = frame_result(device->CheckDeviceState(window), "CheckDeviceState");
    if (status) return status;
    status = frame_result(view_viewport(), "Set frame view viewport");
    if (status) return status;
    status = draw_frame(clear_colour(r, g, b), draws, draw_count);
    if (status) return status;
    const RECT rect = {0, 0, width, height};
    return frame_result(device->PresentEx(&rect, &rect, nullptr, nullptr, 0), "PresentEx");
} TR_CATCH

TR_API tr_capture(int w, int h, const Draw* draws, int draw_count,
                  float r, float g, float b, unsigned char* out_rgba) try {
    if (!device.p) return fail("No renderer", NOT_READY);
    if (w <= 0 || h <= 0 || w > INT_MAX / 4 || !out_rgba)
        return fail("Invalid capture size or output buffer", INVALID_ARGUMENT);
    int status = validate_draws(draws, draw_count);
    if (status) return status;
    if (reset_pending) { status = reset_device(); if (status) return status; }
    status = ensure_capture(w, h);
    if (status) return status;
    CaptureState previous;
    if (result(previous.save(), "Save render target/depth/viewport")) return ERROR_NATIVE;
    HRESULT hr = device->SetDepthStencilSurface(nullptr);
    if (SUCCEEDED(hr)) hr = device->SetRenderTarget(0, capture_target.p);
    if (SUCCEEDED(hr)) hr = device->SetDepthStencilSurface(capture_depth.p);
    D3DVIEWPORT9 viewport = {0, 0, static_cast<DWORD>(w), static_cast<DWORD>(h), 0.0f, 1.0f};
    if (SUCCEEDED(hr)) hr = set_viewport(viewport);
    status = frame_result(hr, "Set capture render target/depth/viewport");
    if (!status) status = draw_frame(clear_colour(r, g, b), draws, draw_count);
    if (!status) status = frame_result(device->GetRenderTargetData(capture_target.p, capture_readback.p),
                                     "GetRenderTargetData");
    if (!status) {
        D3DLOCKED_RECT locked = {};
        status = result(capture_readback->LockRect(&locked, nullptr, D3DLOCK_READONLY), "Lock capture readback");
        if (!status) {
            for (int y = 0; y < h; ++y) {
                const auto* src = static_cast<const unsigned char*>(locked.pBits)
                                + static_cast<size_t>(y) * locked.Pitch;
                auto* dst = out_rgba + static_cast<size_t>(y) * static_cast<size_t>(w) * 4;
                for (int x = 0; x < w; ++x) {
                    dst[4*x] = src[4*x+2]; dst[4*x+1] = src[4*x+1];
                    dst[4*x+2] = src[4*x]; dst[4*x+3] = src[4*x+3];
                }
            }
            status = result(capture_readback->UnlockRect(), "Unlock capture readback");
        }
    }
    // Restore even on shader/readback errors; retain the original diagnostic.
    hr = previous.restore();
    if (!status) status = frame_result(hr, "Restore render target/depth/viewport");
    return status;  // No CheckDeviceState/Present: hidden device windows can capture.
} TR_CATCH

namespace {
bool is_target(int id) {
    return valid_id(id, textures) && (textures[id].kind == TEXTURE_TARGET || textures[id].kind == TEXTURE_CUBE);
}
HRESULT target_surface(const Texture& t, int face, IDirect3DSurface9** surface) {
    return t.kind == TEXTURE_CUBE ? t.cube->GetCubeMapSurface(static_cast<D3DCUBEMAP_FACES>(face), 0, surface)
                                  : t.texture->GetSurfaceLevel(0, surface);
}
int check_face(int id, int face) {
    const int faces = textures[id].kind == TEXTURE_CUBE ? 6 : 1;
    return face >= 0 && face < faces ? 0 : fail("Invalid render target face", INVALID_ARGUMENT);
}
} // namespace

// A width x height (cube: width x width, six faces) A8R8G8B8 render target
// with its own D24S8 depth buffer, usable wherever a texture id is.
TR_API tr_create_target(int w, int h, int cube) try {
    if (ready()) return NOT_READY;
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || (cube && w != h))
        return fail("Invalid render target size", INVALID_ARGUMENT);
    Texture t; t.width = w; t.height = h; t.kind = cube ? TEXTURE_CUBE : TEXTURE_TARGET;
    if (result(upload(t), "Create render target (A8R8G8B8/D24S8)")) return ERROR_NATIVE;
    return store_resource(std::move(t), textures);
} TR_CATCH

// Clear one target (or cube face) to argb, depth 1 and stencil 0, then draw
// the list into it with the same per-draw rules as tr_render. The back buffer,
// depth surface and viewport are restored afterwards; nothing is presented.
TR_API tr_render_target(int target, int face, unsigned int argb, const Draw* draws, int draw_count) try {
    if (!device.p) return fail("No renderer", NOT_READY);
    if (!is_target(target)) return fail("Invalid render target id", INVALID_ARGUMENT);
    int status = check_face(target, face);
    if (!status) status = validate_draws(draws, draw_count);
    if (status) return status;
    for (int i = 0; i < draw_count; ++i)
        if (samples(draws[i], target)) return fail("A draw samples its own render target", INVALID_ARGUMENT);
    if (reset_pending) { status = reset_device(); if (status) return status; }
    const Texture& t = textures[target];
    Com<IDirect3DSurface9> surface;
    if (result(target_surface(t, face, &surface.p), "Get render target surface")) return ERROR_NATIVE;
    CaptureState previous;
    if (result(previous.save(), "Save render target/depth/viewport")) return ERROR_NATIVE;
    HRESULT hr = device->SetDepthStencilSurface(nullptr);
    if (SUCCEEDED(hr)) hr = device->SetRenderTarget(0, surface.p);
    if (SUCCEEDED(hr)) hr = device->SetDepthStencilSurface(t.depth.p);
    D3DVIEWPORT9 viewport = {0, 0, static_cast<DWORD>(t.width), static_cast<DWORD>(t.height), 0.0f, 1.0f};
    if (SUCCEEDED(hr)) hr = set_viewport(viewport);
    status = frame_result(hr, "Set target render target/depth/viewport");
    if (!status) status = draw_frame(static_cast<DWORD>(argb), draws, draw_count);
    hr = previous.restore();
    if (!status) status = frame_result(hr, "Restore render target/depth/viewport");
    return status;
} TR_CATCH

// Copy a 2D target into a new texture with a full mip chain built by
// D3DXFilterTexture(D3DX_DEFAULT) from level 0, as the editor bakes chunks.
TR_API tr_bake_texture(int target) try {
    if (ready()) return NOT_READY;
    if (!is_target(target) || textures[target].kind != TEXTURE_TARGET)
        return fail("Bake needs a 2D render target id", INVALID_ARGUMENT);
    const Texture& source = textures[target];
    Texture t; t.width = source.width; t.height = source.height; t.kind = TEXTURE_BAKED;
    Com<IDirect3DSurface9> from, to;
    HRESULT hr = device->CreateTexture(static_cast<UINT>(t.width), static_cast<UINT>(t.height), 0, 0,
                                       D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &t.system.p, nullptr);
    if (SUCCEEDED(hr)) hr = source.texture->GetSurfaceLevel(0, &from.p);
    if (SUCCEEDED(hr)) hr = t.system->GetSurfaceLevel(0, &to.p);
    if (SUCCEEDED(hr)) hr = device->GetRenderTargetData(from.p, to.p);
    if (result(hr, "Read back bake target")) return ERROR_NATIVE;
    if (result(D3DXFilterTexture(t.system.p, nullptr, 0, D3DX_DEFAULT), "D3DXFilterTexture")) return ERROR_NATIVE;
    if (result(upload(t), "Upload baked texture")) return ERROR_NATIVE;
    return store_resource(std::move(t), textures);
} TR_CATCH

// Read a target face (level 0) or a baked texture level as top-down RGBA.
TR_API tr_read_texture(int id, int face, int level, int w, int h, unsigned char* out_rgba) try {
    if (ready()) return NOT_READY;
    if (!valid_id(id, textures) || !out_rgba) return fail("Invalid texture id or buffer", INVALID_ARGUMENT);
    const Texture& t = textures[id];
    Com<IDirect3DSurface9> readback, source;
    int status = 0;
    if (t.kind == TEXTURE_BAKED) {
        if (level < 0 || static_cast<DWORD>(level) >= t.system->GetLevelCount() || face)
            return fail("Invalid baked texture level", INVALID_ARGUMENT);
        if (result(t.system->GetSurfaceLevel(static_cast<UINT>(level), &readback.p), "Get baked level"))
            return ERROR_NATIVE;
    } else if (is_target(id)) {
        status = check_face(id, face);
        if (status) return status;
        if (level) return fail("Targets have one level", INVALID_ARGUMENT);
        HRESULT hr = target_surface(t, face, &source.p);
        if (SUCCEEDED(hr)) hr = device->CreateOffscreenPlainSurface(static_cast<UINT>(t.width),
            static_cast<UINT>(t.height), D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &readback.p, nullptr);
        if (SUCCEEDED(hr)) hr = device->GetRenderTargetData(source.p, readback.p);
        if (result(hr, "Read back render target")) return ERROR_NATIVE;
    } else {
        return fail("Only targets and baked textures can be read", INVALID_ARGUMENT);
    }
    D3DSURFACE_DESC desc = {};
    if (result(readback->GetDesc(&desc), "Get readback size")) return ERROR_NATIVE;
    if (desc.Width != static_cast<UINT>(w) || desc.Height != static_cast<UINT>(h))
        return fail("Readback buffer size does not match the texture level", INVALID_ARGUMENT);
    D3DLOCKED_RECT locked = {};
    if (result(readback->LockRect(&locked, nullptr, D3DLOCK_READONLY), "Lock readback")) return ERROR_NATIVE;
    for (UINT y = 0; y < desc.Height; ++y) {
        const auto* src = static_cast<const unsigned char*>(locked.pBits) + static_cast<size_t>(y) * locked.Pitch;
        auto* dst = out_rgba + static_cast<size_t>(y) * desc.Width * 4;
        for (UINT x = 0; x < desc.Width; ++x) {
            dst[4*x] = src[4*x+2]; dst[4*x+1] = src[4*x+1];
            dst[4*x+2] = src[4*x]; dst[4*x+3] = src[4*x+3];
        }
    }
    return result(readback->UnlockRect(), "Unlock readback");
} TR_CATCH

TR_API tr_last_error(char* buf, int len) try {
    if (!buf || len < 1) return INVALID_ARGUMENT;
    copy_text(buf, len, last_error); return 0;
} TR_CATCH

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_DETACH && reserved) process_exiting = true;
    return TRUE;
}
