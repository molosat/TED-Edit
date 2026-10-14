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
#include <utility>
#include <vector>

#define TR_API extern "C" __declspec(dllexport) int __cdecl
#define TR_CATCH catch (const std::exception& e) { return fail(e.what()); } \
                 catch (...) { return fail("Unexpected native exception"); }

namespace {
constexpr int ERROR_NATIVE = -1, UNKNOWN_KEY = -2, INVALID_ARGUMENT = -3;
constexpr int NOT_READY = -4, FRAME_SKIPPED = 1;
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
struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    Com<IDirect3DVertexBuffer9> vb;
    Com<IDirect3DIndexBuffer9> ib;
};
struct Texture { std::vector<char> bytes; Com<IDirect3DTexture9> texture; };
struct Effect {
    Com<ID3DXEffect> effect;
    D3DXHANDLE technique = nullptr;
};
struct TextureBinding { int effect; D3DXHANDLE parameter; int texture; };
Com<IDirect3D9Ex> d3d;
Com<IDirect3DDevice9Ex> device;
Com<ID3DXEffectPool> pool;
Com<IDirect3DVertexDeclaration9> declaration;
Com<IDirect3DSurface9> capture_target, capture_depth, capture_readback;
int capture_width = 0, capture_height = 0;
std::vector<Mesh> meshes;
std::vector<Texture> textures;
std::vector<Effect> effects;
std::vector<TextureBinding> texture_bindings;
HWND window = nullptr;
int width = 1, height = 1;
bool reset_pending = false, effects_lost = false;

bool occupied(const Effect& e) { return e.effect.p != nullptr; }
bool occupied(const Mesh& m) { return !m.vertices.empty(); }
bool occupied(const Texture& t) { return !t.bytes.empty(); }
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
}
int ready() {
    return device.p && !reset_pending ? 0 : fail("Renderer is not ready", NOT_READY);
}
D3DPRESENT_PARAMETERS presentation() {
    D3DPRESENT_PARAMETERS pp = {};
    pp.BackBufferWidth = static_cast<UINT>(width);
    pp.BackBufferHeight = static_cast<UINT>(height);
    pp.BackBufferFormat = D3DFMT_UNKNOWN;
    pp.BackBufferCount = 1;
    pp.SwapEffect = D3DSWAPEFFECT_DISCARD;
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
    mesh.vb.reset(); mesh.ib.reset();
    const UINT vb_size = static_cast<UINT>(mesh.vertices.size() * sizeof(Vertex));
    const UINT ib_size = static_cast<UINT>(mesh.indices.size() * sizeof(unsigned int));
    HRESULT hr = device->CreateVertexBuffer(vb_size, D3DUSAGE_WRITEONLY, 0,
                                            D3DPOOL_DEFAULT, &mesh.vb.p, nullptr);
    if (FAILED(hr)) return hr;
    hr = device->CreateIndexBuffer(ib_size, D3DUSAGE_WRITEONLY, D3DFMT_INDEX32,
                                   D3DPOOL_DEFAULT, &mesh.ib.p, nullptr);
    if (FAILED(hr)) return hr;
    void* data = nullptr;
    hr = mesh.vb->Lock(0, 0, &data, 0);
    if (FAILED(hr)) return hr;
    std::memcpy(data, mesh.vertices.data(), vb_size);
    hr = mesh.vb->Unlock();
    if (FAILED(hr)) return hr;
    hr = mesh.ib->Lock(0, 0, &data, 0);
    if (FAILED(hr)) return hr;
    std::memcpy(data, mesh.indices.data(), ib_size);
    return mesh.ib->Unlock();
}
HRESULT upload(Texture& texture) {
    texture.texture.reset();
    // June 2010 D3DX uses DEFAULT (rather than MANAGED) on a 9Ex device.
    return D3DXCreateTextureFromFileInMemory(device.p, texture.bytes.data(),
        static_cast<UINT>(texture.bytes.size()), &texture.texture.p);
}
int rebind_textures() {
    // Replaying setter order also restores shared pool parameters after an old
    // effect/texture is unbound during replacement.
    for (const auto& binding : texture_bindings)
        if (result(effects[binding.effect].effect->SetTexture(binding.parameter,
                   textures[binding.texture].texture.p), "Rebind texture")) return ERROR_NATIVE;
    return 0;
}
void destroy() {
    release_capture();
    texture_bindings.clear();
    effects.clear(); meshes.clear(); textures.clear(); declaration.reset();
    pool.reset(); device.reset(); d3d.reset(); window = nullptr;
    reset_pending = effects_lost = false;
}
int reset_device() {
    reset_pending = true;
    if (!effects_lost) {
        // Drop state blocks and effect/pool references to default-pool textures.
        for (const auto& binding : texture_bindings)
            effects[binding.effect].effect->SetTexture(binding.parameter, nullptr);
        for (auto& e : effects) {
            if (occupied(e)) e.effect->OnLostDevice();
        }
        effects_lost = true;
        device->SetStreamSource(0, nullptr, 0, 0);
        device->SetIndices(nullptr);
        device->SetVertexDeclaration(nullptr);
        for (DWORD i = 0; i < 16; ++i) device->SetTexture(i, nullptr);
        for (DWORD i = 0; i < 4; ++i) device->SetTexture(D3DVERTEXTEXTURESAMPLER0 + i, nullptr);
    }
    declaration.reset();
    // Cached render targets/depth are DEFAULT pool and cannot survive ResetEx.
    release_capture();
    for (auto& m : meshes) { m.vb.reset(); m.ib.reset(); }
    for (auto& t : textures) t.texture.reset();
    auto pp = presentation();
    HRESULT hr = device->ResetEx(&pp, nullptr);
    if (hr == D3DERR_DEVICELOST || hr == S_PRESENT_OCCLUDED) return FRAME_SKIPPED;
    if (result(hr, "ResetEx")) return ERROR_NATIVE;
    if (result(make_declaration(), "CreateVertexDeclaration")) return ERROR_NATIVE;
    for (auto& m : meshes) if (occupied(m) && result(upload(m), "Recreate mesh")) return ERROR_NATIVE;
    for (auto& t : textures) if (occupied(t) && result(upload(t), "Recreate texture")) return ERROR_NATIVE;
    for (auto& e : effects) {
        if (occupied(e) && result(e.effect->OnResetDevice(), "Effect OnResetDevice")) return ERROR_NATIVE;
    }
    if (rebind_textures()) return ERROR_NATIVE;
    effects_lost = reset_pending = false;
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
        return FRAME_SKIPPED;
    }
    return result(hr, operation);
}
} // namespace

TR_API tr_create(HWND hwnd, int w, int h) try {
    if (device.p) return fail("Only one renderer may exist", INVALID_ARGUMENT);
    if (!IsWindow(hwnd) || w < 1 || h < 1) return fail("Invalid HWND or size", INVALID_ARGUMENT);
    window = hwnd; width = w; height = h;
    HRESULT hr = Direct3DCreate9Ex(D3D_SDK_VERSION, &d3d.p);
    if (SUCCEEDED(hr)) {
        auto pp = presentation();
        hr = d3d->CreateDeviceEx(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd,
            D3DCREATE_HARDWARE_VERTEXPROCESSING | D3DCREATE_FPU_PRESERVE, &pp, nullptr, &device.p);
        if (FAILED(hr)) {
            pp = presentation();
            hr = d3d->CreateDeviceEx(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd,
                D3DCREATE_SOFTWARE_VERTEXPROCESSING | D3DCREATE_FPU_PRESERVE, &pp, nullptr, &device.p);
        }
    }
    if (SUCCEEDED(hr)) hr = D3DXCreateEffectPool(&pool.p);
    if (SUCCEEDED(hr)) hr = make_declaration();
    if (FAILED(hr)) { result(hr, "Create D3D9Ex renderer (D24S8)"); destroy(); return ERROR_NATIVE; }
    last_error[0] = '\0';
    return 0;
} TR_CATCH

TR_API tr_resize(int w, int h) try {
    if (!device.p) return fail("No renderer", NOT_READY);
    if (w < 1 || h < 1) return FRAME_SKIPPED;
    width = w; height = h;
    return reset_device();
} TR_CATCH

TR_API tr_destroy() try { destroy(); return 0; } TR_CATCH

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
        hr = e.effect->FindNextValidTechnique(nullptr, &e.technique);
        if (SUCCEEDED(hr) && e.technique) hr = e.effect->SetTechnique(e.technique);
        else hr = D3DERR_NOTAVAILABLE;
        result(hr, "Find/set first valid technique");
    }
    if (FAILED(hr)) { copy_text(err, errlen, last_error); return ERROR_NATIVE; }
    return store_resource(std::move(e), effects);
} catch (const std::exception& e) {
    fail(e.what()); copy_text(err, errlen, last_error); return ERROR_NATIVE;
} catch (...) {
    fail("Unexpected effect exception"); copy_text(err, errlen, last_error); return ERROR_NATIVE;
}

TR_API tr_effect_technique(int id, char* name, int len) try {
    if (!valid_id(id, effects) || !name || len < 1) return fail("Invalid technique query", INVALID_ARGUMENT);
    D3DXTECHNIQUE_DESC desc = {};
    if (result(effects[id].effect->GetTechniqueDesc(effects[id].technique, &desc), "GetTechniqueDesc"))
        return ERROR_NATIVE;
    copy_text(name, len, desc.Name ? desc.Name : "(unnamed)");
    return 0;
} TR_CATCH

TR_API tr_load_texture(const void* bytes, int size) try {
    if (ready()) return NOT_READY;
    if (!bytes || size <= 0) return fail("Empty texture", INVALID_ARGUMENT);
    Texture t;
    const char* data = static_cast<const char*>(bytes);
    t.bytes.assign(data, data + size);
    if (result(upload(t), "D3DXCreateTextureFromFileInMemory")) return ERROR_NATIVE;
    return store_resource(std::move(t), textures);
} TR_CATCH

TR_API tr_set_mesh(const float* positions, const float* normals, const unsigned int* colours,
                   int vertex_count, const unsigned int* indices, int index_count) try {
    if (ready()) return NOT_READY;
    if (!positions || !normals || !colours || !indices || vertex_count <= 0 || index_count <= 0
        || index_count % 3 || static_cast<size_t>(vertex_count) > UINT_MAX / sizeof(Vertex)
        || static_cast<size_t>(index_count) > UINT_MAX / sizeof(unsigned int))
        return fail("Invalid triangle mesh arrays/counts", INVALID_ARGUMENT);
    Mesh m;
    m.vertices.resize(vertex_count);
    m.indices.assign(indices, indices + index_count);
    for (unsigned int index : m.indices)
        if (index >= static_cast<unsigned int>(vertex_count)) return fail("Mesh index out of bounds", INVALID_ARGUMENT);
    for (int i = 0; i < vertex_count; ++i) {
        std::memcpy(m.vertices[i].position, positions + static_cast<size_t>(i) * 3, 3 * sizeof(float));
        std::memcpy(m.vertices[i].normal, normals + static_cast<size_t>(i) * 3, 3 * sizeof(float));
        m.vertices[i].colour = colours[i];
    }
    if (result(upload(m), "Upload mesh")) return ERROR_NATIVE;
    return store_resource(std::move(m), meshes);
} TR_CATCH

TR_API tr_set_matrix(int id, const char* key, const float* values) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values) return fail("Null matrix", INVALID_ARGUMENT);
    D3DXMATRIX matrix; std::memcpy(&matrix, values, sizeof(matrix));
    return result(e->SetMatrix(h, &matrix), "SetMatrix");
} TR_CATCH

TR_API tr_set_matrix_array(int id, const char* key, const float* values, int count) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values || count <= 0) return fail("Invalid matrix array", INVALID_ARGUMENT);
    std::vector<D3DXMATRIX> matrices(count);
    std::memcpy(matrices.data(), values, static_cast<size_t>(count) * sizeof(D3DXMATRIX));
    return result(e->SetMatrixArray(h, matrices.data(), static_cast<UINT>(count)), "SetMatrixArray");
} TR_CATCH

TR_API tr_set_vector(int id, const char* key, const float* values) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values) return fail("Null vector", INVALID_ARGUMENT);
    D3DXVECTOR4 vector(values[0], values[1], values[2], values[3]);
    return result(e->SetVector(h, &vector), "SetVector");
} TR_CATCH

TR_API tr_set_float_array(int id, const char* key, const float* values, int count) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!values || count <= 0) return fail("Invalid float array", INVALID_ARGUMENT);
    return result(e->SetFloatArray(h, values, static_cast<UINT>(count)), "SetFloatArray");
} TR_CATCH

TR_API tr_set_texture(int id, const char* key, int texture_id) try {
    ID3DXEffect* e = nullptr; D3DXHANDLE h = nullptr;
    const int status = parameter(id, key, e, h); if (status) return status;
    if (!valid_id(texture_id, textures)) return fail("Invalid texture id", INVALID_ARGUMENT);
    if (result(e->SetTexture(h, textures[texture_id].texture.p), "SetTexture")) return ERROR_NATIVE;
    texture_bindings.erase(std::remove_if(texture_bindings.begin(), texture_bindings.end(),
        [id, h](const TextureBinding& binding) { return binding.effect == id && binding.parameter == h; }),
        texture_bindings.end());
    texture_bindings.push_back({id, h, texture_id});
    return 0;
} TR_CATCH

TR_API tr_release_effect(int id) try {
    if (!valid_id(id, effects)) return fail("Invalid effect id", INVALID_ARGUMENT);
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
int validate_draws(const int* draws, int draw_count) {
    if (draw_count < 0 || (!draws && draw_count) || draw_count > INT_MAX / 2)
        return fail("Invalid draw list", INVALID_ARGUMENT);
    for (int i = 0; i < draw_count; ++i)
        if (!valid_id(draws[2*i], effects) || !valid_id(draws[2*i+1], meshes))
            return fail("Invalid effect/mesh in draw list", INVALID_ARGUMENT);
    return 0;
}

int draw_frame(float r, float g, float b, const int* draws, int draw_count) {
    const auto byte = [](float value) { return static_cast<DWORD>(std::clamp(value, 0.0f, 1.0f) * 255.0f); };
    int status = frame_result(device->Clear(0, nullptr, D3DCLEAR_TARGET | D3DCLEAR_ZBUFFER | D3DCLEAR_STENCIL,
                           D3DCOLOR_XRGB(byte(r), byte(g), byte(b)), 1.0f, 0), "Clear");
    if (status) return status;
    status = frame_result(device->BeginScene(), "BeginScene");
    if (status) return status;
    HRESULT hr = S_OK;
    for (int i = 0; i < draw_count && SUCCEEDED(hr); ++i) {
        auto& e = effects[draws[2*i]];
        auto& m = meshes[draws[2*i+1]];
        hr = device->SetVertexDeclaration(declaration.p);
        if (SUCCEEDED(hr)) hr = device->SetStreamSource(0, m.vb.p, 0, sizeof(Vertex));
        if (SUCCEEDED(hr)) hr = device->SetIndices(m.ib.p);
        if (SUCCEEDED(hr)) hr = device->SetRenderState(D3DRS_ZENABLE, D3DZB_TRUE);
        if (SUCCEEDED(hr)) hr = device->SetRenderState(D3DRS_ZWRITEENABLE, TRUE);
        if (SUCCEEDED(hr)) hr = device->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
        if (SUCCEEDED(hr)) hr = e.effect->SetTechnique(e.technique);
        UINT passes = 0;
        if (SUCCEEDED(hr)) hr = e.effect->Begin(&passes, 0);
        if (FAILED(hr)) break;
        for (UINT pass = 0; pass < passes && SUCCEEDED(hr); ++pass) {
            hr = e.effect->BeginPass(pass);
            if (FAILED(hr)) break;
            hr = device->DrawIndexedPrimitive(D3DPT_TRIANGLELIST, 0, 0,
                    static_cast<UINT>(m.vertices.size()), 0, static_cast<UINT>(m.indices.size() / 3));
            const HRESULT end = e.effect->EndPass();
            if (SUCCEEDED(hr)) hr = end;
        }
        const HRESULT end = e.effect->End();
        if (SUCCEEDED(hr)) hr = end;
    }
    const HRESULT end = device->EndScene();
    if (SUCCEEDED(hr)) hr = end;
    return frame_result(hr, "Effect pass / DrawIndexedPrimitive / EndScene");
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
    bool saved = false;
    HRESULT save() {
        HRESULT hr = device->GetRenderTarget(0, &target.p);
        if (SUCCEEDED(hr)) {
            hr = device->GetDepthStencilSurface(&depth.p);
            if (hr == D3DERR_NOTFOUND) hr = S_OK;
        }
        if (SUCCEEDED(hr)) hr = device->GetViewport(&viewport);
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
        saved = false;
        if (FAILED(hr)) return hr;
        if (FAILED(rt)) return rt;
        if (FAILED(ds)) return ds;
        return vp;
    }
    ~CaptureState() { if (saved) restore(); }
};
} // namespace

TR_API tr_render(float r, float g, float b, const int* draws, int draw_count) try {
    if (!device.p) return fail("No renderer", NOT_READY);
    int status = validate_draws(draws, draw_count);
    if (status) return status;
    if (reset_pending) { status = reset_device(); if (status) return status; }
    status = frame_result(device->CheckDeviceState(window), "CheckDeviceState");
    if (status) return status;
    status = draw_frame(r, g, b, draws, draw_count);
    if (status) return status;
    return frame_result(device->PresentEx(nullptr, nullptr, nullptr, nullptr, 0), "PresentEx");
} TR_CATCH

TR_API tr_capture(int w, int h, const int* draws, int draw_count,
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
    if (SUCCEEDED(hr)) hr = device->SetViewport(&viewport);
    status = frame_result(hr, "Set capture render target/depth/viewport");
    if (!status) status = draw_frame(r, g, b, draws, draw_count);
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

TR_API tr_last_error(char* buf, int len) try {
    if (!buf || len < 1) return INVALID_ARGUMENT;
    copy_text(buf, len, last_error); return 0;
} TR_CATCH

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_DETACH && reserved) process_exiting = true;
    return TRUE;
}
