// =============================================================================
//  particle_renderer.cpp  —  Black Hole Accretion Disk  (OpenGL Renderer)
//
//  3-pass pipeline:
//    PASS 1  — Render scene to HDR FBO
//                 • Black hole sphere  (dark + orange-blue rim lighting)
//                 • Particles          (additive glow point-sprites)
//    PASS 2  — Separable 2-pass Gaussian bloom at ½ resolution
//    PASS 3  — Composite: main HDR  +  bloom  → Reinhard tone-map → screen
// =============================================================================

#include <glad/glad.h>
#include <array>
#include "./particle_renderer.hpp"
#include "./shader_header.hpp"
#include "glcore/framebuffer.hpp"
#include "glcore/rasterizer.hpp"
#include "glcore/context.hpp"
#include "../particle_updater/ParticleSystem_3.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

// ─────────────────────────────────────────────────────────────────────────────
//  Geometry helper — unit sphere
// ─────────────────────────────────────────────────────────────────────────────
static void create_unit_sphere(int slices, int stacks,
                               std::vector<nitros::utils::vec3f>&              verts,
                               std::vector<nitros::utils::vec3f>&              norms,
                               std::vector<std::array<unsigned int, 3>>&       inds)
{
    const float pi = 3.14159265f;
    for (int i = 0; i <= stacks; ++i) {
        float phi = pi * float(i) / float(stacks);
        for (int j = 0; j <= slices; ++j) {
            float theta = 2.0f * pi * float(j) / float(slices);
            float x = cosf(theta) * sinf(phi);
            float y = cosf(phi);
            float z = sinf(theta) * sinf(phi);
            verts.push_back({x, y, z});
            norms.push_back({x, y, z});
        }
    }
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            unsigned int a = i * (slices + 1) + j;
            unsigned int b = a + 1;
            unsigned int c = (i + 1) * (slices + 1) + j;
            unsigned int d = c + 1;
            inds.push_back({a, c, b});
            inds.push_back({b, c, d});
        }
    }
}

static std::unique_ptr<nitros::glcore::VertexArray> g_sphere_vao;

// ─────────────────────────────────────────────────────────────────────────────
//  Fullscreen quad helper
// ─────────────────────────────────────────────────────────────────────────────
static void draw_fullscreen_quad()
{
    static unsigned int qVAO = 0, qVBO = 0;
    if (qVAO == 0) {
        float verts[] = {
            -1.f,  1.f, 0.f,  0.f, 1.f,
            -1.f, -1.f, 0.f,  0.f, 0.f,
             1.f,  1.f, 0.f,  1.f, 1.f,
             1.f, -1.f, 0.f,  1.f, 0.f,
        };
        glGenVertexArrays(1, &qVAO);
        glGenBuffers(1, &qVBO);
        glBindVertexArray(qVAO);
        glBindBuffer(GL_ARRAY_BUFFER, qVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));
    }
    glBindVertexArray(qVAO);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
}

// =============================================================================
//  GLSL Shader Sources
// =============================================================================

// ─── Particle Glow Point-Sprite ───────────────────────────────────────────────
static const std::string bh_particle_vert = R"GLSL(
layout (location = 0) in vec3 position;
layout (location = 1) in vec3 color;

uniform mat4  view;
uniform mat4  projection;
uniform mat4  model;
uniform float pointSize;
uniform float screenH;

out vec3  pColor;
out float pBrightness;

void main()
{
    pColor = color;

    vec4 viewPos  = view * model * vec4(position, 1.0);
    gl_Position   = projection * viewPos;

    // Camera distance for perspective-correct sizing
    float dist    = max(-viewPos.z, 0.05);

    // Brightness boost near black hole (particles closer to origin glow more)
    float r       = length(position.xz);                  // planar distance from BH
    float boost   = 1.0 + 2.5 * exp(-r * 2.0);
    pBrightness   = boost;

    // Point size: scales with screen height, falls off with camera distance
    gl_PointSize  = max(1.0, (pointSize * boost) / dist * screenH * 0.0045);
}
)GLSL";

static const std::string bh_particle_frag = R"GLSL(
in  vec3  pColor;
in  float pBrightness;
out vec4  FragColor;

void main()
{
    vec2  coord  = gl_PointCoord * 2.0 - 1.0;
    float r2     = dot(coord, coord);
    if (r2 > 1.0) discard;

    // Soft Gaussian core + tighter inner spike
    float outer  = exp(-r2 * 3.0);
    float inner  = exp(-r2 * 14.0) * 0.7;
    float glow   = outer + inner;

    // Allow HDR values so the bloom pass can pick them up
    FragColor = vec4(pColor * glow, glow);
}
)GLSL";

// ─── Black Hole Sphere ────────────────────────────────────────────────────────
static const std::string bh_sphere_vert = R"GLSL(
layout (location = 0) in vec3 position;
layout (location = 1) in vec3 normal;

uniform mat4 mvp;
uniform mat4 model;

out vec3 WorldNormal;
out vec3 WorldPos;

void main()
{
    WorldNormal = mat3(transpose(inverse(model))) * normal;
    WorldPos    = vec3(model * vec4(position, 1.0));
    gl_Position = mvp * vec4(position, 1.0);
}
)GLSL";

static const std::string bh_sphere_frag = R"GLSL(
in  vec3 WorldNormal;
in  vec3 WorldPos;
out vec4 FragColor;

uniform vec3 viewPos;

void main()
{
    vec3  N       = normalize(WorldNormal);
    vec3  V       = normalize(viewPos - WorldPos);
    float NdotV   = max(dot(N, V), 0.0);

    // Fresnel-ish rim — simulates photon sphere / accretion glow at the edge
    float rim     = pow(1.0 - NdotV, 3.5);
    float rim2    = pow(1.0 - NdotV, 6.0);  // tighter inner ring

    // Orange-blue gradient rim (accretion disk illumination)
    vec3 rimOrange = vec3(1.00, 0.52, 0.05);
    vec3 rimBlue   = vec3(0.25, 0.55, 1.00);
    vec3 rimColor  = mix(rimOrange, rimBlue, 0.3);

    vec3  color    = rimColor * rim * 0.85 + vec3(1.0, 0.9, 0.7) * rim2 * 0.4;
    color         += vec3(0.003, 0.003, 0.006);  // faint ambient so sphere is visible

    FragColor = vec4(color, 1.0);
}
)GLSL";

// ─── Separable Gaussian Bloom Blur ────────────────────────────────────────────
static const std::string bh_bloom_blur_vert = R"GLSL(
layout (location = 0) in vec3 position;
layout (location = 1) in vec2 texCoords;
out vec2 TexCoords;
void main() { TexCoords = texCoords; gl_Position = vec4(position, 1.0); }
)GLSL";

static const std::string bh_bloom_blur_frag = R"GLSL(
in  vec2 TexCoords;
out vec4 FragColor;

uniform sampler2D srcTex;
uniform vec2      blurDir;   // (1/w, 0)  or  (0, 1/h)

// 9-tap Gaussian weights  (sigma ≈ 2.5)
const float w[5] = float[](0.2270, 0.1946, 0.1216, 0.0540, 0.0162);

void main()
{
    vec3 result = texture(srcTex, TexCoords).rgb * w[0];
    for (int i = 1; i < 5; ++i) {
        float off = float(i) * 1.6;
        result   += texture(srcTex, TexCoords + blurDir * off).rgb * w[i];
        result   += texture(srcTex, TexCoords - blurDir * off).rgb * w[i];
    }
    FragColor = vec4(result, 1.0);
}
)GLSL";

// ─── Final Composite (HDR → LDR) ─────────────────────────────────────────────
static const std::string bh_composite_vert = R"GLSL(
layout (location = 0) in vec3 position;
layout (location = 1) in vec2 texCoords;
out vec2 TexCoords;
void main() { TexCoords = texCoords; gl_Position = vec4(position, 1.0); }
)GLSL";

static const std::string bh_composite_frag = R"GLSL(
in  vec2 TexCoords;
out vec4 FragColor;

uniform sampler2D mainTex;
uniform sampler2D bloomTex;
uniform float     bloomStrength;

void main()
{
    vec3 scene = texture(mainTex,  TexCoords).rgb;
    vec3 bloom = texture(bloomTex, TexCoords).rgb;

    // Additive bloom
    vec3 hdr = scene + bloom * bloomStrength;

    // Reinhard tone mapping — gracefully clamps HDR → [0,1]
    hdr = hdr / (hdr + vec3(1.0));

    // Gamma correction
    hdr = pow(max(hdr, vec3(0.0)), vec3(1.0 / 2.2));

    FragColor = vec4(hdr, 1.0);
}
)GLSL";

// ─── Simple fallback line/debug shader ───────────────────────────────────────
auto get_shader_code() -> std::pair<std::string, std::string>
{
    const auto v = R"( layout(location=0) in vec3 position;
                       layout(location=1) in vec3 color;
                       uniform mat4 mvp;
                       out vec3 VColor;
                       void main() { gl_Position = mvp * vec4(position,1.0); VColor = color; } )";
    const auto f = R"( in vec3 VColor; out vec4 color;
                       void main() { color = vec4(VColor, 1.0); } )";
    return {v, f};
}

// =============================================================================
//  ParticleRenderer  —  Constructor
// =============================================================================
ParticleRenderer::ParticleRenderer(Window& window_)
    : _window { window_ }
    , _vert_arrays { [&]() -> std::vector<Vert_Arr> {
        using namespace nitros;
        #if !defined(__EMSCRIPTEN__)
            glcore::load_context(glfwGetProcAddress);
        #endif
        return {};
    }() }
    , _srt { glm::vec3{1,1,1}, glm::vec3{0,0,0}, glm::vec3{0,0,0} }
    , _shader { [&]() {
        auto [v, f] = get_shader_code();
        return std::make_unique<nitros::glcore::Shader>(vert_header + v, frag_header + f);
    }() }
{
    using namespace nitros;

    auto&& raster = glcore::Rasterizer::get_instance();
    raster.set_cull_face(glcore::Rasterizer::cull::back);
    raster.set_polygonMode(glcore::Rasterizer::polygonMode::fill);
    raster.set_point_size(3);

    std::cout << glcore::get_renderer() << "\n";

    // Default camera: slightly above, looking at centre
    _window.camera.Position = { 0.0f, 1.8f, 5.5f };

    // ── Compile BH shaders ────────────────────────────────────────────────────
    bh_particle_shader   = std::make_unique<glcore::Shader>(vert_header + bh_particle_vert,   frag_header + bh_particle_frag);
    bh_sphere_shader     = std::make_unique<glcore::Shader>(vert_header + bh_sphere_vert,     frag_header + bh_sphere_frag);
    bh_bloom_blur_shader = std::make_unique<glcore::Shader>(vert_header + bh_bloom_blur_vert, frag_header + bh_bloom_blur_frag);
    bh_composite_shader  = std::make_unique<glcore::Shader>(vert_header + bh_composite_vert,  frag_header + bh_composite_frag);

    // ── Unit sphere VAO for the black hole ───────────────────────────────────
    std::vector<utils::vec3f>               sv, sn;
    std::vector<std::array<unsigned int,3>> si;
    create_unit_sphere(32, 16, sv, sn, si);

    g_sphere_vao = std::make_unique<glcore::VertexArray>();
    g_sphere_vao->buffers[0] = [&]{ auto b = std::make_shared<glcore::Buffer>(); b->write_data(sv); return b; }();
    g_sphere_vao->buffers[1] = [&]{ auto b = std::make_shared<glcore::Buffer>(); b->write_data(sn); return b; }();
    g_sphere_vao->index      = [&]{ auto b = std::make_shared<glcore::Buffer>(); b->write_data(si); return b; }();
    g_sphere_vao->bind();
    g_sphere_vao->set_draw_mode(glcore::VertexArray::draw_mode::triangles);
}

// =============================================================================
//  insert_vertex_meshes / is_key_pressed
// =============================================================================
auto ParticleRenderer::insert_vertex_meshes(Vert_Arr&& vao) -> std::size_t
{
    _vert_arrays.push_back(std::move(vao));
    return _vert_arrays.size() - 1;
}

auto ParticleRenderer::is_key_pressed(int glfw_key) -> bool
{
    return glfwGetKey(_window.window, glfw_key) == GLFW_PRESS;
}

// =============================================================================
//  Framebuffer management
// =============================================================================
void ParticleRenderer::init_glow_resources(unsigned int width, unsigned int height)
{
    free_glow_resources();
    current_width  = width;
    current_height = height;

    const int bw = static_cast<int>(width)  / 2;
    const int bh = static_cast<int>(height) / 2;

    auto make_rgba16f_tex = [](int w, int h) {
        unsigned int tex;
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return tex;
    };

    // ── Main full-res FBO ─────────────────────────────────────────────────────
    glGenFramebuffers(1, &main_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, main_fbo);

    main_color_tex = make_rgba16f_tex(width, height);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, main_color_tex, 0);

    glGenRenderbuffers(1, &main_depth_rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, main_depth_rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, main_depth_rbo);

    // ── Bloom horizontal FBO (half-res) ───────────────────────────────────────
    glGenFramebuffers(1, &bloom_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, bloom_fbo);
    bloom_tex = make_rgba16f_tex(bw, bh);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bloom_tex, 0);

    // ── Bloom vertical FBO (half-res, final bloom result) ────────────────────
    glGenFramebuffers(1, &blur_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, blur_fbo);
    blur_tex = make_rgba16f_tex(bw, bh);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, blur_tex, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void ParticleRenderer::free_glow_resources()
{
    auto del_fbo = [](unsigned int& id){ if(id){ glDeleteFramebuffers(1,&id);   id=0; } };
    auto del_tex = [](unsigned int& id){ if(id){ glDeleteTextures(1,&id);       id=0; } };
    auto del_rbo = [](unsigned int& id){ if(id){ glDeleteRenderbuffers(1,&id);  id=0; } };

    del_fbo(main_fbo);   del_tex(main_color_tex); del_rbo(main_depth_rbo);
    del_fbo(bloom_fbo);  del_tex(bloom_tex);
    del_fbo(blur_fbo);   del_tex(blur_tex);
}

// =============================================================================
//  Render entry-points
// =============================================================================
void ParticleRenderer::render()
{
    render(nullptr);
}

void ParticleRenderer::render(cudatr::ParticleSystem* particle_system)
{
    using namespace nitros;

    auto [width, height] = _window.window_dim();
    if (current_width != width || current_height != height) {
        init_glow_resources(width, height);
    }

    cudatr::SimulationParams params{};
    if (particle_system) params = particle_system->get_sim_params();

    auto&&       cam        = _window.camera;
    const auto   view       = cam.GetViewMatrix();
    const float  fovy       = glm::radians(cam.Zoom);
    const auto   proj       = perspective_projection_matrix(fovy,
                                  static_cast<float>(width),
                                  static_cast<float>(height),
                                  0.05f, 200.0f);
    const auto   model      = glm::mat4(1.0f);  // disk rotates via physics, not model matrix

    // =========================================================================
    //  PASS 1 — Render scene to HDR FBO
    // =========================================================================
    glBindFramebuffer(GL_FRAMEBUFFER, main_fbo);
    glViewport(0, 0, (int)width, (int)height);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);

    // ── Black Hole Sphere ────────────────────────────────────────────────────
    const float bh_r       = params.event_horizon_radius > 0.001f
                             ? params.event_horizon_radius : 0.10f;
    const float bh_visual  = bh_r * 2.0f;   // visual slightly larger than physics radius
    glm::mat4   bh_model   = glm::scale(glm::mat4(1.0f), glm::vec3(bh_visual));
    glm::mat4   bh_mvp     = proj * view * bh_model;

    bh_sphere_shader->use();
    glUniformMatrix4fv(glGetUniformLocation(bh_sphere_shader->get_program(), "mvp"),   1, GL_FALSE, glm::value_ptr(bh_mvp));
    glUniformMatrix4fv(glGetUniformLocation(bh_sphere_shader->get_program(), "model"), 1, GL_FALSE, glm::value_ptr(bh_model));
    glUniform3fv      (glGetUniformLocation(bh_sphere_shader->get_program(), "viewPos"), 1, glm::value_ptr(cam.Position));

    if (g_sphere_vao) {
        g_sphere_vao->bind();
        constexpr int kSphereInds = 32 * 16 * 6;   // slices * stacks * 6
        glDrawElements(GL_TRIANGLES, kSphereInds, GL_UNSIGNED_INT, 0);
    }

    // ── Particles — additive glow blending ───────────────────────────────────
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);            // pure additive
    glEnable(GL_PROGRAM_POINT_SIZE);

    bh_particle_shader->use();
    glUniformMatrix4fv(glGetUniformLocation(bh_particle_shader->get_program(), "view"),       1, GL_FALSE, glm::value_ptr(view));
    glUniformMatrix4fv(glGetUniformLocation(bh_particle_shader->get_program(), "projection"), 1, GL_FALSE, glm::value_ptr(proj));
    glUniformMatrix4fv(glGetUniformLocation(bh_particle_shader->get_program(), "model"),      1, GL_FALSE, glm::value_ptr(model));
    glUniform1f(glGetUniformLocation(bh_particle_shader->get_program(), "pointSize"), params.particle_size);
    glUniform1f(glGetUniformLocation(bh_particle_shader->get_program(), "screenH"),   static_cast<float>(height));

    if (!_vert_arrays.empty()) {
        _vert_arrays[0].vert_array->draw();   // mesh 0 = particles
    }

    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glDisable(GL_PROGRAM_POINT_SIZE);

    // =========================================================================
    //  PASS 2 — Separable Gaussian bloom (½ resolution)
    // =========================================================================
    const int bw = (int)width  / 2;
    const int bh = (int)height / 2;
    glDisable(GL_DEPTH_TEST);

    bh_bloom_blur_shader->use();
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(glGetUniformLocation(bh_bloom_blur_shader->get_program(), "srcTex"), 0);

    // Horizontal: main_color_tex → bloom_fbo
    glBindFramebuffer(GL_FRAMEBUFFER, bloom_fbo);
    glViewport(0, 0, bw, bh);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindTexture(GL_TEXTURE_2D, main_color_tex);
    glUniform2f(glGetUniformLocation(bh_bloom_blur_shader->get_program(), "blurDir"),
                1.0f / static_cast<float>(bw), 0.0f);
    draw_fullscreen_quad();

    // Vertical: bloom_tex → blur_fbo  (= final bloom)
    glBindFramebuffer(GL_FRAMEBUFFER, blur_fbo);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindTexture(GL_TEXTURE_2D, bloom_tex);
    glUniform2f(glGetUniformLocation(bh_bloom_blur_shader->get_program(), "blurDir"),
                0.0f, 1.0f / static_cast<float>(bh));
    draw_fullscreen_quad();

    // =========================================================================
    //  PASS 3 — Composite main + bloom → Reinhard tone-map → screen
    // =========================================================================
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, (int)width, (int)height);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    bh_composite_shader->use();
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, main_color_tex);
    glUniform1i(glGetUniformLocation(bh_composite_shader->get_program(), "mainTex"),  0);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, blur_tex);
    glUniform1i(glGetUniformLocation(bh_composite_shader->get_program(), "bloomTex"), 1);

    glUniform1f(glGetUniformLocation(bh_composite_shader->get_program(), "bloomStrength"), 0.55f);

    draw_fullscreen_quad();
}