#pragma once
#include "./window_wrapper.hpp"
#include "./transforms/transform.hpp"
#include "glcore/vertexarray.hpp"
#include "glcore/shader.h"

namespace cudatr { class ParticleSystem; }

class ParticleRenderer
{
    public:
    struct Vert_Arr
    {
        std::unique_ptr<nitros::glcore::VertexArray> vert_array;
    };

    ParticleRenderer(Window& window_);
    ~ParticleRenderer() = default;

    auto insert_vertex_meshes(Vert_Arr&& vao) -> std::size_t;
    auto get_vert_arr(std::uint32_t index_) -> Vert_Arr*
    {
        return &_vert_arrays.at(index_);
    }

    void render();
    void render(cudatr::ParticleSystem* particle_system);
    auto is_key_pressed(int glfw_key) -> bool;
    auto shader() -> nitros::glcore::Shader& { return *_shader; }

    private:
    Window&                                     _window;
    std::vector<Vert_Arr>                       _vert_arrays;
    nitros::SRT                                 _srt;
    std::unique_ptr<nitros::glcore::Shader>     _shader;  // kept for potential debug

    // ── Glow + Bloom pipeline ────────────────────────────────────────────────
    // Main full-res HDR FBO (scene rendered here first)
    unsigned int main_fbo       = 0;
    unsigned int main_color_tex = 0;
    unsigned int main_depth_rbo = 0;

    // Bloom half-res FBO pair (ping-pong Gaussian blur)
    unsigned int bloom_fbo  = 0;
    unsigned int bloom_tex  = 0;
    unsigned int blur_fbo   = 0;
    unsigned int blur_tex   = 0;

    // Shaders
    std::unique_ptr<nitros::glcore::Shader> bh_particle_shader;    // glow point-sprite
    std::unique_ptr<nitros::glcore::Shader> bh_sphere_shader;      // dark BH sphere + rim
    std::unique_ptr<nitros::glcore::Shader> bh_bloom_blur_shader;  // separable Gaussian
    std::unique_ptr<nitros::glcore::Shader> bh_composite_shader;   // HDR + bloom → LDR

    unsigned int current_width  = 0;
    unsigned int current_height = 0;

    void init_glow_resources(unsigned int width, unsigned int height);
    void free_glow_resources();
};