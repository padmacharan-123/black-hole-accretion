// =============================================================================
//  rotating_cube.cpp  —  Black Hole Accretion Disk  (Application Entry Point)
//
//  Controls:
//    Left Mouse Drag      — Orbit camera
//    Right Mouse Drag     — Pan camera
//    Scroll Wheel         — Zoom in / out
//    Space / P            — Pause / Resume simulation
//    R / Backspace        — Reset simulation
//    G / Up Arrow         — Increase gravity
//    H / Down Arrow       — Decrease gravity
//    = or + / Page Up     — Increase visible particle count
//    - / Page Down        — Decrease visible particle count
// =============================================================================

#include "renderer/window_wrapper.hpp"
#include "renderer/particle_renderer.hpp"

#include "utilities/rand/rand.hpp"
#include "utilities/data/vecs.hpp"
#include <glm/glm.hpp>

#include "renderer/objs/creator.hpp"
#include "renderer/transforms/transform.hpp"

#include <iostream>
#include <thread>
#include <cstdint>
#include <random>
#include <memory>

#include "particle_updater/ParticleSystem_3.hpp"

static float scroll_offset = 0.0f;
static void scroll_callback(GLFWwindow*, double, double yoffset)
{
    scroll_offset += static_cast<float>(yoffset);
}

int main(int /*argc*/, char const* /*argv*/[])
{
    auto window = Window{1280, 720};

    using namespace nitros;
    using namespace std::string_literals;

    CUDA_CHECK( cudaSetDevice(0) );
    auto particle_renderer = ParticleRenderer{window};

    glfwSetScrollCallback(window.window, scroll_callback);

    // ── Accretion Disk Particle System ───────────────────────────────────────
    auto vao_particles  = std::make_unique<glcore::VertexArray>();
    auto particle_system = cudatr::ParticleSystem{vao_particles.get(), true /* GPU */};

    particle_system.generate_accretion_disk(500'000);
    vao_particles->bind();
    vao_particles->set_draw_mode(glcore::VertexArray::draw_mode::points);

    particle_renderer.insert_vertex_meshes(
        ParticleRenderer::Vert_Arr{ .vert_array = std::move(vao_particles) }
    );

    // ── Camera state ─────────────────────────────────────────────────────────
    float     camera_yaw    =  0.3f;
    float     camera_pitch  =  0.35f;
    float     camera_radius =  5.5f;
    glm::vec3 camera_target =  glm::vec3(0.0f, 0.0f, 0.0f);

    double last_mx = 0.0, last_my = 0.0;
    glfwGetCursorPos(window.window, &last_mx, &last_my);

    bool p_was_pressed = false;
    bool r_was_pressed = false;

    auto t1 = std::chrono::steady_clock::now();

    // ── Main loop ─────────────────────────────────────────────────────────────
    window.run([&]()
    {
        // ─── 1. Camera input ────────────────────────────────────────────────
        double mx = 0.0, my = 0.0;
        glfwGetCursorPos(window.window, &mx, &my);
        const double dx = mx - last_mx;
        const double dy = my - last_my;
        last_mx = mx;  last_my = my;

        // Orbit (left mouse)
        if (glfwGetMouseButton(window.window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
            camera_yaw   += static_cast<float>(dx) * 0.005f;
            camera_pitch -= static_cast<float>(dy) * 0.005f;
            camera_pitch  = glm::clamp(camera_pitch, -1.45f, 1.45f);
        }

        // Pan (right mouse)
        if (glfwGetMouseButton(window.window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
            glm::vec3 front = glm::normalize(camera_target - window.camera.Position);
            glm::vec3 right = glm::normalize(glm::cross(front, glm::vec3(0,1,0)));
            glm::vec3 up    = glm::normalize(glm::cross(right, front));
            camera_target  -= right * static_cast<float>(dx) * 0.005f;
            camera_target  += up    * static_cast<float>(dy) * 0.005f;
        }

        // Zoom (scroll)
        camera_radius -= scroll_offset * 0.30f;
        scroll_offset  = 0.0f;
        camera_radius  = glm::clamp(camera_radius, 0.5f, 25.0f);

        // Recompute camera position
        window.camera.Position.x = camera_target.x + camera_radius * cosf(camera_pitch) * sinf(camera_yaw);
        window.camera.Position.y = camera_target.y + camera_radius * sinf(camera_pitch);
        window.camera.Position.z = camera_target.z + camera_radius * cosf(camera_pitch) * cosf(camera_yaw);
        window.camera.Front = glm::normalize(camera_target - window.camera.Position);

        // ─── 2. Keyboard controls ────────────────────────────────────────────

        // Pause / Resume — debounced
        const bool p_pressed = (glfwGetKey(window.window, GLFW_KEY_P)     == GLFW_PRESS ||
                                 glfwGetKey(window.window, GLFW_KEY_SPACE) == GLFW_PRESS);
        if (p_pressed && !p_was_pressed)
            particle_system.set_pause(!particle_system.is_paused());
        p_was_pressed = p_pressed;

        // Reset — debounced
        const bool r_pressed = (glfwGetKey(window.window, GLFW_KEY_R)         == GLFW_PRESS ||
                                 glfwGetKey(window.window, GLFW_KEY_BACKSPACE) == GLFW_PRESS);
        if (r_pressed && !r_was_pressed)
            particle_system.reset_particles();
        r_was_pressed = r_pressed;

        // Increase gravity: G or Up Arrow (held, fires every frame)
        if (glfwGetKey(window.window, GLFW_KEY_G)  == GLFW_PRESS ||
            glfwGetKey(window.window, GLFW_KEY_UP) == GLFW_PRESS)
            particle_system.change_gravity(+0.004f);

        // Decrease gravity: H or Down Arrow
        if (glfwGetKey(window.window, GLFW_KEY_H)    == GLFW_PRESS ||
            glfwGetKey(window.window, GLFW_KEY_DOWN) == GLFW_PRESS)
            particle_system.change_gravity(-0.004f);

        // Increase particle count: = / + / Page Up
        if (glfwGetKey(window.window, GLFW_KEY_EQUAL)        == GLFW_PRESS ||
            glfwGetKey(window.window, GLFW_KEY_KP_ADD)       == GLFW_PRESS ||
            glfwGetKey(window.window, GLFW_KEY_PAGE_UP)      == GLFW_PRESS)
            particle_system.change_particle_count(+5000);

        // Decrease particle count: - / Page Down
        if (glfwGetKey(window.window, GLFW_KEY_MINUS)         == GLFW_PRESS ||
            glfwGetKey(window.window, GLFW_KEY_KP_SUBTRACT)  == GLFW_PRESS ||
            glfwGetKey(window.window, GLFW_KEY_PAGE_DOWN)     == GLFW_PRESS)
            particle_system.change_particle_count(-5000);

        // ─── 3. Render + Physics update ─────────────────────────────────────
        particle_system.set_render_mode(0);        // always glow mode
        particle_renderer.render(&particle_system);
        particle_system.update();

        // Cap to ~60 fps
        using namespace std::chrono_literals;
        std::this_thread::sleep_until(t1 + 16ms);
        t1 = std::chrono::steady_clock::now();
    });

    return 0;
}