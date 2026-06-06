#include "ParticleSystem_3.hpp"
#include <random>
#include <cmath>
#include <memory>
#include <iostream>

namespace cudatr
{
    // =========================================================================
    //  Initialise particles in Keplerian circular orbits around the black hole
    // =========================================================================
    void ParticleSystem::generate_accretion_disk(uint32_t count)
    {
        sim_params.active_particles = static_cast<int>(count);
        sim_params.total_particles  = static_cast<int>(count);

        std::random_device               rd;
        std::mt19937                     gen(rd());
        std::uniform_real_distribution<float> theta_dist(0.0f, 6.28318530f);
        // Power-law-ish distribution: more particles near inner edge (denser inner disk)
        std::uniform_real_distribution<float> u_dist(0.0f, 1.0f);
        std::normal_distribution<float>       y_dist(0.0f, sim_params.disk_thickness * 0.35f);
        std::normal_distribution<float>       noise(0.0f, 0.003f);

        const float r_inner = sim_params.inner_disk_radius;
        const float r_outer = sim_params.outer_disk_radius;
        const float GM      = sim_params.bh_mass;

        auto particles = std::vector<Particle>{};
        particles.reserve(count);

        for (uint32_t i = 0; i < count; ++i)
        {
            const float theta = theta_dist(gen);

            // Sqrt distribution concentrates particles toward inner disk (like a real accretion disk)
            const float u    = u_dist(gen);
            const float r    = r_inner + (r_outer - r_inner) * (u * u);  // denser inner region
            const float y    = y_dist(gen);

            Particle p;
            p.position = { r * cosf(theta), y, r * sinf(theta) };
            p.age      = 1.0f;

            // Keplerian circular orbit:  v = sqrt(G*M / r)
            const float v_orb = sqrtf(GM / r);
            p.velocity = glm::vec3(
                -v_orb * sinf(theta) + noise(gen),
                 noise(gen) * 0.05f,
                 v_orb * cosf(theta) + noise(gen)
            );

            // Initial colour will be overwritten by GPU kernel on the first update
            p.color = { 0.1f, 0.35f, 1.0f };

            particles.push_back(p);
        }

        part_updater->init_particles(particles);

        // Build initial GL VBO data
        auto positions = std::vector<nitros::utils::vec3f>{};
        auto colors    = std::vector<nitros::utils::vec3f>{};
        positions.reserve(count);
        colors.reserve(count);
        for (const auto& p : particles) {
            positions.push_back(p.position);
            colors.push_back(p.color);
        }

        update_gl_buffers(positions, colors);
        std::cout << "Accretion disk generated: " << count << " particles\n";
    }

    // =========================================================================
    //  Internal: allocate / register GL VBOs with CUDA
    // =========================================================================
    void ParticleSystem::update_gl_buffers(const std::vector<nitros::utils::vec3f>& positions,
                                            const std::vector<nitros::utils::vec3f>& colors)
    {
        auto buf_pos = std::make_shared<nitros::glcore::Buffer>();
        buf_pos->write_data(positions);
        vert_array->buffers[0] = buf_pos;

        auto buf_col = std::make_shared<nitros::glcore::Buffer>();
        buf_col->write_data(colors);
        vert_array->buffers[1] = buf_col;

        vert_array->bind();

        if (cuda_vbo_1) { cudaGraphicsUnregisterResource(cuda_vbo_1); cuda_vbo_1 = nullptr; }
        if (cuda_vbo_2) { cudaGraphicsUnregisterResource(cuda_vbo_2); cuda_vbo_2 = nullptr; }

        CUDA_CHECK( cudaGraphicsGLRegisterBuffer(&cuda_vbo_1, buf_pos->get_id(), cudaGraphicsRegisterFlagsWriteDiscard) );
        CUDA_CHECK( cudaGraphicsGLRegisterBuffer(&cuda_vbo_2, buf_col->get_id(), cudaGraphicsRegisterFlagsWriteDiscard) );
    }

    // =========================================================================
    //  GPU update: map VBOs → run kernel → unmap
    // =========================================================================
    void ParticleSystem::update_gpu(float dt)
    {
        CUDA_CHECK( cudaGraphicsMapResources(1, &cuda_vbo_1, 0) );
        CUDA_CHECK( cudaGraphicsMapResources(1, &cuda_vbo_2, 0) );

        void*  pos_ptr;  size_t pos_size;
        CUDA_CHECK( cudaGraphicsResourceGetMappedPointer(&pos_ptr, &pos_size, cuda_vbo_1) );

        void*  col_ptr;  size_t col_size;
        CUDA_CHECK( cudaGraphicsResourceGetMappedPointer(&col_ptr, &col_size, cuda_vbo_2) );

        assert(pos_size == part_updater->size() * sizeof(nitros::utils::vec3f));

        auto out = OutResult{
            .out_positions = std::span<nitros::utils::vec3f>{
                static_cast<nitros::utils::vec3f*>(pos_ptr),
                pos_size / sizeof(nitros::utils::vec3f)
            },
            .out_colors = std::span<nitros::utils::vec3f>{
                static_cast<nitros::utils::vec3f*>(col_ptr),
                col_size / sizeof(nitros::utils::vec3f)
            },
        };

        part_updater->update(std::move(out), sim_params, dt);

        CUDA_CHECK( cudaGraphicsUnmapResources(1, &cuda_vbo_1, 0) );
        CUDA_CHECK( cudaGraphicsUnmapResources(1, &cuda_vbo_2, 0) );
    }

    // =========================================================================
    //  CPU update (fallback path)
    // =========================================================================
    void ParticleSystem::update_cpu(float dt)
    {
        auto positions = std::vector<nitros::utils::vec3f>(part_updater->size());
        auto colors    = std::vector<nitros::utils::vec3f>(part_updater->size());

        auto out = OutResult{ .out_positions = positions, .out_colors = colors };
        part_updater->update(std::move(out), sim_params, dt);

        vert_array->buffers[0]->write_data(positions);
        vert_array->buffers[1]->write_data(colors);
        vert_array->bind();
    }

    // =========================================================================
    //  Main update loop  (called once per frame)
    // =========================================================================
    void ParticleSystem::update()
    {
        if (paused) return;

        // 2 sub-steps per frame — sufficient for smooth gravity integration
        constexpr int kSubsteps = 2;
        for (int s = 0; s < kSubsteps; ++s)
        {
            if (gpu_update_) update_gpu(sim_params.dt);
            else             update_cpu(sim_params.dt);
        }
    }

    // =========================================================================
    //  Controls
    // =========================================================================
    void ParticleSystem::reset_particles()
    {
        generate_accretion_disk(static_cast<uint32_t>(sim_params.total_particles));
        sim_params.gravity_scale = 1.0f;
    }

    void ParticleSystem::change_gravity(float delta)
    {
        sim_params.gravity_scale = std::clamp(sim_params.gravity_scale + delta, 0.1f, 10.0f);
    }

    void ParticleSystem::change_particle_count(int delta)
    {
        const int max_n = static_cast<int>(part_updater->size());
        sim_params.active_particles = std::clamp(sim_params.active_particles + delta, 1000, max_n);
    }

    // =========================================================================
    //  Utility
    // =========================================================================
    auto ParticleSystem::get_positions() const -> std::vector<nitros::utils::vec3f>
    {
        return {};  // GPU-only path — positions live in the mapped VBO
    }

    auto ParticleSystem::get_random(float min, float max) -> float
    {
        static std::random_device rd;
        static std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(min, max);
        return dis(gen);
    }

} // namespace cudatr
