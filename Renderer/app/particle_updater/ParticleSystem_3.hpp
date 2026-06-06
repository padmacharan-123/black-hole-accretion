#ifndef NITROS_PARTICLE_SYSTEM_HPP
#define NITROS_PARTICLE_SYSTEM_HPP

#include "./particle_data.hpp"
#include "./cpu_/particle_updater_cpu.hpp"
#include "./gpu_/particle_updater_gpu.hpp"
#include "host_src/dev_memory.hpp"
#include "glcore/vertexarray.hpp"
#include "utilities/data/vecs.hpp"
#include <glm/glm.hpp>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>
#include <algorithm>
#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif
#include <cuda_gl_interop.h>

namespace cudatr
{
    inline auto create_particle_updater(bool gpu_sim) -> std::unique_ptr<IParticleUpdater>
    {
        if (gpu_sim) return std::make_unique<ParticleUpdaterGPU>();
        else         return std::make_unique<ParticleUpdaterCPU>();
    }

    class ParticleSystem
    {
    public:
        ParticleSystem(nitros::glcore::VertexArray* vertex_array, bool gpu_sim = true)
            : vert_array   { vertex_array }
            , gpu_update_  { gpu_sim }
            , part_updater { create_particle_updater(gpu_sim) }
            , cuda_vbo_1   {}
            , cuda_vbo_2   {}
        {}

        // Initialise accretion disk with Keplerian circular orbits
        void generate_accretion_disk(uint32_t count);

        void update();
        void update_gpu(float dt);
        void update_cpu(float dt);

        [[nodiscard]] auto get_positions() const -> std::vector<nitros::utils::vec3f>;
        [[nodiscard]] auto size()          const -> size_t { return part_updater->size(); }

        // Simulation controls
        void set_pause(bool p)      { paused = p; }
        bool is_paused()      const { return paused; }
        void set_render_mode(int m) { sim_params.render_mode = m; }
        int  get_render_mode()const { return sim_params.render_mode; }
        void change_gravity(float delta);
        void change_particle_count(int delta);
        void reset_particles();

        SimulationParams& get_sim_params() { return sim_params; }

    private:
        void update_gl_buffers(const std::vector<nitros::utils::vec3f>& pos,
                               const std::vector<nitros::utils::vec3f>& col);

        nitros::glcore::VertexArray*      vert_array;
        bool                              gpu_update_;
        std::unique_ptr<IParticleUpdater> part_updater;
        cudaGraphicsResource_t            cuda_vbo_1;
        cudaGraphicsResource_t            cuda_vbo_2;
        bool                              paused = false;

        SimulationParams sim_params =
        {
            .dt                    = 0.008f,
            .damping               = 1.0f,
            .boundary              = 4.5f,

            // Black hole gravity (G*M in simulation units)
            .bh_mass               = 0.5f,
            .event_horizon_radius  = 0.10f,
            .softening             = 0.03f,
            .disk_thickness        = 0.15f,
            .angular_damping       = 0.9999f,   // very slow spiral-in
            .gravity_scale         = 1.0f,

            // Disk radii
            .inner_disk_radius     = 0.15f,
            .outer_disk_radius     = 2.5f,
            .disk_stiffness        = 1.5f,

            .particle_size         = 4.0f,

            .render_mode           = 0,
            .active_particles      = 500000,
            .total_particles       = 500000
        };

        static auto get_random(float min, float max) -> float;
    };

} // namespace cudatr

#endif // NITROS_PARTICLE_SYSTEM_HPP
