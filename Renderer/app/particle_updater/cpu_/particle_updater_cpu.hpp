#pragma once

#include "../particle_data.hpp"
#include "../particle_updater.hpp"
#include <span>
#include <random>
#include <cmath>
#include <algorithm>
#include <cassert>

namespace cudatr
{
    // CPU fallback — used when gpu_sim = false.
    // Implements simple Newtonian gravity (no SPH, matching the GPU kernel logic).
    class ParticleUpdaterCPU final : public IParticleUpdater
    {
        private:
        std::vector<Particle> _particles;

        public:
        ParticleUpdaterCPU()
            : IParticleUpdater{}
            , _particles{}
        {}
        ~ParticleUpdaterCPU() {}

        void init_particles(std::span<Particle> particles) final
        {
            _particles.resize(particles.size());
            std::copy(particles.begin(), particles.end(), _particles.begin());
        }

        auto size() const -> std::size_t final
        {
            return _particles.size();
        }

        void update(OutResult out, const cudatr::SimulationParams& params, float dt) final
        {
            assert(out.out_positions.size() >= _particles.size());

            auto cur_pos = out.out_positions.begin();
            auto cur_col = out.out_colors.begin();

            for (auto& p : _particles)
            {
                const float px = p.position[0], py = p.position[1], pz = p.position[2];
                const float r2    = px*px + py*py + pz*pz;
                const float soft2 = params.softening * params.softening;
                const float rs2   = r2 + soft2;
                const float rs    = sqrtf(rs2);
                const float rs3   = rs2 * rs;
                const float grav  = params.bh_mass * params.gravity_scale / rs3;

                p.velocity.x += -grav * px * dt;
                p.velocity.y += (-grav * py - params.disk_stiffness * py) * dt;
                p.velocity.z += -grav * pz * dt;

                p.velocity.x *= params.angular_damping;
                p.velocity.y *= params.angular_damping;
                p.velocity.z *= params.angular_damping;

                p.position[0] += p.velocity.x * dt;
                p.position[1] += p.velocity.y * dt;
                p.position[2] += p.velocity.z * dt;

                const float r = sqrtf(r2);
                if (r < params.event_horizon_radius || r > params.boundary)
                {
                    // Simple respawn on +X axis at mid-disk radius
                    const float r_new = (params.inner_disk_radius + params.outer_disk_radius) * 0.5f;
                    p.position = { r_new, 0.0f, 0.0f };
                    const float v = sqrtf(params.bh_mass / r_new);
                    p.velocity  = glm::vec3(0.0f, 0.0f, v);
                    p.age       = 0.0f;
                }

                p.age     = std::min(p.age + dt * 2.0f, 1.0f);
                p.color   = { 0.1f * p.age, 0.45f * p.age, 1.0f * p.age };

                *cur_pos++ = p.position;
                *cur_col++ = p.color;
            }
        }
    };

} // namespace cudatr
