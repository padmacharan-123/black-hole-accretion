#ifndef NITROS_PARTICLE_UPDATER_HPP
#define NITROS_PARTICLE_UPDATER_HPP

#include "./particle_data.hpp"
#include <span>

namespace cudatr
{
    // Output buffers written by the GPU kernel each frame (mapped directly into OpenGL VBOs)
    struct OutResult
    {
        std::span<nitros::utils::vec3f>  out_positions;
        std::span<nitros::utils::vec3f>  out_colors;
    };

    class IParticleUpdater
    {
        public:
        IParticleUpdater()          = default;
        virtual ~IParticleUpdater() = default;

        virtual void init_particles(std::span<Particle>  particles)                                    = 0;
        virtual auto size()  const -> std::size_t                                                       = 0;
        virtual void update(OutResult  out, const cudatr::SimulationParams  &params, float dt)          = 0;
    };
} // namespace cudatr

#endif