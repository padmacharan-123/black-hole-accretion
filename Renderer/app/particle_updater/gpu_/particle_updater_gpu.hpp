#pragma once

#include "../particle_data.hpp"
#include "../particle_updater.hpp"
#include "host_src/dev_memory.hpp"
#include <span>

namespace cudatr
{
    class ParticleUpdaterGPU final : public IParticleUpdater
    {
        private:
        GpuMemWrap_t<Particle>  _particles;
        unsigned int            _frame_count = 0;   // feeds per-frame seed to the kernel

        public:
        ParticleUpdaterGPU();
        ~ParticleUpdaterGPU();

        void init_particles(std::span<Particle>  particles)                                final;
        auto size()  const  -> std::size_t                                                 final;
        void update(OutResult  out, const cudatr::SimulationParams  &params, float dt)    final;
    };
} // namespace cudatr
