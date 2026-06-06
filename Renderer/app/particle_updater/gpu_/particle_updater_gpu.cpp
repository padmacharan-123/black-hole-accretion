#include "./particle_updater_gpu.hpp"

// Forward-declare the CUDA kernel launcher (defined in particle_kernel.cu)
extern "C" void launch_bh_update_particles(
    cudatr::Particle*         particles,
    nitros::utils::vec3f*     out_positions,
    nitros::utils::vec3f*     out_colors,
    std::uint64_t             total_count,
    cudatr::SimulationParams  params,
    float                     dt,
    unsigned int              frame_seed
);

namespace cudatr
{
    ParticleUpdaterGPU::ParticleUpdaterGPU()
        : IParticleUpdater{}
        , _particles{ create_gpu_mem_wrap<Particle>(0) }
        , _frame_count{ 0 }
    {}

    ParticleUpdaterGPU::~ParticleUpdaterGPU() = default;

    void ParticleUpdaterGPU::init_particles(std::span<Particle> particles)
    {
        _particles->copy_from_host_to_device(particles);
        _frame_count = 0;
    }

    auto ParticleUpdaterGPU::size() const -> std::size_t
    {
        return _particles->count();
    }

    void ParticleUpdaterGPU::update(OutResult out, const cudatr::SimulationParams& params, float dt)
    {
        const std::uint64_t count = _particles->count();
        if (count == 0) return;

        ++_frame_count;

        launch_bh_update_particles(
            _particles->gpu_ptr(),
            out.out_positions.data(),
            out.out_colors.data(),
            count,
            params,
            dt,
            _frame_count
        );
    }

} // namespace cudatr
