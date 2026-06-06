// =============================================================================
//  particle_kernel.cu  —  Black Hole Accretion Disk  (CUDA Physics Kernel)
//
//  Replaces the SPH water kernels with a single, embarrassingly-parallel
//  Newtonian gravity kernel.  No neighbour search, no grid hashing, no SPH
//  buffers — just one thread per particle doing:
//      1.  Gravitational acceleration toward origin (black hole)
//      2.  Vertical disk-restoring force
//      3.  Leapfrog velocity integration
//      4.  Per-step angular damping  (slow inward spiral)
//      5.  Event-horizon / boundary respawn with Keplerian re-orbit
//      6.  Velocity-based colour ramp  (deep-blue → cyan → yellow → orange → white)
// =============================================================================

#define CCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING

#include "../../particle_data.hpp"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>
#include <stdint.h>

namespace cudatr
{
    // -------------------------------------------------------------------------
    //  Tiny GPU LCG — deterministic per-particle randomness without cuRAND
    // -------------------------------------------------------------------------
    __device__ __forceinline__ unsigned int lcg_next(unsigned int s)
    {
        return 1664525u * s + 1013904223u;
    }
    __device__ __forceinline__ float lcg_float(unsigned int s)
    {
        return static_cast<float>(s & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    }

    // -------------------------------------------------------------------------
    //  Main integration kernel  (one thread per particle)
    // -------------------------------------------------------------------------
    __global__ void bh_integrate_kernel(
        Particle*                  particles,
        nitros::utils::vec3f*      out_positions,
        nitros::utils::vec3f*      out_colors,
        unsigned int               total_count,
        unsigned int               active_count,
        SimulationParams           params,
        float                      dt,
        unsigned int               frame_seed
    ) {
        unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total_count) return;

        // ---- Hidden / inactive particles ----
        if (i >= active_count) {
            out_positions[i] = nitros::utils::vec3f{ 9999.0f, 9999.0f, 9999.0f };
            out_colors[i]    = nitros::utils::vec3f{ 0.0f, 0.0f, 0.0f };
            return;
        }

        Particle& p = particles[i];

        const float px = p.position[0];
        const float py = p.position[1];
        const float pz = p.position[2];

        // ---- Gravitational acceleration (softened) ----
        const float r2     = px*px + py*py + pz*pz;
        const float soft2  = params.softening * params.softening;
        const float rs2    = r2 + soft2;           // softened r²
        const float rs     = sqrtf(rs2);            // softened r
        const float rs3    = rs2 * rs;              // r_soft³

        const float grav   = params.bh_mass * params.gravity_scale / rs3;
        float ax = -grav * px;
        float ay = -grav * py;
        float az = -grav * pz;

        // ---- Disk-plane restoring force (keeps disk thin vertically) ----
        ay -= params.disk_stiffness * py;

        // ---- Leapfrog velocity integration ----
        p.velocity.x += ax * dt;
        p.velocity.y += ay * dt;
        p.velocity.z += az * dt;

        // ---- Angular damping — very gentle energy loss → slow spiral-in ----
        p.velocity.x *= params.angular_damping;
        p.velocity.y *= params.angular_damping;
        p.velocity.z *= params.angular_damping;

        // ---- Position update ----
        p.position[0] += p.velocity.x * dt;
        p.position[1] += p.velocity.y * dt;
        p.position[2] += p.velocity.z * dt;

        // ---- Event-horizon absorption  OR  boundary escape → respawn ----
        const float r = sqrtf(r2);
        if (r < params.event_horizon_radius || r > params.boundary)
        {
            // Deterministic per-particle, per-frame seed
            unsigned int seed = (i * 2654435761u) ^ (frame_seed * 22695477u);
            seed = lcg_next(seed);

            const float theta   = lcg_float(seed) * 6.28318530f;
            seed = lcg_next(seed);

            const float r_range = params.outer_disk_radius - params.inner_disk_radius;
            const float r_new   = params.inner_disk_radius + lcg_float(seed) * r_range;
            seed = lcg_next(seed);

            const float y_new   = (lcg_float(seed) - 0.5f) * params.disk_thickness;

            p.position[0] = r_new * cosf(theta);
            p.position[1] = y_new;
            p.position[2] = r_new * sinf(theta);

            // Keplerian circular orbit velocity:  v = sqrt(G*M / r)
            const float v_orb = sqrtf(params.bh_mass / r_new);
            p.velocity.x = -v_orb * sinf(theta);
            p.velocity.y =  0.0f;
            p.velocity.z =  v_orb * cosf(theta);

            p.age = 0.0f;  // fade-in
        }

        // ---- Age fade-in (prevents popping on respawn) ----
        p.age = fminf(p.age + dt * 2.0f, 1.0f);

        // ---- Velocity-based colour ramp ----
        //
        //   t = |vel| / v_ref   (normalised, clamped to [0,1])
        //   v_ref ≈ Keplerian speed at inner disk edge
        //
        //   t = 0.00..0.25  →  Deep Blue
        //   t = 0.25..0.50  →  Cyan
        //   t = 0.50..0.75  →  Yellow
        //   t = 0.75..0.90  →  Orange
        //   t = 0.90..1.00  →  White  (near event horizon)
        //
        const float vx = p.velocity.x, vy = p.velocity.y, vz = p.velocity.z;
        const float vel_mag = sqrtf(vx*vx + vy*vy + vz*vz);

        // Reference: Keplerian speed at the inner disk edge
        const float v_ref = sqrtf(params.bh_mass / params.inner_disk_radius);
        const float t     = fminf(vel_mag / fmaxf(v_ref, 1e-6f), 1.0f);

        float rc, gc, bc;

        if (t < 0.25f) {
            // Deep Blue → Cyan
            float f = t / 0.25f;
            rc = 0.02f;
            gc = 0.05f + f * 0.65f;
            bc = 0.90f + f * 0.10f;
        } else if (t < 0.50f) {
            // Cyan → Yellow
            float f = (t - 0.25f) / 0.25f;
            rc = 0.02f + f * 0.98f;
            gc = 0.70f + f * 0.25f;
            bc = 1.00f - f * 0.90f;
        } else if (t < 0.75f) {
            // Yellow → Orange
            float f = (t - 0.50f) / 0.25f;
            rc = 1.00f;
            gc = 0.95f - f * 0.55f;
            bc = 0.10f - f * 0.08f;
        } else if (t < 0.90f) {
            // Orange → White
            float f = (t - 0.75f) / 0.15f;
            rc = 1.00f;
            gc = 0.40f + f * 0.60f;
            bc = 0.02f + f * 0.70f;
        } else {
            // White-hot (event horizon proximity)
            float f = (t - 0.90f) / 0.10f;
            rc = 1.00f;
            gc = 1.00f;
            bc = 0.72f + f * 0.28f;
        }

        // Apply age (fade-in after respawn) and brightness boost near centre
        const float centre_boost = 1.0f + 1.5f * expf(-r * 3.0f);
        const float brightness   = p.age * centre_boost;

        p.color[0] = fminf(rc * brightness, 4.0f);   // allow HDR headroom
        p.color[1] = fminf(gc * brightness, 4.0f);
        p.color[2] = fminf(bc * brightness, 4.0f);

        out_positions[i] = p.position;
        out_colors[i]    = p.color;
    }

} // namespace cudatr

// =============================================================================
//  Host-side launcher — called from ParticleUpdaterGPU::update()
// =============================================================================
extern "C" void launch_bh_update_particles(
    cudatr::Particle*         particles,
    nitros::utils::vec3f*     out_positions,
    nitros::utils::vec3f*     out_colors,
    std::uint64_t             total_count,
    cudatr::SimulationParams  params,
    float                     dt,
    unsigned int              frame_seed
) {
    if (total_count == 0 || params.active_particles == 0) return;

    constexpr int kThreads = 256;
    const     int blocks   = static_cast<int>((total_count + kThreads - 1) / kThreads);

    cudatr::bh_integrate_kernel<<<blocks, kThreads>>>(
        particles,
        out_positions,
        out_colors,
        static_cast<unsigned int>(total_count),
        static_cast<unsigned int>(params.active_particles),
        params,
        dt,
        frame_seed
    );
}
