#ifndef NITROS_PARTICLE_DATA_HPP
#define NITROS_PARTICLE_DATA_HPP

#include "utilities/data/vecs.hpp"
#include <glm/glm.hpp>

namespace cudatr
{
    struct Particle
    {
        nitros::utils::vec3f position;
        nitros::utils::vec3f color;
        glm::vec3            velocity;
        float                age;       // [0,1] normalised age, used for fade-in after respawn
    };

    struct SimulationParams
    {
        float dt;
        float damping;
        float boundary;             // Outer hard boundary — particle respawns if exceeded

        // Black Hole Gravity
        float bh_mass;              // Gravitational parameter  G * M
        float event_horizon_radius; // Absorption radius: particle is respawned inside this
        float softening;            // Softening length to avoid singularity
        float disk_thickness;       // Vertical half-extent of disk at initialisation
        float angular_damping;      // Per-step velocity multiplier (< 1 → slow spiral-in)
        float gravity_scale;        // Runtime-adjustable gravity multiplier (keyboard)

        // Accretion Disk Geometry
        float inner_disk_radius;
        float outer_disk_radius;
        float disk_stiffness;       // Vertical restoring force coefficient (keeps disk thin)

        // Rendering
        float particle_size;        // Base point-sprite size

        // Runtime
        int   render_mode;          // 0 = glow particles (default)
        int   active_particles;
        int   total_particles;
    };
}

#endif
