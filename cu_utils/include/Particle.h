#pragma once

#include <cuda_runtime.h>

struct Particle {
    float3 position;
    float3 velocity;
    float  density;
    float  pressure;
};
