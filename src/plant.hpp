#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>

#include "model.hpp"
#include "msg.hpp"

namespace legged {

struct Push {
  double t_start;
  double duration;
  std::array<double, 3> force_world;
};

struct Truth {
  double time;
  State x;
  std::array<bool, 4> contact;
};

// Sensor noise the plant adds to its readout. Off, and no draw made, until
// plant_set_noise engages rng.
struct SensorNoise {
  ImuNoise imu{};
  double encoder_quantum{};
  std::optional<std::mt19937_64> rng;
  std::array<double, 3> gyro_bias{};
  std::array<double, 3> accel_bias{};
};

struct PlantNoiseInit {
  double encoder_quantum;
  std::uint64_t seed;
};

struct Plant {
  ModelPtr model;
  DataPtr data;
  Push push{};
  SensorNoise noise;
};

Plant plant_make(const std::filesystem::path& menagerie_dir,
                 const PlantConfig& cfg);
// Seeds the noise, then draws the per-run biases N(0, offset): gyro x, y, z,
// then accel x, y, z.
void plant_set_noise(Plant& plant, const ImuNoise& imu, PlantNoiseInit init);
void plant_step(Plant& plant, const LowCmd& cmd, LowState& out);
void plant_read(Plant& plant, LowState& out);
Truth plant_truth(const Plant& plant);

}  // namespace legged