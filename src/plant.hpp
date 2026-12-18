#pragma once

#include <array>
#include <filesystem>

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
  std::array<bool, kFeet> contact;
};

struct Plant {
  ModelPtr model;
  DataPtr data;
  Push push{};
};

Plant plant_make(const std::filesystem::path& menagerie_dir,
                 const PlantConfig& cfg);
void plant_step(Plant& plant, const LowCmd& cmd, LowState& out);
void plant_read(const Plant& plant, LowState& out);
Truth plant_truth(const Plant& plant);

}  // namespace legged