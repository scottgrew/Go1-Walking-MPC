#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"
#include "policy.hpp"

namespace legged {

inline constexpr std::uint32_t kRecordEvery = 10;  // plant ticks, 10 ms

// One recorded instant, doubles only. Feet are FR, FL, RR, RL. Plan fields
// are NaN where control had no plan at this tick.
struct Frame {
  double t;
  std::array<double, kNq> qpos;          // simulator truth
  std::array<double, kFeet> foot_force;  // N, as sensed
  double plan_t0;                        // time of plan_qpos's first knot
  std::array<double, (kKnots + 1) * kNq> plan_qpos;  // kPlanDt apart
  std::array<double, 3> goal;                        // head target
};

// Frames of a run from plant tick `first`. The plant and control threads write
// different fields of a frame, so neither waits for the other.
struct Recording {
  std::uint32_t first = 0;
  std::vector<Frame> frames;
};

// Allocates every frame, so recording itself does not allocate.
void record_start(Recording& rec, std::uint32_t first, int steps,
                  const std::array<double, 3>& goal);
// Both ignore ticks that are off the recording grid or outside the run.
void record_truth(Recording& rec, const Plant& plant, const LowState& sensed);
void record_plan(Recording& rec, std::uint32_t tick, const Plan* plan);
// A NumPy .npy file: one structured array with Frame's field names. Throws
// std::runtime_error when the file cannot be written.
void record_write(const Recording& rec, const std::filesystem::path& path);

}  // namespace legged
