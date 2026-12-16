#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "estimate.hpp"
#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"
#include "policy.hpp"

namespace legged {

struct Control;

inline constexpr std::uint32_t kRecordEvery = 10;  // plant ticks, 10 ms

// One recorded instant, doubles only. Feet are FR, FL, RR, RL. Plan and
// onboard fields are NaN where control had none at this tick.
struct Frame {
  double t;
  std::array<double, kNq> qpos;          // simulator truth
  std::array<double, kFeet> foot_force;  // N, as sensed
  std::array<double, 7> base_estimate;   // position, quaternion w x y z
  std::array<double, kFeet> contact;     // 1: the filter holds the foot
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
void record_onboard(Recording& rec, std::uint32_t tick, const Control& control,
                    const Plan* plan);
// A NumPy .npy file: one structured array with Frame's field names. Throws
// std::runtime_error when the file cannot be written.
void record_write(const Recording& rec, const std::filesystem::path& path);

}  // namespace legged
