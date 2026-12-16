#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>

#include "estimate.hpp"
#include "plant.hpp"
#include "record.hpp"
#include "task.hpp"

namespace legged {

// kTruth feeds the planner and the servo from the simulator state. kEstimate
// feeds them from the onboard filter. The filter still runs in both cases.
enum class StateSource : std::uint8_t { kEstimate, kTruth };

// In lockstep, control and plant run every tick and a solve every solve_every
// ticks. The plan is readable plan_delay ticks after that solve, at the start
// of a later tick. A solve is after the step, so delay 0 is the next tick.
struct RunConfig {
  int steps = 0;  // plant ticks after the settle
  int solve_every = 1;
  int plan_delay = 0;
  int lanes = 1;
  int deriv_skip = 1;  // Solver::deriv_skip
  // The height record covers ticks >= band_from; at 0 it also covers the
  // estimate path's settle. The hash covers every tick.
  int band_from = 0;
  StateSource source = StateSource::kTruth;
  // Its goal is in m from the head's place at the home keyframe; z is unused.
  TaskParams task{};
  // 0 leaves the plant noiseless; otherwise kGo1Imu and kEncoderQuantum noise
  // on this seed.
  std::uint64_t noise_seed = 0;
  // Estimate source only, test harness: the filter's initial state from the
  // settled truth; empty means stance_prior (no truth).
  std::function<TimedState(const Truth&)> start;
  Recording* record = nullptr;  // not owned; filled when set
};

struct RunResult {
  int solves = 0;
  int rollout_failures = 0;
  double final_height = 0;
  double min_height = std::numeric_limits<double>::infinity();
  double max_height = -std::numeric_limits<double>::infinity();
  std::uint64_t hash = 14695981039346656037ULL;  // of every true state, FNV-1a
  // Per foot (FR, FL, RR, RL): times it left the ground for 0.1 s or longer.
  std::array<int, kFeet> swings{};
  Truth truth{};        // Plant truth after the last tick.
  InekfState filter{};  // Filter state after the last tick.
  int control_ticks = 0;
  // Realtime only: ticks that started more than one plant period after their
  // deadline, and samples the plant published that control never read.
  int late_ticks = 0;
  int dropped_samples = 0;
};

// One thread, from the home keyframe.
RunResult lockstep_run(const std::filesystem::path& menagerie,
                       const RunConfig& cfg);

// Three threads on wall-clock time: the plant on the caller at 1 kHz, the
// control loop woken by each sensor sample, and the planner solving on the
// newest estimate. The 1 s settle and the stance prior run before the threads
// start. solve_every, plan_delay and source are not read: it always runs on
// the estimate.
RunResult realtime_run(const std::filesystem::path& menagerie,
                       const RunConfig& cfg);

}  // namespace legged
