#pragma once

#include <cstdint>
#include <memory>

#include "estimate.hpp"
#include "model.hpp"
#include "msg.hpp"
#include "mujoco_fwd.hpp"
#include "policy.hpp"

namespace legged {

// Onboard loop: one estimator step every plant tick, a servo command every
// kFeedbackEvery ticks. The planning model is not owned.
struct Control {
  const mjModel* model = nullptr;
  DataPtr kin;
  InekfConfig cfg{};
  InekfState filter{};
  FootSpin spin{};
  TimedState estimate{};
  Ctrl fallback_q;
  LowCmd held{};
  Imu last_imu{};               // IMU of the last sample read
  std::uint32_t last_tick = 0;  // tick of that sample; valid after a command
  std::uint32_t commands = 0;
  bool ready = false;
  bool propagated = false;
};

// Falls back to the home posture.
std::unique_ptr<Control> control_make(const mjModel& planning);

// False, and the filter untouched, when inekf_init rejects the quaternion.
bool control_reset(Control& control, const TimedState& x0);

// Writes cmd. On a non-command tick, cmd is the previous servo command with
// this sample's tick. Before control_reset, cmd is the fallback posture.
// The servo follows the estimate, or `known` when it is given.
void control_tick(Control& control, const Plan* plan, const LowState& sensed,
                  LowCmd& cmd, const TimedState* known = nullptr);

// Position servo: kp 100, kd 0, tau 0. The planning model's actuators use the
// same kp.
LowCmd servo(const Ctrl& q, std::uint32_t tick);

}  // namespace legged
