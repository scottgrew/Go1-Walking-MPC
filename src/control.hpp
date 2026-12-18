#pragma once

#include <cstdint>
#include <memory>

#include "model.hpp"
#include "msg.hpp"
#include "mujoco_fwd.hpp"
#include "policy.hpp"

namespace legged {

// Onboard loop: a servo command every kFeedbackEvery ticks, from the newest
// plan and the sensed state. The planning model is not owned.
struct Control {
  Ctrl fallback_q;
  const mjModel* model = nullptr;
  std::uint32_t commands = 0;
  LowCmd held{};
};

// Falls back to the home posture.
std::unique_ptr<Control> control_make(const mjModel& planning);

// Writes cmd. On a non-command tick, cmd is the previous servo command with
// this sample's tick.
void control_tick(Control& control, const Plan* plan, const LowState& sensed,
                  LowCmd& cmd);

// Position servo: kp 100, kd 0, tau 0. The planning model's actuators use the
// same kp.
LowCmd servo(const Ctrl& q, std::uint32_t tick);

}  // namespace legged
