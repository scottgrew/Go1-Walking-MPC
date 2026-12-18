#include "control.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>

#include <Eigen/Core>

#include "model.hpp"
#include "msg.hpp"
#include "mujoco_fwd.hpp"
#include "policy.hpp"

namespace legged {

namespace {

constexpr float kServoKp = 100.F;

}  // namespace

LowCmd servo(const Ctrl& q, std::uint32_t tick) {
  LowCmd cmd{.tick = tick, .motor = {}};
  std::ranges::transform(q, cmd.motor.begin(), [](double target) {
    return MotorCmd{.q = static_cast<float>(target),
                    .dq = 0.F,
                    .tau = 0.F,
                    .kp = kServoKp,
                    .kd = 0.F};
  });
  return cmd;
}

std::unique_ptr<Control> control_make(const mjModel& planning) {
  auto control = std::make_unique<Control>();
  control->model = &planning;
  control->fallback_q = view<kNu>(home_ctrl(planning).data());
  control->held = servo(control->fallback_q, 0);
  return control;
}

void control_tick(Control& control, const Plan* plan, const LowState& sensed,
                  LowCmd& cmd) {
  if (control.commands % kFeedbackEvery == 0) {
    const TimedState state = sensed_state(sensed);
    Ctrl u;
    feedback(*control.model, plan, state.time, state.x, control.fallback_q, u);
    control.held = servo(u, sensed.tick);
  }
  cmd = control.held;
  cmd.tick = sensed.tick;
  ++control.commands;
}

}  // namespace legged
