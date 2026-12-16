#include <cstdint>
#include <filesystem>
#include <memory>

#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "control.hpp"
#include "estimate.hpp"
#include "model.hpp"
#include "msg.hpp"

namespace {

struct HoldRig {
  legged::ModelPtr model;
  std::unique_ptr<legged::Control> control;
  legged::Ctrl home;
};

HoldRig open_hold() {
  HoldRig rig;
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  rig.model = legged::load_planning_model(menagerie);
  REQUIRE(rig.model != nullptr);
  rig.home = legged::view<legged::kNu>(legged::home_ctrl(*rig.model).data());
  rig.control = legged::control_make(*rig.model);
  legged::TimedState x0{.time = 0.0, .x = legged::State::Zero()};
  x0.x.head<legged::kNq>() =
      legged::view<legged::kNq>(legged::home_qpos(*rig.model).data());
  REQUIRE(legged::control_reset(*rig.control, x0));
  return rig;
}

}  // namespace

TEST_CASE("control holds the command between feedback ticks", "[control]") {
  HoldRig rig = open_hold();

  legged::LowState sensed{};
  sensed.imu.accelerometer.at(2) = 9.81F;
  legged::LowCmd cmd{};
  legged::control_tick(*rig.control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == static_cast<float>(rig.home[0]));

  rig.control->fallback_q[0] = 9.0;
  sensed.tick = 1;
  legged::control_tick(*rig.control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == static_cast<float>(rig.home[0]));
  sensed.tick = 2;
  legged::control_tick(*rig.control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == static_cast<float>(rig.home[0]));
  sensed.tick = 3;
  legged::control_tick(*rig.control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == 9.0F);
  CHECK(rig.control->commands == 4);
  CHECK(rig.control->propagated);
}

TEST_CASE("the estimate places the free joint ahead of the motors",
          "[control]") {
  legged::InekfState filter;
  filter.X.leftCols<3>().setIdentity();
  filter.X.col(3) = legged::Vec3(0.1, 0.2, 0.3);
  filter.X.col(4) = legged::Vec3(1, 2, 3);
  legged::LowState low{};
  low.motor.at(0).q = 0.9F;
  low.motor.at(0).dq = -0.8F;
  const legged::State x = legged::inekf_output(filter, low);
  CHECK(x[0] == 1);
  CHECK(x[legged::kQposJoint0] == static_cast<double>(0.9F));
  CHECK(x[legged::kNq] == 0.1);
  CHECK(x[legged::kNq + legged::kQvelJoint0] == static_cast<double>(-0.8F));
}

// Constant body rates make the filter's IMU integration exact for any step,
// so a run that skips samples must land where the full run lands. No foot is
// loaded, so no sample corrects the filter.
TEST_CASE("control propagates over samples it never read", "[control]") {
  HoldRig full = open_hold();
  HoldRig skipped = open_hold();
  legged::LowState sensed{};
  sensed.imu.gyroscope = {0.1F, -0.2F, 0.5F};
  sensed.imu.accelerometer = {0.3F, 0.0F, 9.81F};
  legged::LowCmd cmd{};
  for (std::uint32_t tick = 0; tick <= 5; ++tick) {
    sensed.tick = tick;
    legged::control_tick(*full.control, nullptr, sensed, cmd);
    if (tick != 2 && tick != 3) {
      legged::control_tick(*skipped.control, nullptr, sensed, cmd);
    }
  }
  const legged::InekfState& a = full.control->filter;
  const legged::InekfState& b = skipped.control->filter;
  CHECK((a.X - b.X).cwiseAbs().maxCoeff() < 1e-12);
  CHECK(skipped.control->propagated);
}
