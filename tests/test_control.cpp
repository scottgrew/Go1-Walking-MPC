#include <filesystem>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "control.hpp"
#include "model.hpp"
#include "msg.hpp"

TEST_CASE("control holds the command between feedback ticks", "[control]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr model = legged::load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  const legged::Ctrl home =
      legged::view<legged::kNu>(legged::home_ctrl(*model).data());
  const std::unique_ptr<legged::Control> control = legged::control_make(*model);

  legged::LowState sensed{};
  legged::LowCmd cmd{};
  legged::control_tick(*control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == static_cast<float>(home[0]));

  control->fallback_q[0] = 9.0;
  sensed.tick = 1;
  legged::control_tick(*control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == static_cast<float>(home[0]));
  sensed.tick = 2;
  legged::control_tick(*control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == static_cast<float>(home[0]));
  CHECK(cmd.tick == 2);
  sensed.tick = 3;
  legged::control_tick(*control, nullptr, sensed, cmd);
  CHECK(cmd.motor.at(0).q == 9.0F);
  CHECK(control->commands == 4);
}

TEST_CASE("the sensed state places the captured trunk ahead of the motors",
          "[control]") {
  legged::LowState low{};
  low.base = {.time = 0.5,
              .pose = {1, 2, 3, 1, 0, 0, 0},
              .velocity = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6}};
  low.motor.at(0).q = 0.9F;
  low.motor.at(0).dq = -0.8F;
  low.motor.at(11).q = 0.7F;
  const legged::TimedState state = legged::sensed_state(low);
  CHECK(state.time == 0.5);
  CHECK(state.x[0] == 1);
  CHECK(state.x[3] == 1);
  CHECK(state.x[legged::kQposJoint0] == static_cast<double>(0.9F));
  CHECK(state.x[legged::kNq - 1] == static_cast<double>(0.7F));
  CHECK(state.x[legged::kNq] == 0.1);
  CHECK(state.x[legged::kNq + 5] == 0.6);
  CHECK(state.x[legged::kNq + legged::kQvelJoint0] ==
        static_cast<double>(-0.8F));
}
