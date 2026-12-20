#include <filesystem>

#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "ilqr.hpp"
#include "lanes.hpp"
#include "model.hpp"
#include "task.hpp"

TEST_CASE("solve cost monotone", "[monotone]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const ModelPtr model = load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  auto solver = solver_make(*model);
  auto lanes = lanes_make(8);
  mjcb_sensor = task_residuals;
  solver->task.gait = 2;
  solver->task.gait_phase0 = 0;
  solver->task.gait_phase_rate = 1;
  solver->task.height_goal = 0.27;
  solver->task.goal = {1, 0, 0.3};
  State x0 = State::Zero();
  x0.head<kNq>() = view<kNq>(home_qpos(*model).data());

  double prev = 1e100;
  for (int i = 0; i < 20; ++i) {
    const SolveStats st = solve(*solver, *lanes, x0, 0.0);
    REQUIRE_FALSE(st.rollout_failed);
    REQUIRE(st.cost <= prev + 1e-9);
    prev = st.cost;
  }
  REQUIRE(prev < 1e100);
}