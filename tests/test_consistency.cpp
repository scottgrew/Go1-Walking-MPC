// The cost the line search minimises is the cost the derivatives linearise.
//
// The derivative convention, written out here rather than calling ilqr.cpp:
// knot k is the state x_k with the task written after the reset, qacc_warmstart
// warm_k, time t0 + k * kPlanDt and ctrl u_k (the last one held at the terminal
// knot). One mj_forward at that point gives the residual r_k. The rollout must
// have stored exactly that r_k, and its cost must be the mean of the knot
// costs.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <memory>

#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "ilqr.hpp"
#include "lanes.hpp"
#include "model.hpp"
#include "task.hpp"

namespace {

constexpr double kTol = 1e-9;

struct ConsistencyCase {
  legged::ModelPtr model;
  std::unique_ptr<legged::Solver> solver;
  std::unique_ptr<legged::Lanes> lanes;
  legged::State x0;
  double t0;
};

ConsistencyCase make_case() {
  ConsistencyCase out{};
  out.model =
      legged::load_planning_model(std::filesystem::path(LEGGED_MENAGERIE_DIR));
  out.x0.head<legged::kNq>() =
      legged::view<legged::kNq>(legged::home_qpos(*out.model).data());
  out.solver = legged::solver_make(*out.model);
  out.lanes = legged::lanes_make(1);
  out.solver->task.gait = 2;
  out.solver->task.gait_phase0 = 0.25;
  out.solver->task.gait_phase_rate = 1;
  out.solver->task.height_goal = 0.27;
  out.solver->task.goal = {1, 0, 0.3};
  out.t0 = 0.5;
  return out;
}

double verify_rollout_cost(const ConsistencyCase& c,
                           const legged::Trajectory& nom, double& worst) {
  const legged::DataPtr owned = legged::data_make(*c.model);
  mjModel* m = c.model.get();
  mjData* d = owned.get();
  double cost = 0;
  worst = 0;
  for (std::size_t k = 0; k <= legged::kKnots; ++k) {
    const legged::TrajectoryKnot& knot = nom.knot.at(k);
    mj_resetData(m, d);
    legged::task_write(c.solver->task, *d);
    mj_setState(m, d, knot.x.data(), mjSTATE_PHYSICS);
    legged::view<legged::kNv>(d->qacc_warmstart) = knot.warm;
    d->time = c.t0 + static_cast<double>(k) * legged::kPlanDt;
    legged::view<legged::kNu>(d->ctrl) =
        nom.knot.at(std::min(k, legged::kKnots - 1)).u;
    mj_forward(m, d);
    worst = std::fmax(worst, (knot.r - legged::view<legged::kNr>(d->sensordata))
                                 .cwiseAbs()
                                 .maxCoeff());
    cost += legged::cost_value(knot.r, c.solver->task.gait);
  }
  return cost / static_cast<double>(legged::kKnots + 1);
}

}  // namespace

TEST_CASE("rollout residuals and cost match the derivative convention",
          "[consistency]") {
  const ConsistencyCase c = make_case();
  REQUIRE(c.model != nullptr);
  mjcb_sensor = legged::task_residuals;
  for (mjData* d : c.solver->data) {
    legged::task_write(c.solver->task, *d);
  }
  const legged::SolveStats stats =
      legged::solve(*c.solver, *c.lanes, c.x0, c.t0);
  REQUIRE_FALSE(stats.rollout_failed);

  double worst = 0;
  const double cost = verify_rollout_cost(c, c.solver->nominal, worst);
  CHECK(worst <= kTol);
  CHECK(std::fabs(c.solver->nominal.cost - cost) <=
        kTol * std::fmax(1.0, std::fabs(cost)));
  CHECK(std::fabs(stats.cost - cost) <= kTol * std::fmax(1.0, std::fabs(cost)));
}