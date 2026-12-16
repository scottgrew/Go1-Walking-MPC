#include <array>
#include <cstddef>
#include <filesystem>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "model.hpp"
#include "policy.hpp"

using legged::Ctrl;
using legged::feedback;
using legged::FeedbackMode;
using legged::kKnots;
using legged::kNu;
using legged::kNv;
using legged::load_planning_model;
using legged::Plan;

namespace {

Plan make_feedback_plan(const mjModel& model) {
  Plan plan{};
  plan.seq = 1;
  plan.t0 = 1.0;
  for (std::size_t k = 0; k <= kKnots; ++k) {
    legged::PolicyKnot& knot = plan.knot.at(k);
    knot.x[3] = 1.0;
    knot.x.segment<kNu>(legged::kQposJoint0) =
        legged::view<legged::kNq>(model.qpos0).tail<kNu>();
    if (k < kKnots) {
      knot.x[2] = 0.3 + 0.01 * static_cast<double>(k);
    }
    for (int i = 0; i < knot.u.size(); ++i) {
      constexpr std::array<double, 3> kLeg = {0.0, 0.9, -1.8};
      knot.u[i] = kLeg.at(static_cast<std::size_t>(i % 3)) + i * 0.01;
    }
  }
  return plan;
}

}  // namespace

TEST_CASE("feedback uses fallback without a plan", "[feedback]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr model = load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  const Plan plan = make_feedback_plan(*model);
  const Ctrl home = Ctrl::Constant(0.5);
  Ctrl u;
  CHECK(feedback(*model, nullptr, 0.0, plan.knot[0].x, home, u) ==
        FeedbackMode::kFallback);
  CHECK(u == home);
}

TEST_CASE("feedback tracks nominal at a knot", "[feedback]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr model = load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  const Plan plan = make_feedback_plan(*model);
  Ctrl u;
  CHECK(feedback(*model, &plan, plan.t0, plan.knot[0].x, Ctrl::Zero(), u) ==
        FeedbackMode::kTrack);
  CHECK((u - plan.knot[0].u).cwiseAbs().maxCoeff() < 1e-12);
}

// A state above the plan must move the command by +K dx, for a joint position,
// a joint velocity and a base rotation alike: dx is x - xbar.
TEST_CASE("feedback adds K (x - xbar)", "[feedback]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr model = load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  constexpr double kGain = 2.0;
  constexpr double kOffset = 1e-4;
  constexpr int kVel = kNv;
  constexpr int kYaw = 5;
  constexpr int kJoint = 6;
  const Ctrl home = Ctrl::Zero();
  for (const int dof : {2, kYaw, kJoint, kVel + kJoint}) {
    Plan plan = make_feedback_plan(*model);
    plan.knot[0].K(0, dof) = kGain;
    legged::State x = plan.knot[0].x;
    Ctrl on_plan;
    feedback(*model, &plan, plan.t0, x, home, on_plan);
    if (dof < kVel) {
      const legged::Accel dq = kOffset * legged::Accel::Unit(dof);
      mj_integratePos(model.get(), x.data(), dq.data(), 1.0);
    } else {
      x[static_cast<int>(legged::kNq) + dof - kVel] += kOffset;
    }
    Ctrl off_plan;
    feedback(*model, &plan, plan.t0, x, home, off_plan);
    INFO("dof " << dof);
    CHECK(off_plan[0] - on_plan[0] ==
          Catch::Approx(kGain * kOffset).margin(1e-10));
  }
}

// Between knots the reference state, control and gain are linear in time.
TEST_CASE("policy_at interpolates between knots", "[feedback]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr model = load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  Plan plan = make_feedback_plan(*model);
  plan.knot[1].u[1] = 1.3;
  plan.knot[1].K(0, 0) = 4.0;
  const auto [x, u, K] =
      legged::policy_at(*model, plan, plan.t0 + 0.25 * legged::kPlanDt);
  CHECK(x[2] == Catch::Approx(0.3 + 0.25 * 0.01));
  CHECK(u[1] == Catch::Approx(0.91 + 0.25 * (1.3 - 0.91)));
  CHECK(K(0, 0) == Catch::Approx(1.0));
}
