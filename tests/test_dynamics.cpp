#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "dynamics.hpp"
#include "ilqr.hpp"
#include "lanes.hpp"
#include "model.hpp"
#include "task.hpp"

using legged::kKnots;
using legged::kNu;
using legged::kNv;
using legged::kNx;
using legged::Mat;
using legged::ModelPtr;
using legged::view;

namespace {

constexpr std::size_t kSolves = 12;
constexpr double kAccelTol = 1e-4;
constexpr double kColumnTol = 1e-2;

ModelPtr converged_copy(const mjModel& model) {
  ModelPtr tight(mj_copyModel(nullptr, &model));
  tight->opt.tolerance = 1e-15;
  tight->opt.iterations = 200;
  tight->opt.ls_iterations = 200;
  tight->opt.ls_tolerance = 1e-5;
  return tight;
}

template <int C>
double worst_column(const Mat<kNx, C>& got, const Mat<kNx, C>& want) {
  return ((got - want).colwise().norm().array() /
          want.colwise().norm().array().max(1.0))
      .maxCoeff();
}

void set_knot(const mjModel& m, mjData& d, const legged::Solver& solver,
              std::size_t k) {
  const legged::TrajectoryKnot& knot = solver.nominal.knot.at(k);
  mj_resetData(&m, &d);
  legged::task_write(solver.task, d);
  mj_setState(&m, &d, knot.x.data(), mjSTATE_PHYSICS);
  d.time = solver.nominal.t0 + static_cast<double>(k) * legged::kPlanDt;
  view<kNu>(d.ctrl) = knot.u;
  view<kNv>(d.qacc_warmstart) = knot.warm;
}

// Largest relative errors seen, and knots by number of feet down.
struct Errors {
  double accel = 0.0;
  double state = 0.0;
  double control = 0.0;
  std::array<int, 5> feet_down{};
};

struct Side {
  const mjModel* model;
  mjData* data;
};

void compare_knot(const legged::Solver& solver, std::size_t k, const Side& ours,
                  const Side& theirs, Errors& worst) {
  set_knot(*ours.model, *ours.data, solver, k);
  legged::forward(*ours.model, *ours.data);
  set_knot(*theirs.model, *theirs.data, solver, k);
  mj_forward(theirs.model, theirs.data);
  const Mat<kNv> want = view<kNv>(theirs.data->qacc);
  worst.accel =
      std::max(worst.accel, (view<kNv>(ours.data->qacc) - want).norm() /
                                std::max(1.0, want.norm()));
  ++worst.feet_down.at(
      static_cast<std::size_t>(std::min(theirs.data->ncon, 4)));

  legged::KnotJacobian J;
  Mat<kNx, kNx> A_want;
  Mat<kNx, kNu> B_want;
  set_knot(*ours.model, *ours.data, solver, k);
  legged::linearize(*ours.model, *ours.data, false, J);
  set_knot(*theirs.model, *theirs.data, solver, k);
  mjd_transitionFD(theirs.model, theirs.data, legged::kFdEps, 0, A_want.data(),
                   B_want.data(), nullptr, nullptr);
  const Mat<kNx, kNx> A = J.topLeftCorner<kNx, kNx>();
  const Mat<kNx, kNu> B = J.topRightCorner<kNx, kNu>();
  worst.state = std::max(worst.state, worst_column<kNx>(A, A_want));
  worst.control = std::max(worst.control, worst_column<kNu>(B, B_want));
}

void check(const Errors& worst) {
  CHECK(worst.feet_down[4] > 0);
  CHECK(worst.feet_down[2] > 0);
  CHECK(worst.accel <= kAccelTol);
  CHECK(worst.state <= kColumnTol);
  CHECK(worst.control <= kColumnTol);
}

}  // namespace

// A trot from home, so feet land and lift inside the horizons.
TEST_CASE("dynamics and their derivatives match MuJoCo run to convergence",
          "[dynamics]") {
  const ModelPtr model(legged::load_planning_model(LEGGED_MENAGERIE_DIR));
  const ModelPtr tight = converged_copy(*model);
  mjcb_sensor = legged::task_residuals;
  auto solver = legged::solver_make(*model);
  auto lanes = legged::lanes_make(static_cast<int>(legged::kLanes));
  solver->task = legged::kTrotInPlace;
  const legged::DataPtr ours = legged::data_make(*model);
  const legged::DataPtr theirs = legged::data_make(*tight);

  legged::State x = legged::State::Zero();
  x.head<legged::kNq>() = view<legged::kNq>(legged::home_qpos(*model).data());
  const Side our_side{.model = model.get(), .data = ours.get()};
  const Side mujoco_side{.model = tight.get(), .data = theirs.get()};
  Errors worst;
  for (std::size_t i = 0; i < kSolves; ++i) {
    const double t = 3.0 * static_cast<double>(i) * legged::kPlanDt;
    REQUIRE_FALSE(legged::solve(*solver, *lanes, x, t).rollout_failed);
    for (std::size_t k = 0; k < kKnots; ++k) {
      compare_knot(*solver, k, our_side, mujoco_side, worst);
    }
    x = solver->nominal.knot.at(3).x;
  }
  check(worst);
}
