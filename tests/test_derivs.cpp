#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mujoco/mujoco.h>

#include "ilqr.hpp"
#include "lanes.hpp"
#include "model.hpp"
#include "task.hpp"

using legged::derivatives;
using legged::Derivatives;
using legged::home_ctrl;
using legged::home_qpos;
using legged::kFdEps;
using legged::kKnots;
using legged::kLanes;
using legged::kNq;
using legged::kNr;
using legged::kNu;
using legged::kNv;
using legged::kNx;
using legged::lanes_make;
using legged::load_planning_model;
using legged::Mat;
using legged::mj_count;
using legged::task_residuals;
using legged::task_write;
using legged::TaskParams;
using legged::Trajectory;
using legged::view;

namespace {

double rel_err(double a, double b) {
  return std::abs(a - b) / std::max(1.0, std::abs(b));
}

template <class From, class To>
void copy_span(From from, To to) {
  std::ranges::copy(from, to.begin());
}

void setup_model(mjModel* model, mjData* d) {
  model->opt.disableflags =
      static_cast<int>(static_cast<unsigned>(model->opt.disableflags) |
                       static_cast<unsigned>(mjDSBL_CONTACT) |
                       static_cast<unsigned>(mjDSBL_LIMIT) |
                       static_cast<unsigned>(mjDSBL_FRICTIONLOSS));
  legged::mj_array(d->qpos, model->nq)[2] = 1.0;
  const int home = mj_name2id(model, mjOBJ_KEY, "home");
  if (home >= 0) {
    const auto home_q = home_qpos(*model);
    copy_span(home_q.subspan(7),
              legged::mj_array(d->qpos, model->nq).subspan(7));
    copy_span(home_ctrl(*model), legged::mj_array(d->ctrl, model->nu));
  } else {
    mju_zero(d->ctrl, model->nu);
  }
}

void fill_traj(const mjData* d, Trajectory& traj) {
  for (legged::TrajectoryKnot& knot : traj.knot) {
    knot.x = legged::read_state(*d);
    knot.u = view<kNu>(d->ctrl);
  }
}

void check_mjd_blocks(const Derivatives& deriv, const std::vector<double>& c_mu,
                      const std::vector<double>& d_mu) {
  const auto& J = deriv[0];
  for (int r = 0; r < mj_count(kNr); ++r) {
    for (int i = 0; i < J.cols(); ++i) {
      const bool state = i < mj_count(kNx);
      const double ref =
          state ? view<kNr, kNx>(c_mu.data())(r, i)
                : view<kNr, kNu>(d_mu.data())(r, i - mj_count(kNx));
      REQUIRE(rel_err(J(mj_count(kNx) + r, i), ref) < 1e-12);
    }
  }
}

struct FdEps {
  double v;
};

void fd_check_state(mjModel* model, mjData* d, const TaskParams& tp,
                    const Trajectory& traj, const Derivatives& deriv,
                    unsigned restore_spec, FdEps eps) {
  const int ns_int = model->nsensordata;
  const int state_bytes = mj_stateSize(model, restore_spec);
  std::vector<double> fullstate(static_cast<std::size_t>(state_bytes));
  std::vector<double> sensor_p(static_cast<std::size_t>(ns_int));
  std::vector<double> sensor_m(static_cast<std::size_t>(ns_int));
  std::array<double, kNv> dpos{};
  const auto check_column = [&](std::size_t i) {
    const Mat<kNr> cd =
        (view<kNr>(sensor_p.data()) - view<kNr>(sensor_m.data())) / (2 * eps.v);
    const Mat<kNr> fd = deriv[0].col(mj_count(i)).tail<kNr>();
    for (int r = 0; r < cd.size(); ++r) {
      CHECK(rel_err(cd[r], fd[r]) < 1e-4);
    }
  };

  auto const restore_nominal = [&] {
    mj_resetData(model, d);
    task_write(tp, *d);
    mj_setState(model, d, traj.knot[0].x.data(), mjSTATE_PHYSICS);
    view<kNu>(d->ctrl) = traj.knot[0].u;
    mju_zero(d->qacc_warmstart, model->nv);
    d->time = 0;
    mjcb_sensor = task_residuals;
    mj_getState(model, d, fullstate.data(), restore_spec);
  };

  for (std::size_t i = 0; i < kNv; ++i) {
    restore_nominal();
    std::ranges::fill(dpos, 0.0);
    dpos.at(i) = 1.0;
    mj_integratePos(model, d->qpos, dpos.data(), eps.v);
    mj_step(model, d);
    mju_copy(sensor_p.data(), d->sensordata, ns_int);
    mj_setState(model, d, fullstate.data(), restore_spec);
    mj_integratePos(model, d->qpos, dpos.data(), -eps.v);
    mj_step(model, d);
    mju_copy(sensor_m.data(), d->sensordata, ns_int);
    check_column(i);
  }

  for (std::size_t i = 0; i < kNv; ++i) {
    restore_nominal();
    legged::mj_array(d->qvel, model->nv)[i] += eps.v;
    mj_step(model, d);
    mju_copy(sensor_p.data(), d->sensordata, ns_int);
    mj_setState(model, d, fullstate.data(), restore_spec);
    legged::mj_array(d->qvel, model->nv)[i] -= eps.v;
    mj_step(model, d);
    mju_copy(sensor_m.data(), d->sensordata, ns_int);
    check_column(kNv + i);
  }
}

}  // namespace

TEST_CASE("mjd_transitionFD vs centred differences", "[derivs]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr owned_model = load_planning_model(menagerie);
  const legged::DataPtr owned_data = legged::data_make(*owned_model);
  mjModel* model = owned_model.get();
  mjData* d = owned_data.get();
  mjcb_sensor = task_residuals;

  setup_model(model, d);
  REQUIRE(std::cmp_greater_equal(model->nsensordata, static_cast<int>(kNr)));

  TaskParams tp{};
  tp.gait = 2;
  tp.height_goal = 0.27;
  task_write(tp, *d);
  mj_forward(model, d);

  Derivatives deriv{};
  Trajectory traj{};
  fill_traj(d, traj);
  auto lanes = lanes_make(1);
  std::array<mjData*, kLanes> datas{d};
  derivatives(*model, datas, *lanes, tp, traj, deriv, 1);

  mj_resetData(model, d);
  task_write(tp, *d);
  mj_setState(model, d, traj.knot[0].x.data(), mjSTATE_PHYSICS);
  view<kNu>(d->ctrl) = traj.knot[0].u;
  mju_zero(d->qacc_warmstart, model->nv);
  d->time = 0;
  mjcb_sensor = task_residuals;
  mj_forward(model, d);
  const auto ns = static_cast<std::size_t>(model->nsensordata);
  std::vector<double> c_mu(ns * kNx);
  std::vector<double> d_mu(ns * kNu);
  mjd_transitionFD(model, d, kFdEps, 0, nullptr, nullptr, c_mu.data(),
                   d_mu.data());
  check_mjd_blocks(deriv, c_mu, d_mu);

  const double eps = kFdEps;
  const unsigned restore_spec = static_cast<unsigned>(mjSTATE_FULLPHYSICS) |
                                static_cast<unsigned>(mjSTATE_CTRL) |
                                static_cast<unsigned>(mjSTATE_WARMSTART);
  fd_check_state(model, d, tp, traj, deriv, restore_spec, FdEps{eps});
}

namespace {

// Knot k expected on the line between knots a and b of the full pass.
struct KnotCase {
  std::size_t k;
  std::size_t a;
  std::size_t b;
};

double case_gap(const Derivatives& got, KnotCase c, const Derivatives& full) {
  const double w =
      static_cast<double>(c.k - c.a) / static_cast<double>(c.b - c.a);
  return (got.at(c.k) - (1.0 - w) * full.at(c.a) - w * full.at(c.b))
      .cwiseAbs()
      .maxCoeff();
}

}  // namespace

// Skip 5 differences knots 0, 5, ..., 30, 34 and the terminal knot; every
// other knot is the line between its differenced neighbours. The reference
// is the full pass on the same nominal (a stand solve from home).
TEST_CASE("derivatives with skip interpolate between differenced knots",
          "[derivs]") {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  const legged::ModelPtr model = load_planning_model(menagerie);
  REQUIRE(model != nullptr);
  auto solver = legged::solver_make(*model);
  auto lanes = lanes_make(1);
  legged::State x0 = legged::State::Zero();
  x0.head<kNq>() = view<kNq>(home_qpos(*model).data());
  legged::solve(*solver, *lanes, x0, 0.0);

  auto full = std::make_unique<Derivatives>();
  auto skipped = std::make_unique<Derivatives>();
  derivatives(*model, solver->data, *lanes, solver->task, solver->nominal,
              *full, 1);
  derivatives(*model, solver->data, *lanes, solver->task, solver->nominal,
              *skipped, 5);

  // Differenced knots (0 and 34 included) are the full pass's own; 7 lies
  // between 5 and 10, 32 between 30 and 34.
  constexpr std::array<KnotCase, 5> kCases{{{.k = 0, .a = 0, .b = 5},
                                            {.k = 10, .a = 10, .b = 15},
                                            {.k = 34, .a = 30, .b = 34},
                                            {.k = 7, .a = 5, .b = 10},
                                            {.k = 32, .a = 30, .b = 34}}};
  for (const KnotCase& c : kCases) {
    CHECK(case_gap(*skipped, c, *full) < 1e-12);
  }
  CHECK(skipped->back() == full->back());
}
