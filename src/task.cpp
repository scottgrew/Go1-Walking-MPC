#include "task.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "model.hpp"

namespace legged {

namespace {

constexpr double kHeightQuadruped = 0.27;
constexpr double kFootRadius = 0.02;

// MJPC quadruped.h kGaitParam and kGaitPhase. Feet are FL, RL, FR, RR; phases
// are fractions of a cycle.
struct Gait {
  double duty_ratio;
  double amplitude;  // m
  double balance;    // weight
  std::array<double, 4> phase;
};
constexpr Gait kStand{
    .duty_ratio = 1, .amplitude = 0, .balance = 0, .phase = {0, 0, 0, 0}};
constexpr Gait kTrot{.duty_ratio = 0.45,
                     .amplitude = 0.03,
                     .balance = 0.2,
                     .phase = {0, 0.5, 0.5, 0}};

const Gait& gait_of(int gait) {
  return gait == 0 ? kStand : kTrot;
}

double ground_height(const mjModel* m, const mjData* d,
                     const Eigen::Vector3d& foot) {
  const Eigen::Vector3d from = foot + Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d down = -Eigen::Vector3d::UnitZ();
  // Geom group 0 only, the terrain (MJPC Ground()): the robot's own geoms are
  // groups 2 and 3, and a ray from above a swing foot would hit its leg.
  constexpr std::array<mjtByte, mjNGROUP> kTerrainOnly = {1, 0, 0, 0, 0, 0};
  int geom = -1;
  const double distance =
      mj_ray(m, d, from.data(), down.data(), kTerrainOnly.data(), 1, -1, &geom);
  return distance >= 0 ? from.z() - distance : 0.0;
}

// Height of a swinging foot's path, 0 in stance.
double step_height(const Gait& gait, double phase, double foot_phase) {
  if (gait.duty_ratio >= 1) {
    return 0.0;
  }
  const double angle =
      (std::fmod(phase + mjPI - 2 * mjPI * foot_phase, 2 * mjPI) - mjPI) * 0.5 /
      (1 - gait.duty_ratio);
  const double lift = std::cos(std::clamp(angle, -mjPI / 2, mjPI / 2));
  return lift < 1e-6 ? 0.0 : gait.amplitude * lift;
}

// Calls f(term, its residuals, their offset) for every term with a weight.
template <class F>
void each_term(const Residual& r, int gait, F f) {
  int offset = 0;
  for (const Term& term : gait_terms(gait)) {
    const int dim = mj_count(term.dim);
    if (term.weight != 0.0) {
      f(term, r.segment(offset, dim), offset);
    }
    offset += dim;
  }
}

}  // namespace

void task_write(const TaskParams& p, mjData const& d) {
  if (p.gait != 0 && p.gait != 2) {
    throw std::invalid_argument("task_write: unsupported gait");
  }
  view<kNuser>(d.userdata) << p.gait_phase0, p.gait_phase_rate, p.height_goal,
      p.heading_goal, p.gait;
  view<3>(d.mocap_pos) = view<3>(p.goal.data());
}

void task_residuals(const mjModel* m, mjData* d, int stage) {
  if (stage != mjSTAGE_ACC) {
    return;
  }
  const auto user = view<kNuser>(d->userdata);
  const Gait& gait = gait_of(static_cast<int>(user[4]));
  const double phase = user[0] + (d->time - user[0]) * user[1];
  const double height = user[2] > 0 ? user[2] : kHeightQuadruped;
  const double heading_goal = user[3];

  const auto trunk = static_cast<std::size_t>(kBodyTrunk);
  const auto attitude = row<3, 3>(d->xmat, trunk);
  const auto head = row<3>(d->site_xpos, std::size_t{kSiteHead});
  Eigen::Matrix<double, 3, 4> feet;
  Eigen::Vector4d clearance = Eigen::Vector4d::Zero();
  for (std::size_t i = 0; i < kGaitFeet.size(); ++i) {
    const auto foot = static_cast<Eigen::Index>(i);
    feet.col(foot) =
        row<3>(d->geom_xpos, static_cast<std::size_t>(kGaitFeet.at(i).geom));
    const double step = step_height(gait, phase, gait.phase.at(i));
    if (step != 0) {
      clearance[foot] = feet(2, foot) - (ground_height(m, d, feet.col(foot)) +
                                         kFootRadius + step);
    }
  }
  const Eigen::Vector3d support = feet.rowwise().mean();
  const auto sensors = view<kNsensordataPlan>(d->sensordata);
  const Eigen::Vector2d capture =
      sensors.segment<2>(kAdrSubtreeCom) +
      std::sqrt(2 * height / 9.81) * sensors.segment<2>(kAdrSubtreeLinvel);
  const Ctrl posture =
      (view<kNq>(d->qpos) - view<kNq>(home_qpos(*m).data()))
          .tail<kNu>()
          .cwiseProduct(Eigen::Vector3d(2, 1, 1).replicate<4, 1>());

  // In kTerms order.
  view<kNr>(d->sensordata) <<  //
      attitude(2, 2) - 1,
      0, 0, row<3>(d->xipos, trunk).z() - support.z() - height,
      head.head<2>() - view<3>(d->mocap_pos).head<2>(), 0,  //
      clearance,                                            //
      capture - support.head<2>(),                          //
      2e-2 * view<kNu>(d->actuator_force),                  //
      posture,
      Eigen::Vector2d(attitude(0, 0), attitude(1, 0)).normalized() -
          Eigen::Vector2d(std::cos(heading_goal), std::sin(heading_goal)),
      sensors.segment<3>(kAdrSubtreeAngmom);
}

std::array<Term, kTerms.size()> gait_terms(int gait) {
  auto terms = kTerms;
  terms[0].weight = 1;  // Upright
  terms[1].weight = 1;  // Height
  terms[4].weight = gait_of(gait).balance;
  return terms;
}

double cost_value(const Residual& r, int gait) {
  double total = 0;
  each_term(r, gait, [&total](const Term& term, const auto& x, int /*at*/) {
    const double p2 = term.param * term.param;
    if (term.norm == Norm::kQuadratic) {
      total += term.weight * 0.5 * x.squaredNorm();
    } else if (term.norm == Norm::kL2) {
      total += term.weight * (std::sqrt(x.squaredNorm() + p2) - term.param);
    } else {
      total +=
          term.weight * ((x.array().square() + p2).sqrt() - term.param).sum();
    }
  });
  return total;
}

void cost_derivs(const Residual& r, int gait, Residual& g, ResidualHessian& H) {
  g.setZero();
  H.setZero();
  each_term(r, gait, [&](const Term& term, const auto& x, int at) {
    auto gx = g.segment(at, x.size());
    auto Hx = H.block(at, at, x.size(), x.size());
    const double p2 = term.param * term.param;
    if (term.norm == Norm::kQuadratic) {
      gx = term.weight * x;
      Hx.diagonal().setConstant(term.weight);
    } else if (term.norm == Norm::kL2) {
      const double s = std::sqrt(x.squaredNorm() + p2);
      gx = term.weight * x / s;
      Hx.diagonal().setConstant(term.weight / s);
      Hx -= gx.lazyProduct(gx.transpose()) / (term.weight * s);
    } else {
      const auto s = (x.array().square() + p2).sqrt().eval();
      gx = term.weight * x.array() / s;
      Hx.diagonal() = term.weight * p2 / s.cube();
    }
  });
}

}  // namespace legged
