#include "ilqr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "lanes.hpp"
#include "model.hpp"
#include "policy.hpp"
#include "task.hpp"

namespace legged {

namespace {

double knot_time(double t0, std::size_t k) {
  return t0 + static_cast<double>(k) * kPlanDt;
}

void reset_to(const mjModel& m, mjData& d, const TaskParams& task,
              const State& x) {
  mj_resetData(&m, &d);
  task_write(task, d);
  mj_setState(&m, &d, x.data(), mjSTATE_PHYSICS);
}

// MuJoCo's forward differences of one step from d's state and control; at the
// terminal knot only the residual by the state. Centred differences fail once
// a foot is in contact.
void linearize(const mjModel& m, mjData& d, bool terminal, KnotJacobian& out) {
  Mat<kNx, kNx> A;
  Mat<kNx, kNu> B;
  Mat<kNsensordataPlan, kNx> C;
  Mat<kNsensordataPlan, kNu> D;
  if (terminal) {
    mjd_transitionFD(&m, &d, kFdEps, 0, nullptr, nullptr, C.data(), nullptr);
    out.bottomLeftCorner<kNr, kNx>() = C.topRows<kNr>();
    return;
  }
  mjd_transitionFD(&m, &d, kFdEps, 0, A.data(), B.data(), C.data(), D.data());
  out << A, B, C.topRows<kNr>(), D.topRows<kNr>();
}

// Differenced knots: every skip-th control knot from 0, the last control knot
// and the terminal knot. Returns their count.
std::size_t fd_knots(std::size_t skip,
                     std::array<std::size_t, kKnots + 1>& knots) {
  std::size_t n = 0;
  for (std::size_t k = 0; k < kKnots - 1; k += skip) {
    knots.at(n++) = k;
  }
  knots.at(n++) = kKnots - 1;
  knots.at(n++) = kKnots;
  return n;
}

// MJPC iLQG's schedule: rho *= rate, where repeated changes in one direction
// compound the rate.
void damping_scale(Damping& damping, double factor) {
  damping.rate = factor > 1.0 ? std::max(damping.rate * factor, factor)
                              : std::min(damping.rate * factor, factor);
  damping.rho = std::clamp(damping.rho * damping.rate, kRhoMin, kRhoMax);
}

// MJPC iLQG's thresholds on the step taken and on the actual over the
// predicted improvement.
void update_damping(Damping& damping, double improvement,
                    const BackwardResult& backward, double step) {
  const double expected = -step * (backward.dv1 + step * backward.dv2) + 1e-16;
  const double ratio = std::clamp(improvement / expected, 0.0, 2.0);
  if (ratio > 0.5 || step > 0.3) {
    damping_scale(damping, 1.0 / kRhoFactor);
  } else if (ratio < 0.1 || step < 0.06) {
    damping_scale(damping, kRhoFactor);
  }
}

// Raises rho and restarts the whole pass until every knot factorizes.
BackwardResult damped_backward(Solver& s) {
  const Mat<kNu, 2> range = view<kNu, 2>(s.model->actuator_ctrlrange);
  BackwardResult result{};
  for (std::size_t i = 0; i < kRhoTries && !result.ok; ++i) {
    if (i > 0) {
      damping_scale(s.damping, kRhoFactor);
    }
    result = backward_pass(s.deriv, s.nominal, s.task.gait, range,
                           s.damping.rho, s.gains);
  }
  if (!result.ok) {
    damping_scale(s.damping, kRhoFactor);
  }
  return result;
}

// The plan resampled on the knots of a solve at t0.
void shift(Solver& s, double t0) {
  s.warm.t0 = t0;
  for (std::size_t k = 0; k <= kKnots; ++k) {
    const PolicyKnot p = policy_at(*s.model, s.plan, knot_time(t0, k));
    s.warm.knot.at(k).x = p.x;
    s.warm.knot.at(k).u = p.u;
    s.warm_gains.at(k).K = p.K;
  }
}

// Rolls out ref at every scale and returns the cheapest. A tie goes to scale
// 0, then to the larger scale, as in MJPC. Its cost is infinite when all fail.
// The last `known` candidates are already in place.
std::size_t best_rollout(Solver& s, Lanes& lanes, const State& x0, double t0,
                         const Trajectory& ref, const Gains& gains,
                         const std::function<RollScale(double)>& scale,
                         std::size_t known) {
  const auto job = [&](std::size_t i, std::size_t lane) {
    rollout(*s.model, *s.data.at(lane), s.task, x0, t0, ref, gains,
            scale(kAlpha.at(i)), s.candidate.at(i));
  };
  lanes.run(mj_count(kLineSearch - known), std::cref(job));
  std::size_t best = kLineSearch - 1;
  for (std::size_t i = 0; i < kLineSearch - 1; ++i) {
    if (s.candidate.at(i).cost < s.candidate.at(best).cost) {
      best = i;
    }
  }
  return best;
}

}  // namespace

std::unique_ptr<Solver> solver_make(const mjModel& model) {
  mjcb_sensor = task_residuals;
  auto s = std::make_unique<Solver>();
  s->model = &model;
  for (std::size_t i = 0; i < kLanes; ++i) {
    s->owned.at(i) = data_make(model);
    s->data.at(i) = s->owned.at(i).get();
  }
  // Hold the home command until the first solve.
  for (PolicyKnot& knot : s->plan.knot) {
    knot.x[3] = 1.0;
    knot.u = view<kNu>(home_ctrl(model).data());
  }
  return s;
}

void rollout(const mjModel& m, mjData& d, const TaskParams& task,
             const State& x0, double t0, const Trajectory& ref,
             const Gains& gains, RollScale scale, Trajectory& out) {
  reset_to(m, d, task, x0);
  out.t0 = t0;
  out.cost = 0;
  for (std::size_t k = 0; k <= kKnots; ++k) {
    const TrajectoryKnot& from = ref.knot.at(k);
    TrajectoryKnot& to = out.knot.at(k);
    d.time = knot_time(t0, k);
    to.x = read_state(d);
    if (!to.x.allFinite()) {
      out.cost = std::numeric_limits<double>::infinity();
      return;
    }
    // Past the horizon the last command is held: a cleared one would be a
    // phantom load on the terminal cost, whose effort term is actuator force.
    if (k < kKnots) {
      const Gain& gain = gains.at(k);
      to.u = clamp_ctrl(
          m, from.u + scale.step * gain.k +
                 scale.feedback * (gain.K * state_diff(m, to.x, from.x)));
      view<kNu>(d.ctrl) = to.u;
    }
    // Each contact solve starts from the acceleration the step before it
    // left, the first from zero, as MJPC's rollouts do. The step's forward
    // pass leaves the residual of knot k in d; the terminal knot is not
    // stepped.
    to.warm = view<kNv>(d.qacc_warmstart);
    if (k < kKnots) {
      mj_step(&m, &d);
    } else {
      mj_forward(&m, &d);
    }
    to.r = view<kNr>(d.sensordata);
    out.cost += cost_value(to.r, task.gait) / static_cast<double>(kKnots + 1);
  }
}

void derivatives(const mjModel& m, std::span<mjData* const, kLanes> data,
                 Lanes& lanes, const TaskParams& task,
                 const Trajectory& nominal, Derivatives& out, int skip) {
  if (skip < 1) {
    throw std::invalid_argument("derivatives: skip < 1");
  }
  std::array<std::size_t, kKnots + 1> knots{};
  const std::size_t n = fd_knots(static_cast<std::size_t>(skip), knots);
  const auto job = [&](std::size_t i, std::size_t lane) {
    const std::size_t k = knots.at(i);
    const TrajectoryKnot& at = nominal.knot.at(k);
    mjData& d = *data[lane];
    reset_to(m, d, task, at.x);
    d.time = knot_time(nominal.t0, k);
    view<kNu>(d.ctrl) = nominal.knot.at(std::min(k, kKnots - 1)).u;
    view<kNv>(d.qacc_warmstart) = at.warm;
    linearize(m, d, k == kKnots, out.at(k));
  };
  lanes.run(mj_count(n), std::cref(job));
  // The knots between are linear in the knot index.
  for (std::size_t j = 0; j + 2 < n; ++j) {
    const std::size_t a = knots.at(j);
    const std::size_t b = knots.at(j + 1);
    for (std::size_t k = a + 1; k < b; ++k) {
      const double w = static_cast<double>(k - a) / static_cast<double>(b - a);
      out.at(k) = (1.0 - w) * out.at(a) + w * out.at(b);
    }
  }
}

SolveStats solve(Solver& s, Lanes& lanes, const State& x0, double t0) {
  if (t0 < s.plan.t0) {
    throw std::invalid_argument("solve: clock went backwards");
  }
  shift(s, t0);
  const std::size_t replay = best_rollout(
      s, lanes, x0, t0, s.warm, s.warm_gains,
      [](double a) { return RollScale{.step = 0.0, .feedback = a}; }, 0);
  SolveStats stats{};
  if (!std::isfinite(s.candidate.at(replay).cost)) {
    stats.rollout_failed = true;
    return stats;
  }
  s.nominal = s.candidate.at(replay);
  derivatives(*s.model, s.data, lanes, s.task, s.nominal, s.deriv,
              s.deriv_skip);
  const BackwardResult backward = damped_backward(s);
  stats.backward_failed = !backward.ok;
  if (backward.ok) {
    // Step 0 repeats the nominal.
    s.candidate.back() = s.nominal;
    const std::size_t best = best_rollout(
        s, lanes, x0, t0, s.nominal, s.gains,
        [](double a) { return RollScale{.step = a, .feedback = 1.0}; }, 1);
    stats.alpha = kAlpha.at(best);
    update_damping(s.damping, s.nominal.cost - s.candidate.at(best).cost,
                   backward, stats.alpha);
    ++s.plan.seq;
    s.plan.t0 = t0;
    for (std::size_t k = 0; k <= kKnots; ++k) {
      const std::size_t held = std::min(k, kKnots - 1);
      const Gain& gain = s.gains.at(held);
      s.plan.knot.at(k) = {
          .x = s.nominal.knot.at(k).x,
          .u = s.nominal.knot.at(held).u + stats.alpha * gain.k,
          .K = gain.K};
    }
    s.nominal = s.candidate.at(best);
  }
  stats.cost = s.nominal.cost;
  stats.rho = s.damping.rho;
  return stats;
}

}  // namespace legged
