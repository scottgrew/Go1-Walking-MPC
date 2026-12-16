#include "policy.hpp"

#include <algorithm>
#include <cstddef>

#include <mujoco/mujoco.h>

#include "model.hpp"

namespace legged {

Tangent state_diff(const mjModel& m, const State& x, const State& xbar) {
  Tangent dx;
  // mj_differentiatePos(out, dt, from, to) gives to - from.
  mj_differentiatePos(&m, dx.data(), 1.0, xbar.data(), x.data());
  dx.tail<kNv>() = (x - xbar).tail<kNv>();
  return dx;
}

PolicyKnot policy_at(const mjModel& m, const Plan& plan, double t) {
  const double at =
      std::clamp((t - plan.t0) / kPlanDt, 0.0, static_cast<double>(kKnots));
  const auto k = std::min(static_cast<std::size_t>(at), kKnots - 1);
  const double w = at - static_cast<double>(k);
  const PolicyKnot& a = plan.knot.at(k);
  const PolicyKnot& b = plan.knot.at(k + 1);
  PolicyKnot out{.x = (1.0 - w) * a.x + w * b.x,
                 .u = (1.0 - w) * a.u + w * b.u,
                 .K = (1.0 - w) * a.K + w * b.K};
  const Tangent step = state_diff(m, b.x, a.x);
  out.x.head<kNq>() = a.x.head<kNq>();
  mj_integratePos(&m, out.x.data(), step.data(), w);
  return out;
}

Ctrl clamp_ctrl(const mjModel& m, const Ctrl& u) {
  const auto range = view<kNu, 2>(m.actuator_ctrlrange);
  return u.cwiseMax(range.col(0)).cwiseMin(range.col(1));
}

FeedbackMode feedback(const mjModel& m, const Plan* plan, double t,
                      const State& x, const Ctrl& fallback_q, Ctrl& u_out) {
  if (plan == nullptr || t - plan->t0 > kMaxPlanAge) {
    u_out = fallback_q;
    return FeedbackMode::kFallback;
  }
  const PolicyKnot now = policy_at(m, *plan, t);
  u_out = now.u;
  if (t >= plan->t0 + static_cast<double>(kKnots - 1) * kPlanDt) {
    return FeedbackMode::kHoldLast;
  }
  u_out = clamp_ctrl(m, now.u + now.K * state_diff(m, x, now.x));
  return FeedbackMode::kTrack;
}

}  // namespace legged
