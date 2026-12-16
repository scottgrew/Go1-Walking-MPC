#include "dynamics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "model.hpp"
#include "policy.hpp"
#include "task.hpp"

namespace legged {

namespace {

// Slope of the line search, relative to its start, that ends it.
constexpr double kSlopeTol = 0.1;
constexpr int kSlopeTries = 20;
// Gradient left by a derivative's frozen step, relative to its start, above
// which the Hessian is rebuilt.
constexpr double kKinkTol = 1e-4;

using Factor = Eigen::LLT<Eigen::Matrix<double, kNv, kNv>>;

auto constraint_rows(const mjData& d) {
  return Eigen::Map<const Mat<Eigen::Dynamic, kNv>>(d.efc_J, d.nefc, kNv);
}

// Everything in the forward dynamics before the contact problem, from the
// first stage that changed, and the residual.
void unconstrained(const mjModel& m, mjData& d, mjtStage unchanged) {
  if (unchanged < mjSTAGE_POS) {
    mj_fwdPosition(&m, &d);
    mj_sensorPos(&m, &d);
  }
  if (unchanged < mjSTAGE_VEL) {
    mj_fwdVelocity(&m, &d);
    mj_sensorVel(&m, &d);
  }
  mj_fwdActuation(&m, &d);
  mj_fwdAcceleration(&m, &d);
  task_residuals(&m, &d, mjSTAGE_ACC);
}

// The contact problem is to minimise, over the acceleration a, the convex
//   |a - a_smooth|_M^2 / 2 + s(J a - a_ref).
// Returns its value at a and writes its gradient; leaves the contact forces,
// and the curvature of s, for a in d.
double contact_cost(const mjModel& m, mjData& d, const Accel& a, Accel& grad) {
  // efc_b is a row vector only MuJoCo's dual solvers use.
  Eigen::Map<Eigen::VectorXd> rows(d.efc_b, d.nefc);
  rows.noalias() = constraint_rows(d) * a;
  rows -= Eigen::Map<const Eigen::VectorXd>(d.efc_aref, d.nefc);
  double cost = 0.0;
  mj_constraintUpdate(&m, &d, rows.data(), &cost, /*flg_coneHessian=*/1);
  mj_mulM(&m, &d, grad.data(), a.data());
  grad -= view<kNv>(d.qfrc_smooth);
  cost += 0.5 * grad.dot(a - view<kNv>(d.qacc_smooth));
  grad -= view<kNv>(d.qfrc_constraint);
  return cost;
}

// Cholesky factor of the Hessian M + J^T s'' J where contact_cost was last
// evaluated. Building it costs less than MuJoCo's rank-1 updates, one per
// contact direction.
Factor contact_hessian(const mjModel& m, const mjData& d) {
  Mat<kNv, kNv> H;
  mj_fullM(&m, H.data(), d.qM);
  const auto J = constraint_rows(d);
  const auto state = mj_array(d.efc_state, d.nefc);
  for (int i = 0; i < d.nefc; ++i) {
    const auto at = static_cast<std::size_t>(i);
    if (state[at] == mjCNSTRSTATE_QUADRATIC) {
      const Accel r = J.row(i);
      H.noalias() += mj_array(d.efc_D, d.nefc)[at] * r * r.transpose();
    } else if (state[at] == mjCNSTRSTATE_CONE) {
      const auto id = static_cast<std::size_t>(mj_array(d.efc_id, d.nefc)[at]);
      const mjContact& c = mj_array(d.contact, d.ncon)[id];
      Eigen::Matrix<double, kNv, Eigen::Dynamic, 0, kNv, 6> JtH(kNv, c.dim);
      JtH.noalias() =
          J.middleRows(i, c.dim).transpose() *
          Eigen::Map<const Eigen::MatrixXd>(std::data(c.H), c.dim, c.dim);
      H.noalias() += JtH * J.middleRows(i, c.dim);
      i += c.dim - 1;
    }
  }
  return Factor(H);
}

// Newton's method with a line search on the slope, to MuJoCo's tolerance.
void solve_contacts(const mjModel& m, mjData& d) {
  const double scale = 1.0 / (m.stat.meaninertia * static_cast<double>(kNv));
  Accel a = view<kNv>(d.qacc_smooth);
  Accel grad;
  const double smooth_cost = contact_cost(m, d, a, grad);
  double cost = contact_cost(m, d, view<kNv>(d.qacc_warmstart), grad);
  if (cost < smooth_cost) {
    a = view<kNv>(d.qacc_warmstart);
  } else {
    cost = contact_cost(m, d, a, grad);
  }
  for (int i = 0; i < m.opt.iterations; ++i) {
    if (scale * grad.norm() < m.opt.tolerance) {
      break;
    }
    const Accel step = -contact_hessian(m, d).solve(grad);
    const double slope0 = step.dot(grad);
    double low = 0.0;
    double slope_low = slope0;
    double high = 0.0;  // 0 until a point past the minimum is known
    double slope_high = 0.0;
    double length = 1.0;
    double next = contact_cost(m, d, a + step, grad);
    for (int j = 0; j < kSlopeTries; ++j) {
      const double slope = step.dot(grad);
      if (std::abs(slope) <= -kSlopeTol * slope0 || (slope < 0 && high == 0)) {
        break;
      }
      (slope < 0 ? low : high) = length;
      (slope < 0 ? slope_low : slope_high) = slope;
      const double secant = slope_low / (slope_low - slope_high);
      length = low + (high - low) * std::clamp(secant, 0.1, 0.9);
      next = contact_cost(m, d, a + length * step, grad);
    }
    const double gain = cost - next;
    if (gain < 0) {
      contact_cost(m, d, a, grad);
      break;
    }
    a += length * step;
    cost = next;
    if (scale * gain < m.opt.tolerance) {
      break;
    }
  }
  view<kNv>(d.qacc) = a;
}

}  // namespace

void forward(const mjModel& m, mjData& d) {
  unconstrained(m, d, mjSTAGE_NONE);
  solve_contacts(m, d);
}

// Every perturbed contact problem differs from the first by kFdEps, so by the
// implicit function theorem one Newton step from the first solution, with the
// first Hessian, solves it to order kFdEps^2.
void linearize(const mjModel& m, mjData& d, bool terminal, KnotJacobian& out) {
  forward(m, d);
  const Accel a0 = view<kNv>(d.qacc);
  // Not zero: the solve stops at a tolerance. Over kFdEps the remainder would
  // outweigh the derivative, so each column is measured against it.
  Accel grad0;
  contact_cost(m, d, a0, grad0);
  const Factor hessian = contact_hessian(m, d);
  const double t0 = d.time;
  const State x0 = read_state(d);
  const Ctrl u0 = view<kNu>(d.ctrl);
  const Residual r0 = view<kNr>(d.sensordata);

  // The state after a step under acceleration a and the forces that balance it.
  const auto step = [&](const Accel& a) {
    view<kNv>(d.qacc) = a;
    mj_mulM(&m, &d, d.qfrc_constraint, a.data());
    view<kNv>(d.qfrc_constraint) -= view<kNv>(d.qfrc_smooth);
    mj_Euler(&m, &d);
    return read_state(d);
  };
  const auto perturbed_accel = [&] {
    Accel grad;
    contact_cost(m, d, a0, grad);
    grad -= grad0;
    const double done = kKinkTol * std::max(grad.norm(), kFdEps);
    Accel a = a0 - hessian.solve(grad);
    // A contact made or lost inside the nudge is not in the first Hessian.
    for (int i = 0; i < m.opt.iterations; ++i) {
      contact_cost(m, d, a, grad);
      grad -= grad0;
      if (grad.norm() <= done) {
        break;
      }
      a -= contact_hessian(m, d).solve(grad);
    }
    return a;
  };
  const State next0 = terminal ? x0 : step(a0);

  // Controls, then velocities, then positions: each spares the stages before
  // it, which still hold their values at x0.
  constexpr Eigen::Index kVel = kNv;
  constexpr Eigen::Index kCtrl = kNx;
  for (Eigen::Index i = terminal ? kCtrl : out.cols(); i-- > 0;) {
    view<kNq>(d.qpos) = x0.head<kNq>();
    view<kNv>(d.qvel) = x0.tail<kNv>();
    view<kNu>(d.ctrl) = u0;
    d.time = t0;
    double eps = kFdEps;
    if (i >= kCtrl) {
      double& u = view<kNu>(d.ctrl)[i - kCtrl];
      if (u + eps > view<kNu, 2>(m.actuator_ctrlrange)(i - kCtrl, 1)) {
        eps = -eps;
      }
      u += eps;
      unconstrained(m, d, mjSTAGE_VEL);
    } else if (i >= kVel) {
      view<kNv>(d.qvel)[i - kVel] += eps;
      unconstrained(m, d, mjSTAGE_POS);
    } else {
      const Accel nudge = Accel::Unit(i);
      mj_integratePos(&m, d.qpos, nudge.data(), eps);
      unconstrained(m, d, mjSTAGE_NONE);
    }
    out.col(i).tail<kNr>() = (view<kNr>(d.sensordata) - r0) / eps;
    if (!terminal) {
      out.col(i).head<kNx>() =
          state_diff(m, step(perturbed_accel()), next0) / eps;
    }
  }
}

}  // namespace legged
