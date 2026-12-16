#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <random>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <Eigen/Dense>

#include "dynamics.hpp"
#include "ilqr.hpp"
#include "model.hpp"
#include "task.hpp"

using legged::backward_pass;
using legged::Derivatives;
using legged::Gains;
using legged::kKnots;
using legged::KnotJacobian;
using legged::kNr;
using legged::kNu;
using legged::kNv;
using legged::kNx;
using legged::kPlanDt;
using legged::kTerms;
using legged::Mat;
using legged::Residual;
using legged::Trajectory;

namespace {

constexpr int kStand = 0;
constexpr int kEffortRow = 3 + 1 + 3 + 4 + 2;
constexpr int kPostureRow = kEffortRow + 12;

constexpr int kVel = kNv;
constexpr int kCtrl = kNx;  // a Jacobian's first control column
constexpr int kRes = kNx;   // and its first residual row

Mat<kNu, 2> symmetric_limits(double limit) {
  Mat<kNu, 2> range;
  range.col(0).setConstant(-limit);
  range.col(1).setConstant(limit);
  return range;
}

// Double integrators driven by the 12 controls. Each control has its own
// effort residual, so Quu is positive definite without damping; the random
// part of C couples the states.
struct LinearProblem {
  Derivatives deriv{};
  Trajectory nominal{};
};

std::unique_ptr<LinearProblem> linear_problem(unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> n01(0, 1);
  auto p = std::make_unique<LinearProblem>();
  const auto noise = [&] { return 0.1 * n01(rng); };
  for (std::size_t k = 0; k <= kKnots; ++k) {
    KnotJacobian& J = p->deriv.at(k);
    J.bottomLeftCorner<kNr, kNx>() = Mat<kNr, kNx>::NullaryExpr(noise);
    p->nominal.knot.at(k).r = Residual::NullaryExpr(noise);
    if (k == kKnots) {
      break;
    }
    J.topLeftCorner<kNx, kNx>().setIdentity();
    J.block<kNv, kNv>(0, kVel).diagonal().setConstant(kPlanDt);
    J.block<kNu, kNu>(kVel, kCtrl).diagonal().setConstant(10.0 * kPlanDt);
    J.block<kNu, kNu>(kRes + kEffortRow, kCtrl).setIdentity();
  }
  return p;
}

struct LinearRun {
  Eigen::MatrixXd du;        // kNu x kKnots, applied change of control
  Eigen::MatrixXd gradient;  // of the quadratic cost model in du, at du
};

// Runs du = k + K x from dx0 on the linear model, then takes the gradient of
// the total quadratic cost by the adjoint recursion.
LinearRun run_linear(const LinearProblem& p, const Gains& gains,
                     const Eigen::VectorXd& dx0) {
  LinearRun out{.du = Eigen::MatrixXd::Zero(kNu, kKnots),
                .gradient = Eigen::MatrixXd::Zero(kNu, kKnots)};
  std::array<Eigen::VectorXd, kKnots + 1> slope;
  Eigen::VectorXd z = Eigen::VectorXd::Zero(kNx + kNu);
  z.head(kNx) = dx0;
  for (std::size_t k = 0; k <= kKnots; ++k) {
    z.tail(kNu).setZero();
    if (k < kKnots) {
      const legged::Gain& gain = gains.at(k);
      z.tail(kNu) = gain.k + gain.K * z.head(kNx);
      out.du.col(static_cast<Eigen::Index>(k)) = z.tail(kNu);
    }
    const Eigen::VectorXd next = p.deriv.at(k) * z;
    Residual g;
    legged::ResidualHessian H;
    legged::cost_derivs(p.nominal.knot.at(k).r, kStand, g, H);
    slope.at(k) = g + H * next.tail(kNr);
    z.head(kNx) = next.head(kNx);
  }
  Eigen::VectorXd out_slope = Eigen::VectorXd::Zero(kNx + kNr);
  for (std::size_t k = kKnots + 1; k-- > 0;) {
    out_slope.tail(kNr) = slope.at(k);
    const Eigen::VectorXd adjoint = p.deriv.at(k).transpose() * out_slope;
    if (k < kKnots) {
      out.gradient.col(static_cast<Eigen::Index>(k)) = adjoint.tail(kNu);
    }
    out_slope.head(kNx) = adjoint.head(kNx);
  }
  return out;
}

// Counts the steps at the limit and checks that their gain rows are zero.
int limited_without_feedback(const Gains& gains, double limit) {
  int limited = 0;
  for (std::size_t k = 0; k < kKnots; ++k) {
    for (int i = 0; i < gains.at(k).k.size(); ++i) {
      if (std::abs(gains.at(k).k[i]) >= limit) {
        ++limited;
        CHECK((gains.at(k).K.row(i).array() == 0.0).all());
      }
    }
  }
  return limited;
}

}  // namespace

// k + K dx must minimise the quadratic model from any start, so the gradient
// in every control is zero along the closed loop from a random dx0.
TEST_CASE("backward_pass gives the optimal affine policy", "[lq]") {
  const auto p = linear_problem(7);
  auto gains = std::make_unique<Gains>();
  const auto range = symmetric_limits(std::numeric_limits<double>::max());
  REQUIRE(backward_pass(p->deriv, p->nominal, kStand, range, 0.0, *gains).ok);
  std::mt19937 rng(11);
  std::normal_distribution<double> n01(0, 1);
  const Eigen::VectorXd dx0 =
      Eigen::VectorXd::NullaryExpr(kNx, [&] { return 0.1 * n01(rng); });
  const LinearRun run = run_linear(*p, *gains, dx0);
  REQUIRE(run.du.cwiseAbs().maxCoeff() > 1e-3);
  CHECK(run.gradient.cwiseAbs().maxCoeff() <= 1e-10);
}

// With tight limits every step stays inside, and a control at its limit has no
// feedback.
TEST_CASE("backward_pass keeps controls inside their limits", "[lq]") {
  constexpr double kLimit = 1e-2;
  const auto p = linear_problem(7);
  auto gains = std::make_unique<Gains>();
  const auto range = symmetric_limits(kLimit);
  REQUIRE(backward_pass(p->deriv, p->nominal, kStand, range, 0.0, *gains).ok);
  CHECK(std::ranges::all_of(*gains, [](const legged::Gain& gain) {
    return gain.k.cwiseAbs().maxCoeff() <= kLimit;
  }));
  const int limited = limited_without_feedback(*gains, kLimit);
  CHECK(limited > 0);
  CHECK(std::cmp_less(limited, kKnots * kNu));
}

TEST_CASE("scalar decoupled K0", "[lq]") {
  Derivatives deriv{};
  const Trajectory nominal{};
  for (std::size_t k = 0; k < kKnots; ++k) {
    KnotJacobian& J = deriv.at(k);
    J.topLeftCorner<kNx, kNx>().setIdentity();
    J(0, 0) = 0.5;
    J(0, kCtrl) = 1.0;
    J(kRes + kPostureRow, 0) = 1.0;
    J.block<kNu, kNu>(kRes + kEffortRow, kCtrl).setIdentity();
  }

  Gains gains{};
  const auto range = symmetric_limits(std::numeric_limits<double>::max());
  REQUIRE(backward_pass(deriv, nominal, kStand, range, 0.0, gains).ok);

  const double qp = kTerms[6].weight;
  const double ru = kTerms[5].weight;
  const double a = 0.5;
  const double b = 1.0;
  double P = qp;
  double Kref = 0;
  for (std::size_t k = kKnots; k > 0; --k) {
    const double Qux = a * b * P;
    const double Quu = ru + b * b * P;
    Kref = -Qux / Quu;
    P = qp + a * a * P + Kref * Quu * Kref + 2.0 * Kref * Qux;
    (void)k;
  }
  CHECK(gains[0].K(0, 0) == Catch::Approx(Kref).margin(1e-9));
}