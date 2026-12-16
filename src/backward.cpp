#include <array>
#include <cstddef>
#include <span>

#include <Eigen/Core>
#include <mujoco/mujoco.h>

#include "dynamics.hpp"
#include "ilqr.hpp"
#include "model.hpp"
#include "task.hpp"

namespace legged {

namespace {

// Second-order model of the cost from one knot on, in (state, control).
struct Quadratic {
  Mat<kNx + kNu> g;
  Mat<kNx + kNu, kNx + kNu> H;
};

// The knot's own Gauss-Newton cost, scaled by 1 / (kKnots + 1) so the sum over
// knots is Trajectory::cost, plus the value (vx, vxx) of the state it leads to.
Quadratic expand(const KnotJacobian& J, const Residual& r, int gait,
                 const Tangent& vx, const Mat<kNx, kNx>& vxx) {
  Mat<kNx + kNr> slope;
  KnotJacobian HJ;
  slope.head<kNx>() = vx;
  HJ.topRows<kNx>().noalias() = vxx * J.topRows<kNx>();
  Residual g;
  ResidualHessian H;
  cost_derivs(r, gait, g, H);
  slope.tail<kNr>() = g / static_cast<double>(kKnots + 1);
  H /= static_cast<double>(kKnots + 1);
  // H is zero off its terms' diagonal blocks.
  int at = 0;
  for (const Term& term : kTerms) {
    const int n = mj_count(term.dim);
    const int row = mj_count(kNx) + at;
    HJ.middleRows(row, n).noalias() =
        H.block(at, at, n, n).lazyProduct(J.middleRows(row, n));
    at += n;
  }
  return {.g = J.transpose() * slope, .H = J.transpose() * HJ};
}

// min 0.5 k' Quu k + Qu' k with u + k in ctrlrange, and the gain of the
// controls left free. False when Quu is not positive definite.
bool solve_knot(const Mat<kNu, kNu>& Quu, const Ctrl& Qu, const GainMatrix& Qux,
                const Ctrl& u, const Mat<kNu, 2>& ctrlrange, Gain& out) {
  const Ctrl low = ctrlrange.col(0) - u;
  const Ctrl high = ctrlrange.col(1) - u;
  // mju_boxQP: the factor of the free block needs n * (n + 7), free holds the
  // indices of the free controls.
  std::array<double, kNu*(kNu + 7)> factor{};
  std::array<int, kNu> free{};
  out.k.setZero();
  out.K.setZero();
  const int n = mju_boxQP(out.k.data(), factor.data(), free.data(), Quu.data(),
                          Qu.data(), mj_count(kNu), low.data(), high.data());
  if (n < 0) {
    return false;
  }
  const auto rows = std::span(free).first(static_cast<std::size_t>(n));
  const Eigen::Map<const Mat<Eigen::Dynamic, Eigen::Dynamic>> L(factor.data(),
                                                                n, n);
  const Eigen::Matrix<double, Eigen::Dynamic, kNx, 0, kNu, kNx> half =
      L.triangularView<Eigen::Lower>().solve(Qux(rows, Eigen::all));
  out.K(rows, Eigen::all) =
      -L.triangularView<Eigen::Lower>().transpose().solve(half);
  return true;
}

}  // namespace

BackwardResult backward_pass(const Derivatives& deriv,
                             const Trajectory& nominal, int gait,
                             const Mat<kNu, 2>& ctrlrange, double rho,
                             Gains& gains) {
  BackwardResult result{.ok = false, .dv1 = 0.0, .dv2 = 0.0};
  Tangent vx = Tangent::Zero();
  Mat<kNx, kNx> vxx = Mat<kNx, kNx>::Zero();
  const Quadratic last =
      expand(deriv.back(), nominal.knot.back().r, gait, vx, vxx);
  vx = last.g.head<kNx>();
  vxx = last.H.topLeftCorner<kNx, kNx>();

  for (std::size_t i = kKnots; i-- > 0;) {
    const TrajectoryKnot& knot = nominal.knot.at(i);
    const Quadratic Q = expand(deriv.at(i), knot.r, gait, vx, vxx);
    const Ctrl Qu = Q.g.tail<kNu>();
    const Mat<kNu, kNu> Quu = Q.H.bottomRightCorner<kNu, kNu>();
    const GainMatrix Qux = Q.H.bottomLeftCorner<kNu, kNx>();

    Mat<kNu, kNu> damped = Quu;
    damped.diagonal().array() += rho;
    if (!solve_knot(damped, Qu, Qux, knot.u, ctrlrange, gains.at(i))) {
      return result;
    }
    const auto& [K, k] = gains.at(i);

    // The undamped Quu: rho limits the step, it is not part of the cost.
    result.dv1 += k.dot(Qu);
    result.dv2 += 0.5 * k.dot(Quu * k);
    vx = Q.g.head<kNx>() + K.transpose() * (Quu * k + Qu) + Qux.transpose() * k;
    const GainMatrix half = 0.5 * Quu * K + Qux;
    const Mat<kNx, kNx> full =
        0.5 * Q.H.topLeftCorner<kNx, kNx>() + K.transpose() * half;
    vxx = full + full.transpose();
  }
  result.ok = true;
  return result;
}

}  // namespace legged
