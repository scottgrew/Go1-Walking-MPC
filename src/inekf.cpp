#include "estimate.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

#include <Eigen/Dense>

#include "model.hpp"
#include "msg.hpp"

namespace legged {

namespace {

constexpr double kMaxStepAngle = 1.0;
constexpr double kSeriesEnd = 1e-18;
constexpr double kQuatNormMin = 1e-12;

using MatP = Mat<kInekfDim, kInekfDim>;

Mat3 skew(const Vec3& v) {
  Mat3 s;
  s << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return s;
}

Vec3 vec3(const std::array<float, 3>& a) {
  return Eigen::Map<const Eigen::Vector3f>(a.data()).cast<double>();
}

// Hartley (48): Gamma_m(phi) = sum_n [phi]x^n / (n + m)!, summed until the
// next term is below kSeriesEnd.
Mat3 gamma(int m, const Vec3& phi) {
  const Mat3 k = skew(phi);
  Mat3 term = Mat3::Identity() / std::tgamma(m + 1);
  Mat3 sum = term;
  for (int n = 1; term.squaredNorm() > kSeriesEnd * kSeriesEnd; ++n) {
    term = term * k / (n + m);
    sum += term;
  }
  return sum;
}

// Foot i's column of X, and its first row in the error.
Eigen::Index foot_col(std::size_t i) {
  return static_cast<Eigen::Index>(5 + i);
}
Eigen::Index foot_at(std::size_t i) {
  return static_cast<Eigen::Index>(kD + 3 * i);
}

void drop_foot(InekfState& s, std::size_t i) {
  s.P.middleRows<3>(foot_at(i)).setZero();
  s.P.middleCols<3>(foot_at(i)).setZero();
  s.X.col(foot_col(i)).setZero();
  s.contact.at(i) = false;
}

// Encoder noise of a foot's position, in world.
Mat3 foot_noise(const InekfState& s, const Leg& leg, const InekfConfig& cfg) {
  const Mat3 j = s.R() * leg.J * cfg.noise.encoder;
  return j * j.transpose();
}

// Hartley (31)-(32): the new foot's error is that of p plus encoder noise.
void add_foot(InekfState& s, std::size_t i, const Leg& leg,
              const InekfConfig& cfg) {
  const Eigen::Index at = foot_at(i);
  s.X.col(foot_col(i)) = s.p() + s.R() * leg.p;
  s.P.middleRows<3>(at) = s.P.middleRows<3>(kP).eval();
  s.P.middleCols<3>(at) = s.P.middleCols<3>(kP).eval();
  s.P.block<3, 3>(at, at) += foot_noise(s, leg, cfg);
  s.contact.at(i) = true;
}

// A measurement y = H xi + noise(N): gain, the retraction X <- exp(K y) X, and
// P - K (H P), which equals the Joseph form at the optimal gain. False, and s
// untouched, if H P H^T + N is not positive definite.
template <int M>
bool update(InekfState& s, const Mat<M, kInekfDim>& H, const Mat<M>& y,
            const Eigen::Matrix<double, M, M>& N) {
  const Mat<M, kInekfDim> HP = H * s.P;
  const Eigen::LLT<Eigen::Matrix<double, M, M>> S(HP * H.transpose() + N);
  if (S.info() != Eigen::Success) {
    return false;
  }
  const Mat<kInekfDim, M> K = S.solve(HP).transpose();
  const Mat<kInekfDim> xi = K * y;
  const Mat3 turn = gamma(0, xi.segment<3>(kPhi));
  const Mat3 shift = gamma(1, xi.segment<3>(kPhi));
  const Eigen::Matrix<double, 3, 2 + kFeet> moved =
      turn * s.X.rightCols<2 + kFeet>() +
      shift * xi.segment<3 * (2 + kFeet)>(kV).reshaped<Eigen::ColMajor>(
                  3, 2 + kFeet);
  s.X << Eigen::Quaterniond(Mat3(turn * s.R())).normalized().toRotationMatrix(),
      moved;
  s.bg += xi.segment<3>(kBg);
  s.ba += xi.segment<3>(kBa);
  const MatP next = s.P - K * HP;
  s.P = 0.5 * (next + next.transpose());
  return true;
}

// Hartley (66): foot i seen at R leg.p from the trunk.
bool update_foot(InekfState& s, std::size_t i, const Leg& leg,
                 const InekfConfig& cfg) {
  Mat<3, kInekfDim> H = Mat<3, kInekfDim>::Zero();
  H.middleCols<3>(kP) = -Mat3::Identity();
  H.middleCols<3>(foot_at(i)) = Mat3::Identity();
  const Vec3 y = s.p() + s.R() * leg.p - s.X.col(foot_col(i));
  return update<3>(s, H, y, foot_noise(s, leg, cfg));
}

// Known ground height of the feet in contact. The filter's correction is
// X <- exp(delta) X_hat, so to first order d = d_hat + phi x d_hat + xi_d.
// The known height then gives h = d_hat_z + phi . (d_hat x e_z) + xi_d,z.
// One height measurement per tick, from the mean over the feet updated this
// tick. Per-foot heights would also measure tilt through the lever arms; the
// load-dependent sink makes that tilt wrong by about 3e-4 rad, and gravity
// already observes tilt.
bool update_ground(InekfState& s, const std::array<bool, kFeet>& updated,
                   const LowState& low, const GroundContact& g) {
  Mat<1, kInekfDim> H = Mat<1, kInekfDim>::Zero();
  Mat<1> y = Mat<1>::Zero();
  double n = 0.0;
  for (std::size_t i = 0; i < kFeet; ++i) {
    if (updated.at(i)) {
      const Vec3 d = s.X.col(foot_col(i));
      H.segment<3>(kPhi) += d.cross(Vec3::UnitZ()).transpose();
      H[foot_at(i) + 2] = 1.0;
      y[0] += g.height - d.z() +
              g.compliance * static_cast<double>(low.foot_force.at(i));
      n += 1.0;
    }
  }
  return n == 0.0 || update<1>(s, H / n, y / n, Mat<1>::Constant(g.sd * g.sd));
}

}  // namespace

bool inekf_init(InekfState& s, const State& x0, const InekfConfig& cfg) {
  const Eigen::Quaterniond q(x0[3], x0[4], x0[5], x0[6]);
  if (!q.coeffs().allFinite() || q.norm() < kQuatNormMin) {
    return false;
  }
  s = {};
  s.X.leftCols<3>() = q.normalized().toRotationMatrix();
  s.X.col(3) = x0.segment<3>(kNq);
  s.X.col(4) = x0.head<3>();
  s.loaded_for.fill(std::numeric_limits<double>::infinity());
  const auto set = [&s](Eigen::Index at, double sd) {
    s.P.diagonal().segment<3>(at).setConstant(sd * sd);
  };
  set(kPhi, cfg.init.phi);
  set(kV, cfg.init.v);
  set(kP, cfg.init.p);
  set(kBg, cfg.init.bg);
  set(kBa, cfg.init.ba);
  return true;
}

bool inekf_propagate(InekfState& s, const Imu& imu, double dt,
                     const InekfConfig& cfg, const FootSpin& spin) {
  const Vec3 w = vec3(imu.gyroscope) - s.bg;
  const Vec3 a = vec3(imu.accelerometer) - s.ba;
  if (!std::isfinite(dt) || dt <= 0.0 || !w.allFinite() || !a.allFinite() ||
      (w * dt).norm() > kMaxStepAngle) {
    return false;
  }
  const Vec3& g = cfg.gravity;
  const Mat3 R = s.R();
  const Mat3 rg1 = R * gamma(1, w * dt) * dt;
  const Mat3 g2 = gamma(2, w * dt) * dt * dt;
  // The error rows of the columns v, p and the feet of X.
  const auto each_col = [&s](auto f) {
    for (Eigen::Index c = 3; c < s.X.cols(); ++c) {
      f(3 * (c - 2), skew(s.X.col(c)));
    }
  };

  // Noise over the step at the state before it, Hartley (28): the gyro's
  // enters through Ad_X, the rest on the diagonal. R Cov R^T = Cov for the
  // isotropic ones.
  Mat<kInekfDim, 3> turn = Mat<kInekfDim, 3>::Zero();
  turn.topRows<3>() = R;
  each_col(
      [&](Eigen::Index at, const Mat3& x) { turn.middleRows<3>(at) = x * R; });
  const InekfNoise& noise = cfg.noise;
  const auto walk = [&](Eigen::Index at, double density) {
    s.P.diagonal().segment<3>(at).array() += density * density * dt;
  };
  walk(kV, noise.accel);
  walk(kBg, noise.gyro_bias);
  walk(kBa, noise.accel_bias);
  const Mat3 slide =
      R * Vec3(noise.foot_slip, noise.foot_slip, noise.foot_sink).asDiagonal();
  for (std::size_t i = 0; i < kFeet; ++i) {
    if (s.contact.at(i)) {
      s.P.block<3, 3>(foot_at(i), foot_at(i)) += slide * slide.transpose() * dt;
    }
  }

  s.X.col(4) += s.v() * dt + 0.5 * g * dt * dt + R * g2 * a;
  s.X.col(3) += g * dt + rg1 * a;
  s.X.leftCols<3>() = R * gamma(0, w * dt);

  // Hartley (58). The state blocks are constant apart from gravity; the bias
  // columns carry R, with the first terms of Psi1 and Psi2, (56) and (57).
  MatP Phi = MatP::Identity();
  Phi.block<3, 3>(kV, kPhi) = skew(g) * dt;
  Phi.block<3, 3>(kP, kPhi) = 0.5 * skew(g) * dt * dt;
  Phi.block<3, 3>(kP, kV) = Mat3::Identity() * dt;
  Phi.block<3, 3>(kPhi, kBg) = -rg1;
  each_col([&](Eigen::Index at, const Mat3& x) {
    Phi.block<3, 3>(at, kBg) = -x * rg1;
  });
  Phi.block<3, 3>(kV, kBg) += R * skew(a) * g2.transpose();
  Phi.block<3, 3>(kP, kBg) += R * skew(a) * gamma(3, -w * dt) * dt * dt * dt;
  Phi.block<3, 3>(kV, kBa) = -rg1;
  Phi.block<3, 3>(kP, kBa) = -R * g2;
  for (std::size_t i = 0; i < kFeet; ++i) {
    if (s.contact.at(i)) {
      const Vec3 rate = R * (w + spin.at(i));
      s.X.col(foot_col(i)) += rate.cross(Vec3(0.0, 0.0, cfg.roll_arm)) * dt;
    }
  }

  const MatP prior =
      s.P + turn * turn.transpose() * (noise.gyro * noise.gyro * dt);
  const MatP next = Phi * prior * Phi.transpose();
  s.P = 0.5 * (next + next.transpose());
  s.loaded_for.array() += dt;
  return true;
}

bool inekf_correct(InekfState& s, const LowState& low, const Legs& legs,
                   const InekfConfig& cfg) {
  bool ok = true;
  std::array<bool, kFeet> updated{};
  for (std::size_t i = 0; i < kFeet; ++i) {
    double& loaded_for = s.loaded_for[static_cast<Eigen::Index>(i)];
    const bool loaded =
        static_cast<double>(low.foot_force.at(i)) > cfg.contact_force &&
        std::isfinite(low.motor.at(3 * i).q + low.motor.at(3 * i + 1).q +
                      low.motor.at(3 * i + 2).q);
    if (!loaded) {
      loaded_for = 0.0;
    }
    const bool in = loaded && loaded_for >= cfg.contact_settle;
    if (in && s.contact.at(i)) {
      updated.at(i) = update_foot(s, i, legs.at(i), cfg);
      ok = ok && updated.at(i);
    } else if (in) {
      add_foot(s, i, legs.at(i), cfg);
    } else if (s.contact.at(i)) {
      drop_foot(s, i);
    }
  }
  return (!cfg.ground || update_ground(s, updated, low, *cfg.ground)) && ok;
}

State inekf_output(const InekfState& s, const LowState& low) {
  Eigen::Quaterniond q(s.R());
  q.normalize();
  if (q.w() < 0.0) {
    q.coeffs() *= -1.0;
  }
  const JointReadings joints = joint_readings(low);
  State x;
  x << s.p(), q.w(), q.vec(), joints.q, s.v(), vec3(low.imu.gyroscope) - s.bg,
      joints.dq;
  return x;
}

}  // namespace legged
