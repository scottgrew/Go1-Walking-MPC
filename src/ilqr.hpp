#pragma once

#include <array>
#include <memory>
#include <span>

#include "lanes.hpp"
#include "model.hpp"
#include "policy.hpp"
#include "mujoco_fwd.hpp"
#include "task.hpp"

namespace legged {

struct TrajectoryKnot {
  State x;
  Accel warm;  // the acceleration its contact solve started from
  Ctrl u;      // the terminal knot's is unused
  Residual r;
};

// cost is the mean over the kKnots + 1 knots, as MJPC's total_return.
struct Trajectory {
  Knots<TrajectoryKnot> knot{};
  double t0{};
  double cost{};
};

// Derivative of one knot, (next state, residual) by (state, control).
using KnotJacobian = Mat<kNx + kNr, kNx + kNu>;
using Derivatives = Knots<KnotJacobian>;

struct Gain {
  GainMatrix K;
  Ctrl k;
};
using Gains = Knots<Gain>;  // the terminal one is unused

// Control regularization and the rate it last changed at (MJPC iLQG).
struct Damping {
  double rho;
  double rate;
};

// What a rollout adds to the reference controls: step * k + feedback * K dx.
struct RollScale {
  double step;
  double feedback;
};

// ok is false when a knot's regularized Quu is not positive definite. The
// predicted cost change of step a is a * dv1 + a^2 * dv2.
struct BackwardResult {
  bool ok;
  double dv1;
  double dv2;
};

struct Solver {
  const mjModel* model{};
  std::array<DataPtr, kLanes> owned;
  std::array<mjData*, kLanes> data{};  // owned's
  Trajectory nominal{};
  Trajectory warm{};
  Gains warm_gains{};
  std::array<Trajectory, kLineSearch> candidate{};
  Derivatives deriv{};
  Gains gains{};
  // The last solve's policy: the replayed trajectory's states, its controls
  // plus the chosen step, and K. Feedback stays separate so the next replay
  // can scale it.
  Plan plan{};
  Damping damping{.rho = kRhoInit, .rate = 1.0};
  TaskParams task{};
  // Finite differences at every deriv_skip-th knot, the rest interpolated
  // (MJPC iLQG's skip option); 1 differences every knot.
  int deriv_skip = 1;
};

struct SolveStats {
  double cost;
  double alpha;
  double rho;
  bool rollout_failed;
  bool backward_failed;
};

// Sets MuJoCo's sensor callback to the task residual. The callback is one
// process-wide pointer that every step of a model with a user sensor reads, so
// call this before any planner thread starts.
std::unique_ptr<Solver> solver_make(const mjModel& model);
void rollout(const mjModel& m, mjData& d, const TaskParams& task,
             const State& x0, double t0, const Trajectory& ref,
             const Gains& gains, RollScale scale, Trajectory& out);
void derivatives(const mjModel& m, std::span<mjData* const, kLanes> data,
                 Lanes& lanes, const TaskParams& task,
                 const Trajectory& nominal, Derivatives& out, int skip);
// Riccati recursion with the controls nominal.u + du kept in ctrlrange (lower
// and upper, one actuator a row) by a box QP at each knot. A control at its
// limit gets a zero gain row.
BackwardResult backward_pass(const Derivatives& deriv,
                             const Trajectory& nominal, int gait,
                             const Mat<kNu, 2>& ctrlrange, double rho,
                             Gains& gains);
// One solve from x0: replay the last plan at kAlpha feedback scales, keep the
// best, differentiate it, compute new gains, then search kAlpha steps along
// them.
SolveStats solve(Solver& s, Lanes& lanes, const State& x0, double t0);

}  // namespace legged