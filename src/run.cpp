#include "run.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>

#include <Eigen/Geometry>
#include <mujoco/mujoco.h>

#include "control.hpp"
#include "estimate.hpp"
#include "ilqr.hpp"
#include "lanes.hpp"
#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"
#include "policy.hpp"
#include "record.hpp"
#include "task.hpp"

namespace legged {

namespace {

constexpr int kSettleTicks = 1000;
constexpr int kSwingTicks = 100;  // off the ground for 0.1 s

// FNV-1a over the bytes of the values.
void hash_values(std::uint64_t& hash, const State& values) {
  for (const double value : values) {
    for (const auto byte :
         std::bit_cast<std::array<unsigned char, sizeof(double)>>(value)) {
      hash = (hash ^ byte) * 1099511628211ULL;
    }
  }
}

// The simulator's base with the sensed motors.
TimedState true_state(const Truth& truth, const LowState& sensed) {
  const JointReadings joints = joint_readings(sensed);
  TimedState out{.time = truth.time, .x = truth.x};
  out.x.segment<kNu>(kQposJoint0) = joints.q;
  out.x.tail<kNu>() = joints.dq;
  return out;
}

// The simulator, the controller and the planner, each one step with its inputs
// and outputs in latest-value buffers. The two runs below differ only in what
// calls the steps. Members are destroyed in reverse order, so the solver's and
// control's mjData go before the planning model.
struct Rig {
  const RunConfig& cfg;
  bool on_truth;
  Plant plant;
  ModelPtr planning;
  std::unique_ptr<Solver> solver;
  std::unique_ptr<Lanes> lanes;
  std::unique_ptr<Control> control;

  LatestValue<LowState> sensed;
  LatestValue<LowCmd> cmd;
  LatestValue<TimedState> estimate;
  LatestValue<Plan> plan;

  RunResult result;  // the steps write different fields
  Recording* record = nullptr;
  int tick = 0;  // below 0 while the robot settles
  std::array<int, kFeet> airborne{};

  Rig(const std::filesystem::path& menagerie, const RunConfig& config,
      bool use_truth)
      : cfg(config),
        on_truth(use_truth),
        plant(plant_make(menagerie, {})),
        planning(load_planning_model(menagerie)),
        solver(solver_make(*planning)),
        lanes(lanes_make(cfg.lanes)),
        control(control_make(*planning)) {
    if (cfg.steps < 1 || cfg.solve_every < 0 || cfg.plan_delay < 0) {
      throw std::invalid_argument("run: bad config");
    }
    if (cfg.noise_seed != 0) {
      plant_set_noise(
          plant, kGo1Imu,
          {.encoder_quantum = kEncoderQuantum, .seed = cfg.noise_seed});
    }
    solver->deriv_skip = cfg.deriv_skip;
    solver->task = cfg.task;
    // The position residual is the head site against the mocap goal.
    home_pose(*control->kin);
    view<2>(solver->task.goal.data()) +=
        row<3>(control->kin->site_xpos, std::size_t{kSiteHead}).head<2>();

    result.truth = plant_truth(plant);
    plant_read(plant, lv_write_slot(sensed));
    lv_publish(sensed);
    lv_write_slot(cmd) = control->held;  // the home servo
    lv_publish(cmd);
    TimedState start{.time = 0, .x = result.truth.x};
    if (!on_truth) {
      // The filter starts on the settled stance: the keyframe load is not the
      // slip model.
      for (tick = -kSettleTicks; tick < 0;) {
        step_plant();
      }
      start = cfg.start ? cfg.start(result.truth) : stance_prior();
    }
    if (!control_reset(*control, start)) {
      throw std::runtime_error("control_reset rejected the start pose");
    }
    if (cfg.record != nullptr) {
      record = cfg.record;
      record_start(*record, lv_acquire(sensed)->tick + kRecordEvery, cfg.steps,
                   solver->task.goal);
    }
  }

  void home_pose(mjData& d) const {
    mj_resetDataKeyframe(planning.get(), &d, kKeyHome);
    mj_kinematics(planning.get(), &d);
  }

  // The keyframe base plus the settled encoders is not a robot pose: the legs
  // have loaded and the trunk has dropped. The feet stayed put, so the base
  // position is the home foot positions minus the measured foot-in-trunk
  // vectors. Orientation stays the home prior. No simulator truth.
  TimedState stance_prior() {
    const LowState& low = *lv_acquire(sensed);
    mjData& d = *control->kin;
    home_pose(d);
    TimedState prior{.time = low.tick * kPlantDt, .x = State::Zero()};
    prior.x.head<7>() = view<7>(d.qpos);
    const Eigen::Quaterniond attitude(d.qpos[3], d.qpos[4], d.qpos[5],
                                      d.qpos[6]);
    const Mat<kFeet, 3> feet =
        view<kFeet, 3>(row<3>(d.site_xpos, std::size_t{kFootSites[0]}).data());
    const Legs legs = leg_kinematics(*planning, d, joint_readings(low).q);
    Vec3 sum = Vec3::Zero();
    double loaded = 0;
    for (std::size_t i = 0; i < kFeet; ++i) {
      if (static_cast<double>(low.foot_force.at(i)) >
          control->cfg.contact_force) {
        sum += row<3>(feet.data(), i) - attitude * legs.at(i).p;
        ++loaded;
      }
    }
    if (loaded > 0) {
      prior.x.head<3>() = sum / loaded;
    }
    return prior;
  }

  void step_plant() {
    LowState& low = lv_write_slot(sensed);
    plant_step(plant, *lv_acquire(cmd), low);
    result.truth = plant_truth(plant);
    if (record != nullptr) {
      record_truth(*record, plant, low);
    }
    lv_publish(sensed);

    const Truth& truth = result.truth;
    hash_values(result.hash, truth.x);
    for (std::size_t i = 0; i < kFeet; ++i) {
      airborne.at(i) = truth.contact.at(i) ? 0 : airborne.at(i) + 1;
      result.swings.at(i) += airborne.at(i) == kSwingTicks ? 1 : 0;
    }
    if (cfg.band_from == 0 || tick >= cfg.band_from) {
      result.final_height = truth.x[2];
      result.min_height = std::min(result.min_height, result.final_height);
      result.max_height = std::max(result.max_height, result.final_height);
    }
    ++tick;
  }

  void step_control() {
    const LowState& low = *lv_acquire(sensed);
    const Plan* newest = lv_acquire(plan);
    TimedState& state = lv_write_slot(estimate);
    if (on_truth) {
      state = true_state(result.truth, low);
    }
    control_tick(*control, newest, low, lv_write_slot(cmd),
                 on_truth ? &state : nullptr);
    lv_publish(cmd);
    if (record != nullptr) {
      record_onboard(*record, low.tick, *control, newest);
    }
    if (!on_truth) {
      state = control->estimate;
    }
    lv_publish(estimate);
    ++result.control_ticks;
  }

  // True when the plan's write slot holds a new plan, for the caller to
  // publish.
  bool step_planner() {
    const TimedState* state = lv_acquire(estimate);
    if (state == nullptr) {
      std::this_thread::yield();
      return false;
    }
    ++result.solves;
    if (solve(*solver, *lanes, state->x, state->time).rollout_failed) {
      ++result.rollout_failures;
      return false;
    }
    lv_write_slot(plan) = solver->plan;
    return true;
  }
};

}  // namespace

RunResult realtime_run(const std::filesystem::path& menagerie,
                       const RunConfig& cfg) {
  using Clock = std::chrono::steady_clock;
  constexpr std::chrono::milliseconds kPeriod(1);
  const auto rig = std::make_unique<Rig>(menagerie, cfg, false);
  RunResult& result = rig->result;
  std::atomic<std::uint32_t> samples{0};  // plant steps so far
  std::atomic<bool> stop{false};
  const auto wake_control = [&samples] {
    ++samples;
    samples.notify_one();
  };
  // An exception stops the run and is kept for the caller; the plant wakes
  // control once more so it can see the stop.
  std::array<std::exception_ptr, 2> errors;
  const auto guarded = [&stop](std::exception_ptr& error, auto body) {
    return std::jthread([&stop, &error, body] {
      try {
        body();
      } catch (...) {
        error = std::current_exception();
        stop = true;
      }
    });
  };
  {
    const std::jthread control_thread = guarded(errors[0], [&] {
      for (std::uint32_t seen = 0;;) {
        samples.wait(seen);
        if (stop) {
          return;
        }
        const std::uint32_t now = samples;
        result.dropped_samples += static_cast<int>(now - seen - 1);
        seen = now;
        rig->step_control();
      }
    });
    const std::jthread plan_thread = guarded(errors[1], [&] {
      while (!stop) {
        if (rig->step_planner()) {
          lv_publish(rig->plan);
        }
      }
    });
    const Clock::time_point begin = Clock::now();
    for (int tick = 0; tick < cfg.steps && !stop; ++tick) {
      const Clock::time_point deadline = begin + tick * kPeriod;
      result.late_ticks += Clock::now() > deadline + kPeriod ? 1 : 0;
      std::this_thread::sleep_until(deadline);
      rig->step_plant();
      wake_control();
    }
    stop = true;
    wake_control();
  }
  for (const std::exception_ptr& error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
  result.filter = rig->control->filter;
  return result;
}

RunResult lockstep_run(const std::filesystem::path& menagerie,
                       const RunConfig& cfg) {
  const auto rig =
      std::make_unique<Rig>(menagerie, cfg, cfg.source == StateSource::kTruth);
  int plan_ready = cfg.steps;
  for (int tick = 0; tick < cfg.steps; ++tick) {
    if (tick >= plan_ready) {
      lv_publish(rig->plan);
      plan_ready = cfg.steps;
    }
    rig->step_control();
    rig->step_plant();
    if (cfg.solve_every > 0 && tick % cfg.solve_every == 0 &&
        rig->step_planner()) {
      plan_ready = std::max(tick + cfg.plan_delay, tick + 1);
    }
  }
  rig->result.filter = rig->control->filter;
  return rig->result;
}

}  // namespace legged
