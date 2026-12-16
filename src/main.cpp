#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>

#include "record.hpp"
#include "run.hpp"
#include "task.hpp"

namespace {

struct Options {
  legged::RunConfig run;
  bool realtime = false;
  std::string_view task = "stand";
  std::string_view source = "estimate";
  std::array<double, 3> goal{};
  std::string_view record;  // empty: no recording

  Options() {
    run.steps = 2000;
    run.solve_every = 25;
  }
};

using Target = std::variant<int*, double*, std::uint64_t*, std::string_view*>;

bool assign(std::string_view text, const Target& target) {
  return std::visit(
      [text](auto* out) {
        if constexpr (std::is_same_v<decltype(out), std::string_view*>) {
          *out = text;
          return true;
        } else {
          const char* end = std::to_address(text.end());
          const auto [stop, error] =
              std::from_chars(std::to_address(text.begin()), end, *out);
          return error == std::errc{} && stop == end;
        }
      },
      target);
}

// False on an unknown flag, or a flag whose value is missing or malformed.
bool parse(std::span<char*> args, Options& o) {
  const std::array<std::pair<std::string_view, Target>, 11> flags{{
      {"--task", &o.task},
      {"--steps", &o.run.steps},
      {"--lanes", &o.run.lanes},
      {"--solve-every", &o.run.solve_every},
      {"--goal-x", o.goal.data()},
      {"--goal-y", &o.goal[1]},
      {"--deriv-skip", &o.run.deriv_skip},
      {"--plan-delay", &o.run.plan_delay},
      {"--source", &o.source},
      {"--noise-seed", &o.run.noise_seed},
      {"--record", &o.record},
  }};
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--realtime") {
      o.realtime = true;
      continue;
    }
    const auto* flag = std::ranges::find(
        flags, arg, &std::pair<std::string_view, Target>::first);
    ++i;
    if (flag == flags.end() || i == args.size() ||
        !assign(args[i], flag->second)) {
      return false;
    }
  }
  return true;
}

// Empty when the options can run, else the reason.
std::string_view check(const Options& o) {
  const auto& goal = o.goal;
  if (o.task != "stand" && o.task != "trot" && o.task != "walk") {
    return "task is stand, trot or walk";
  }
  if (!std::isfinite(goal[0]) || !std::isfinite(goal[1])) {
    return "goal is not finite";
  }
  if ((o.task == "walk") != (goal[0] != 0 || goal[1] != 0)) {
    return "walk, and only walk, takes --goal-x or --goal-y";
  }
  if (o.source != "truth" && o.source != "estimate") {
    return "source is truth or estimate";
  }
  if (o.realtime && o.source != "estimate") {
    return "--realtime runs on the estimate only";
  }
  return {};
}

void run(Options o) {
  const std::filesystem::path menagerie(LEGGED_MENAGERIE_DIR);
  legged::Recording recording;
  o.run.record = o.record.empty() ? nullptr : &recording;
  o.run.task = o.task == "stand" ? legged::TaskParams{} : legged::kTrotInPlace;
  o.run.task.goal = o.goal;
  o.run.source = o.source == "truth" ? legged::StateSource::kTruth
                                     : legged::StateSource::kEstimate;
  const auto r = o.realtime ? legged::realtime_run(menagerie, o.run)
                            : legged::lockstep_run(menagerie, o.run);
  if (!o.realtime) {
    std::cout << "hash " << r.hash << ' ';
  }
  std::cout << "height " << r.final_height << " min " << r.min_height << " max "
            << r.max_height << " solves " << r.solves << " rollout_failures "
            << r.rollout_failures;
  if (o.realtime) {
    std::cout << " control_ticks " << r.control_ticks << " dropped_samples "
              << r.dropped_samples << " late_ticks " << r.late_ticks;
  }
  std::cout << '\n';
  if (!o.record.empty()) {
    legged::record_write(recording, o.record);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options o;
    if (!parse(std::span<char*>(argv, static_cast<std::size_t>(argc)), o)) {
      std::cerr << "legged --task stand|trot|walk --steps N --lanes N "
                   "--solve-every N --goal-x M --goal-y M --deriv-skip N "
                   "--plan-delay N --source truth|estimate --noise-seed N "
                   "[--record FILE.npy] [--realtime]\n";
      return 2;
    }
    if (const std::string_view why = check(o); !why.empty()) {
      std::cerr << "legged: " << why << '\n';
      return 2;
    }
    run(o);
  } catch (const std::exception& error) {
    std::cerr << "legged: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
