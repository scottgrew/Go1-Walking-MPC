#include "record.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "control.hpp"
#include "estimate.hpp"
#include "model.hpp"
#include "msg.hpp"
#include "plant.hpp"
#include "policy.hpp"

#include <mujoco/mujoco.h>

namespace legged {

namespace {

constexpr std::size_t kFrameDoubles =
    1 + kNq + kFeet + 7 + kFeet + 1 + (kKnots + 1) * kNq + 3;
static_assert(std::is_trivially_copyable_v<Frame> &&
              sizeof(Frame) == kFrameDoubles * sizeof(double));

Frame* frame_at(Recording& rec, std::uint32_t tick) {
  if (tick < rec.first || (tick - rec.first) % kRecordEvery != 0) {
    return nullptr;
  }
  const std::size_t i = (tick - rec.first) / kRecordEvery;
  return i < rec.frames.size() ? &rec.frames.at(i) : nullptr;
}

std::string npy_field(const std::string& name, std::size_t n) {
  return "('" + name + "', '<f8', (" + std::to_string(n) + ",)), ";
}

// Version 1.0 header: magic, length, dictionary, padded to 64 bytes.
std::string npy_header(std::size_t frames) {
  std::string dict =
      "{'descr': [('t', '<f8'), " + npy_field("qpos", kNq) +
      npy_field("foot_force", kFeet) + npy_field("base_estimate", 7) +
      npy_field("contact", kFeet) + "('plan_t0', '<f8'), " +
      "('plan_qpos', '<f8', (" + std::to_string(kKnots + 1) + ", " +
      std::to_string(kNq) + ")), " + npy_field("goal", 3) +
      "], 'fortran_order': False, 'shape': (" + std::to_string(frames) +
      ",), }";
  constexpr std::size_t kPrefix = 10;
  constexpr std::size_t kAlign = 64;
  while ((kPrefix + dict.size() + 1) % kAlign != 0) {
    dict += ' ';
  }
  dict += '\n';
  std::string header("\x93NUMPY\x01\x00", 8);
  header += static_cast<char>(dict.size() % 256);
  header += static_cast<char>(dict.size() / 256);
  return header + dict;
}

}  // namespace

void record_start(Recording& rec, std::uint32_t first, int steps,
                  const std::array<double, 3>& goal) {
  std::array<double, kFrameDoubles> nans{};
  nans.fill(std::numeric_limits<double>::quiet_NaN());
  auto empty = std::bit_cast<Frame>(nans);
  empty.goal = goal;
  rec.first = first;
  rec.frames.assign(static_cast<std::size_t>(steps) / kRecordEvery, empty);
}

void record_truth(Recording& rec, const Plant& plant, const LowState& sensed) {
  Frame* frame = frame_at(rec, sensed.tick);
  if (frame == nullptr) {
    return;
  }
  frame->t = plant.data->time;
  view<kNq>(frame->qpos.data()) = view<kNq>(plant.data->qpos);
  std::ranges::copy(sensed.foot_force, frame->foot_force.begin());
}

void record_onboard(Recording& rec, std::uint32_t tick, const Control& control,
                    const Plan* plan) {
  Frame* frame = frame_at(rec, tick);
  if (frame == nullptr) {
    return;
  }
  view<7>(frame->base_estimate.data()) = control.estimate.x.head<7>();
  std::ranges::copy(control.filter.contact, frame->contact.begin());
  if (plan == nullptr) {
    return;
  }
  frame->plan_t0 = plan->t0;
  for (std::size_t k = 0; k <= kKnots; ++k) {
    row<kNq>(frame->plan_qpos.data(), k) = plan->knot.at(k).x.head<kNq>();
  }
}

void record_write(const Recording& rec, const std::filesystem::path& path) {
  std::ofstream out(path, std::ios::binary);
  const std::string header = npy_header(rec.frames.size());
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  const auto bytes = std::as_bytes(std::span(rec.frames));
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): file bytes.
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  out.close();
  if (!out) {
    throw std::runtime_error("cannot write recording: " + path.string());
  }
}

}  // namespace legged
