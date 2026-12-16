#pragma once

#include <atomic>
#include <array>
#include <cstdint>

#include "model.hpp"
#include "mujoco_fwd.hpp"

namespace legged {

// Affine feedback u + K (state - x).
struct PolicyKnot {
  State x;
  Ctrl u;
  GainMatrix K;
};

// The terminal knot repeats the last control and gain.
struct Plan {
  std::uint64_t seq{};
  double t0{};
  Knots<PolicyKnot> knot{};
};

// x - xbar, positions in the tangent space.
Tangent state_diff(const mjModel& m, const State& x, const State& xbar);
// The plan at time t, linear between knots; the first and last ones hold.
PolicyKnot policy_at(const mjModel& m, const Plan& plan, double t);
Ctrl clamp_ctrl(const mjModel& m, const Ctrl& u);

// Latest-value buffer: one producer, one consumer, wait-free on both sides.
// Three slots: the producer owns `write`, the consumer owns `read`, and
// `middle` holds the third slot's index, plus kFresh while it holds a value
// the consumer has not taken. Each side only ever swaps its own slot with the
// middle one, so neither can touch the slot the other is using; a two-slot
// buffer cannot promise that.
template <class T>
struct LatestValue {
  static constexpr std::uint8_t kIndex = 3;
  static constexpr std::uint8_t kFresh = 4;
  std::array<T, 3> slot{};
  std::atomic<std::uint8_t> middle{1};
  std::uint8_t write = 0;
  std::uint8_t read = 2;
  bool taken = false;  // consumer-owned: read holds a published value
};

// Producer: the slot to fill before the next lv_publish.
template <class T>
T& lv_write_slot(LatestValue<T>& b) {
  return b.slot.at(b.write);
}

// Producer: makes the filled slot the newest value. Release publishes its
// contents; acquire orders the consumer's last reads of the slot handed back
// before the producer's next writes to it.
template <class T>
void lv_publish(LatestValue<T>& b) {
  const auto fresh =
      static_cast<std::uint8_t>(b.write | LatestValue<T>::kFresh);
  const std::uint8_t old = b.middle.exchange(fresh, std::memory_order_acq_rel);
  b.write = static_cast<std::uint8_t>(old & LatestValue<T>::kIndex);
}

// Consumer: the newest published value, taken over if one arrived since the
// last call, else the one already held; nullptr before the first publish.
// Only the consumer clears kFresh, so a set bit stays set until the exchange.
template <class T>
const T* lv_acquire(LatestValue<T>& b) {
  if ((b.middle.load(std::memory_order_relaxed) & LatestValue<T>::kFresh) !=
      0) {
    const std::uint8_t old =
        b.middle.exchange(b.read, std::memory_order_acq_rel);
    b.read = static_cast<std::uint8_t>(old & LatestValue<T>::kIndex);
    b.taken = true;
  }
  return b.taken ? &b.slot.at(b.read) : nullptr;
}

enum class FeedbackMode : std::uint8_t { kTrack, kHoldLast, kFallback };

FeedbackMode feedback(const mjModel& m, const Plan* plan, double t,
                      const State& x, const Ctrl& fallback_q, Ctrl& u_out);

}  // namespace legged