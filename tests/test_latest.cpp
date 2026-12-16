#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "policy.hpp"

namespace {

using legged::LatestValue;
using legged::Plan;

// Every element of a published plan carries its sequence number, so a slot
// the producer overwrote while the consumer read it shows mixed values.
bool uniform(const Plan& p) {
  const auto seq = static_cast<double>(p.seq);
  return std::ranges::all_of(p.knot, [seq](const legged::PolicyKnot& k) {
    return (k.x.array() == seq).all() && (k.u.array() == seq).all() &&
           (k.K.array() == seq).all();
  });
}

}  // namespace

// A plan is about 135 kB, so each copy is a wide window for a
// tear; 10^5 publishes keep the run near one second.
TEST_CASE("LatestValue never tears and seq never goes down", "[latest]") {
  constexpr std::uint64_t kPublishes = 100'000;
  static LatestValue<Plan> buf{};
  std::atomic<bool> done{false};
  std::uint64_t acquired = 0;
  std::uint64_t torn = 0;
  std::uint64_t backwards = 0;
  std::thread reader([&] {
    std::uint64_t last = 0;
    while (!done.load(std::memory_order_acquire)) {
      const Plan* p = legged::lv_acquire(buf);
      if (p == nullptr) {
        continue;
      }
      ++acquired;
      torn += uniform(*p) ? 0U : 1U;
      backwards += p->seq < last ? 1U : 0U;
      last = p->seq;
    }
  });
  for (std::uint64_t i = 1; i <= kPublishes; ++i) {
    Plan& w = legged::lv_write_slot(buf);
    const auto value = static_cast<double>(i);
    w.seq = i;
    for (legged::PolicyKnot& k : w.knot) {
      k.x.setConstant(value);
      k.u.setConstant(value);
      k.K.setConstant(value);
    }
    legged::lv_publish(buf);
  }
  done.store(true, std::memory_order_release);
  reader.join();
  REQUIRE(acquired > 0);
  REQUIRE(torn == 0);
  REQUIRE(backwards == 0);
}

TEST_CASE("LatestValue is empty before the first publish", "[latest]") {
  static LatestValue<Plan> buf{};
  REQUIRE(legged::lv_acquire(buf) == nullptr);
  legged::lv_write_slot(buf).seq = 7;
  legged::lv_publish(buf);
  REQUIRE(legged::lv_acquire(buf)->seq == 7);
  // Nothing new was published: the consumer keeps the value it holds.
  REQUIRE(legged::lv_acquire(buf)->seq == 7);
}
