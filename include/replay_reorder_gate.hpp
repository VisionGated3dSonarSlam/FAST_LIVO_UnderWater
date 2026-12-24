// thesis/sup-visual: deterministic replay gate.
//
// The node's processing loop runs on a 1 ms wall timer and decides what to do
// from whatever has arrived. During bag replay, the arrival order across topics
// (and how much of each topic has arrived when the timer fires) changes from
// run to run, so the same bag can give different trajectories.
//
// When replay.deterministic is true, every sensor message goes through this
// gate instead of straight into the buffers. Messages are held and released
// in header-stamp order (ties broken by a fixed sensor rank, then arrival
// order within one topic), and a message is released only once the newest
// IMU stamp seen is at least `horizon` seconds past it. After that every
// buffer sees a stamp-ordered prefix of the bag. At the end of input
// (no message for `flush_after` wall seconds) everything still held is released.
//
// Off by default; when off, nothing is routed here and behaviour is unchanged.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <cstdio>
#include <queue>
#include <string>
#include <vector>

namespace uwfl2
{

class ReplayReorderGate
{
public:
    enum Rank : int { Sonar = 0, Dvl = 1, Pressure = 2, Magnetometer = 3,
                      Magnetometer2 = 4, Camera = 5, Imu = 9 };
    using Clock = std::chrono::steady_clock;

    void configure(bool enabled, double horizon, double flush_after)
    {
        enabled_ = enabled;
        horizon_ = horizon > 0.0 ? horizon : 0.0;
        flush_after_ = flush_after > 0.1 ? flush_after : 0.1;
    }
    bool enabled() const { return enabled_; }
    double horizon() const { return horizon_; }

    // Hold one message. `deliver` runs later, on whichever ingress thread
    // releases it; deliveries are serialised and in stamp order.
    void push(double stamp, int rank, std::function<void()> deliver)
    {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            queue_.push(Item{stamp, rank, next_seq_++, std::move(deliver)});
            const int k = rank < 0 ? 0 : (rank > 9 ? 9 : rank);
            if (count_[k]++ == 0) first_[k] = stamp;
            if (rank == Imu && stamp > newest_imu_)
                newest_imu_ = stamp;
            // arrived after the gate had already released a later stamp: ordering is broken for this item
            // (e.g. a reliable sample re-sent after the horizon passed). Counted so a run can prove it had none.
            if (stamp < last_released_stamp_)
            {
                ++late_arrivals_;
                if (last_released_stamp_ - stamp > max_lateness_)
                    max_lateness_ = last_released_stamp_ - stamp;
            }
            last_push_ = Clock::now();
            ++pushed_;
        }
        release(false);
    }

    // Called from a wall timer: release everything once input has stopped.
    // Returns true the first time a flush happens after input went quiet.
    bool flush_if_idle()
    {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (pushed_ == 0 || queue_.empty())
                return false;
            if (Clock::now() - last_push_ <
                std::chrono::duration<double>(flush_after_))
                return false;
        }
        release(true);
        flushed_ = true;
        return true;
    }

    bool flushed() const { return flushed_.load(); }

    // "rank:count@first_stamp ..." of everything pushed, for run-to-run input comparison.
    std::string summary()
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        std::string out;
        char buffer[96];
        for (int k = 0; k < 10; ++k)
        {
            if (count_[k] == 0) continue;
            std::snprintf(buffer, sizeof(buffer), "%s%d:%lu@%.6f", out.empty() ? "" : " ", k,
                          static_cast<unsigned long>(count_[k]), first_[k]);
            out += buffer;
        }
        std::snprintf(buffer, sizeof(buffer), " late_arrivals:%lu(max %.3f s)",
                      static_cast<unsigned long>(late_arrivals_), max_lateness_);
        out += buffer;
        return out;
    }
    std::uint64_t released() const { return released_.load(); }

private:
    struct Item
    {
        double stamp;
        int rank;
        std::uint64_t seq;
        std::function<void()> deliver;
    };
    struct Later
    {
        bool operator()(const Item &a, const Item &b) const
        {
            if (a.stamp != b.stamp) return a.stamp > b.stamp;
            if (a.rank != b.rank) return a.rank > b.rank;
            return a.seq > b.seq;
        }
    };

    void release(bool all)
    {
        // One releaser at a time keeps deliveries in order across the
        // multi-threaded sensor executor.
        std::lock_guard<std::mutex> release_lock(release_mutex_);
        while (true)
        {
            std::function<void()> deliver;
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                if (queue_.empty())
                    return;
                const Item &top = queue_.top();
                if (!all && !(top.stamp <= newest_imu_ - horizon_))
                    return;
                deliver = std::move(const_cast<Item &>(top).deliver);
                if (top.stamp > last_released_stamp_)
                    last_released_stamp_ = top.stamp;
                queue_.pop();
            }
            deliver();
            ++released_;
        }
    }

    bool enabled_ = false;
    double horizon_ = 2.0;
    double flush_after_ = 2.0;
    std::mutex queue_mutex_;
    std::mutex release_mutex_;
    std::priority_queue<Item, std::vector<Item>, Later> queue_;
    std::uint64_t next_seq_ = 0;
    std::uint64_t pushed_ = 0;
    std::uint64_t count_[10] = {};
    double first_[10] = {};
    double newest_imu_ = -std::numeric_limits<double>::infinity();
    double last_released_stamp_ = -std::numeric_limits<double>::infinity();
    std::uint64_t late_arrivals_ = 0;
    double max_lateness_ = 0.0;
    Clock::time_point last_push_{};
    std::atomic<bool> flushed_{false};
    std::atomic<std::uint64_t> released_{0};
};

}  // namespace uwfl2
