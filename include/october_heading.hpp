#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace uwfl2 {
// Select original samples near corners of an interpolated stream. The first
// observation establishes cadence only. Consecutive equal vectors are ignored.
struct CompassCadence {
    Eigen::Vector3d raw{}, step{};
    double last = -1, sampled = -1;
    int straight = 0;
    bool interpolated = false;

    bool take(double t, const Eigen::Vector3d &v, double period) {
        if (!v.allFinite() || !std::isfinite(t) || t <= last) return false;
        if (last < 0) {
            last = sampled = t;
            raw = v;
            step.setZero();
            return false;
        }
        const Eigen::Vector3d change = v - raw;
        if (change.isZero(0)) return false;
        const bool corner = change.cross(step).norm() > 1e-5 * change.norm() * step.norm();
        straight = t-last < .1*period && !corner ? straight+1 : 0;
        if (straight >= 4) interpolated = true;
        last = t;
        raw = v;
        step = change;
        if ((interpolated && !corner) ||
            t-sampled+1e-7 < period*(interpolated ? .75 : 1.)) return false;
        sampled = t;
        return true;
    }
};

// Local frame is gravity leveled. Only the external yaw is estimated.
// A rejected reference never participates in the next qualification window.
struct CompassReference {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d north = Eigen::Vector3d::UnitY();
    double norm = 0, last_good = -1;
    int count = 0, failures = 0, version = 0;
    bool available = false;

    void clear() {
        sum.setZero();
        count = failures = 0;
        last_good = -1;
        available = false;
    }
    void age(double t, double period) {
        if (last_good >= 0 && t-last_good > std::max(1.,3*period)) clear();
    }
    bool reject() {
        if (!available || ++failures >= 3) clear();
        return false;
    }
    bool observe(double t, const Eigen::Vector3d &local, double period) {
        age(t,period);
        const double magnitude = local.norm();
        if (!local.allFinite() || magnitude < 15e-6 || magnitude > 110e-6 ||
            local.head<2>().norm() < 5e-6) return reject();
        const Eigen::Vector3d dir = Eigen::Vector3d(local.x(),local.y(),0).normalized();
        if (available || count) {
            const Eigen::Vector3d ref = available ? north : sum/count;
            const double expected = available ? norm : ref.norm();
            if (ref.head<2>().normalized().dot(dir.head<2>()) < std::cos(15.*M_PI/180.) ||
                std::abs(magnitude-expected) > .35*expected) return reject();
        }
        failures = 0;
        last_good = t;
        if (!available) {
            sum += local;
            if (++count < 20) return false;
            if (sum.head<2>().norm()/count < 5e-6) return reject();
            north = Eigen::Vector3d(sum.x(),sum.y(),0).normalized();
            norm = sum.norm()/count;
            available = true;
            ++version;
        }
        return true;
    }
    double yaw() const { return std::atan2(north.x(),north.y()); }
};
}
