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
    Eigen::Vector2d directions = Eigen::Vector2d::Zero();
    double variance_sum = 0., last_residual = 0.;
    double norm = 0, last_good = -1;
    int count = 0, failures = 0, version = 0;
    bool available = false;

    void clear() {
        sum.setZero();
        directions.setZero();
        variance_sum = last_residual = 0.;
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
    static bool valid_field(const Eigen::Vector3d &local) {
        const double magnitude = local.norm();
        return local.allFinite() && magnitude >= 15e-6 && magnitude <= 110e-6 &&
               local.head<2>().norm() >= 5e-6;
    }
    bool observe(double t, const Eigen::Vector3d &local, double period, double variance = 0.) {
        age(t,period);
        const double magnitude = local.norm();
        if (!valid_field(local)) return reject();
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
            directions += dir.head<2>();
            variance_sum += variance;
            if (++count < 20) return false;
            if (sum.head<2>().norm()/count < 5e-6) return reject();
            north = Eigen::Vector3d(sum.x(),sum.y(),0).normalized();
            norm = sum.norm()/count;
            available = true;
            ++version;
        }
        last_residual = std::atan2(dir.x()*north.y()-dir.y()*north.x(), dir.dot(north));
        return true;
    }

    static double dip(const Eigen::Vector3d &v) {
        return std::atan2(-v.z(), v.head<2>().norm());
    }
    double scatter2() const {
        return std::max(0., 2.*(1.-directions.norm()/count));
    }
    double yaw_variance() const {
        return std::max(1e-12, (variance_sum/count + scatter2())/count);
    }
    double disturbance(const Eigen::Vector3d &local) const {
        const auto square = [](double x){ return x*x; };
        return 1. + square((local.norm()/norm-1.)/.10)
                  + square((dip(local)-dip(sum))/(5.*M_PI/180.))
                  + square(last_residual/(7.5*M_PI/180.))
                  + scatter2()/square(5.*M_PI/180.);
    }
    double yaw() const { return std::atan2(north.x(),north.y()); }
};

// Unknown cross-correlation: use a convex information blend, never the
// independent-sensor sum. Consistency limits are in radians and relative field.
struct JointNorth {
    double separation = 0., inclination_gap = 0.;
    bool ambiguous = false;
    Eigen::Vector3d combine(const CompassReference &a, const CompassReference &b) {
        const double deg = M_PI/180.;
        separation = std::acos(std::clamp(a.north.dot(b.north), -1., 1.));
        inclination_gap = std::abs(CompassReference::dip(a.sum)-CompassReference::dip(b.sum));
        const double va = a.yaw_variance(), vb = b.yaw_variance();
        ambiguous = separation > std::min(15.*deg, 3.*std::sqrt(va+vb)) ||
                    inclination_gap > 15.*deg ||
                    std::abs(a.norm-b.norm) > .25*std::min(a.norm,b.norm) ||
                    std::max(a.scatter2(),b.scatter2()) > std::pow(8.*deg,2);
        if (ambiguous) return a.north;
        return (a.north/va + b.north/vb).normalized();
    }
};

// At most half a scalar observation's information from each sensor per
// slower-sensor period. Fast readings share that sensor's half-budget.
struct CompassBudget {
    double start = -1., remaining = 0.;
    double take(double t, double period, double window, double origin) {
        const double epoch = std::floor((t-origin)/window);
        if (epoch > start) { start = epoch; remaining = .5; }
        const double weight = std::min(remaining, .5*period/window);
        remaining -= weight;
        return weight;
    }
};
}
