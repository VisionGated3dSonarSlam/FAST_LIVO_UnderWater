// Finite-difference check of visual_reprojection.hpp (no ROS):
//   g++ -O2 -std=c++17 -I/usr/include/eigen3 -I../include test_visual_reprojection.cpp -o t && ./t
#include <cstdio>
#include <random>
#include "visual_reprojection.hpp"

using namespace visual_reprojection;

static M3 expm(const V3 &w)
{
    const double t = w.norm();
    if (t < 1e-12) return M3::Identity() + skew(w);
    return Eigen::AngleAxisd(t, w / t).toRotationMatrix();
}

int main()
{
    std::mt19937 rng(3);
    std::normal_distribution<double> n(0, 1);
    auto rv = [&] { return V3(n(rng), n(rng), n(rng)); };
    double worst = 0;
    int checked = 0;
    for (int trial = 0; trial < 200; ++trial)
    {
        Geometry g;
        g.R_cam_body = expm(rv());
        g.p_cam_body = 0.2 * rv();
        g.Dr0 = expm(0.05 * rv()); g.Dr1 = expm(0.05 * rv());
        g.Dp0 = 0.03 * rv(); g.Dp1 = 0.03 * rv();
        g.fx = 350; g.fy = 350; g.cx = 314; g.cy = 174;
        Pose clone{expm(rv()), 3 * rv()};
        // current pose: small motion from the clone
        Pose cur{clone.R * expm(0.05 * rv()), clone.p + 0.1 * rv()};
        // a point 1.5-3 m in front of the previous camera
        V3 X(0.4 * n(rng), 0.3 * n(rng), 2.0 + 0.5 * std::abs(n(rng)));
        FeatureLinearization f;
        if (!linearize(g, cur, clone, X, V2(300, 200), f)) continue;
        const double e = 1e-6;
        auto h = [&](const Pose &c, const Pose &k, const V3 &x) {
            FeatureLinearization q;
            linearize(g, c, k, x, V2(0, 0), q, -1e9);
            return V2(q.predicted);
        };
        Eigen::Matrix<double, 2, 3> Np, Nr, Ncp, Ncr, NX;
        for (int i = 0; i < 3; ++i)
        {
            V3 d = V3::Zero(); d[i] = e;
            Pose c2 = cur; c2.p += d;              Np.col(i) = (h(c2, clone, X) - f.predicted) / e;
            c2 = cur; c2.R = cur.R * expm(d);      Nr.col(i) = (h(c2, clone, X) - f.predicted) / e;
            Pose k2 = clone; k2.p += d;            Ncp.col(i) = (h(cur, k2, X) - f.predicted) / e;
            k2 = clone; k2.R = clone.R * expm(d);  Ncr.col(i) = (h(cur, k2, X) - f.predicted) / e;
            NX.col(i) = (h(cur, clone, X + d) - f.predicted) / e;
        }
        auto rel = [](const Eigen::Matrix<double, 2, 3> &A, const Eigen::Matrix<double, 2, 3> &B) {
            return (A - B).norm() / std::max(1.0, B.norm());
        };
        const double err = std::max({rel(f.J_pos, Np), rel(f.J_rot, Nr), rel(f.J_clone_pos, Ncp),
                                     rel(f.J_clone_rot, Ncr), rel(f.J_X, NX)});
        worst = std::max(worst, err);
        ++checked;
    }
    std::printf("checked %d features, worst relative Jacobian error %.2e  -> %s\n", checked, worst,
                worst < 1e-4 ? "PASS" : "FAIL");
    return worst < 1e-4 ? 0 : 1;
}
