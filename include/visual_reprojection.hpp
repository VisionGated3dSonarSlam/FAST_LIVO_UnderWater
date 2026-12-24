#ifndef VISUAL_REPROJECTION_HPP
#define VISUAL_REPROJECTION_HPP
// Tightly-coupled visual measurement: per-feature reprojection with a cloned previous pose.
//
// Experimental (branch thesis/tight-visual, 2026-12-14). Pure Eigen, no ROS, so the
// Jacobians can be checked against finite differences (test/test_visual_reprojection.cpp).
//
// Model, one tracked feature:
//   X       3D point in the PREVIOUS camera frame, metric from the sonar (exact for sonar_klt)
//   u       its tracked pixel in the CURRENT image (downscaled intrinsics)
//   clone   (pc, Rc) = IMU pose at the scan the previous image was paired with  (state, cloned)
//   current (p,  R ) = IMU pose at this scan                                     (state)
//   Dr*, Dp* = body pose at the image stamp relative to the body at the scan end
//             (gyro-integrated rotation, -v_body*dt translation), treated as constants
//
//   B0:  R_wB0 = Rc Dr0,  p_wB0 = pc + Rc Dp0          B1: R_wB1 = R Dr1,  p_wB1 = p + R Dp1
//   P_w  = R_wB0 (R_BC X + p_C) + p_wB0 = Rc b + pc,   b = Dr0 (R_BC X + p_C) + Dp0
//   Y    = R_wB1^T (P_w - p_wB1) = Dr1^T ( R^T (P_w - p) - Dp1 )       (point in body B1)
//   X1   = R_CB (Y - p_C)                                              (point in camera 1)
//   h    = pi(X1),  residual = u - h
//
// Right perturbations as in IKFoM, R <- R Exp(dtheta):
//   dY/dtheta  =  Dr1^T skew(R^T (P_w - p))     dY/dp  = -Dr1^T R^T
//   dY/dphi    = -Dr1^T R^T Rc skew(b)          dY/dpc =  Dr1^T R^T
//   dY/dX      =  Dr1^T R^T Rc Dr0 R_BC         (for the measurement noise of the sonar depth)

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace visual_reprojection
{

using V2 = Eigen::Vector2d;
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;

inline M3 skew(const V3 &v)
{
    M3 m;
    m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    return m;
}

struct Geometry
{
    M3 R_cam_body = M3::Identity();  ///< R_CB: body vector -> camera optical frame
    V3 p_cam_body = V3::Zero();      ///< camera origin in the body (IMU) frame
    M3 Dr0 = M3::Identity(), Dr1 = M3::Identity();
    V3 Dp0 = V3::Zero(), Dp1 = V3::Zero();
    double fx = 1, fy = 1, cx = 0, cy = 0;
};

struct Pose
{
    M3 R = M3::Identity();  ///< R_wb
    V3 p = V3::Zero();      ///< IMU origin in world
};

struct FeatureLinearization
{
    V2 residual = V2::Zero();
    V2 predicted = V2::Zero();
    Eigen::Matrix<double, 2, 3> J_pos, J_rot, J_clone_pos, J_clone_rot, J_X;
    double depth = 0.0;  ///< depth of the point in the current camera
};

/// false when the point lands behind (or too close to) the current camera.
inline bool linearize(const Geometry &g, const Pose &cur, const Pose &clone, const V3 &X,
                      const V2 &u, FeatureLinearization &out, double min_depth = 0.05)
{
    const M3 R_BC = g.R_cam_body.transpose();
    const V3 b = g.Dr0 * (R_BC * X + g.p_cam_body) + g.Dp0;
    const V3 Pw = clone.R * b + clone.p;
    const V3 a = cur.R.transpose() * (Pw - cur.p);
    const V3 Y = g.Dr1.transpose() * (a - g.Dp1);
    const V3 X1 = g.R_cam_body * (Y - g.p_cam_body);
    if (!(X1.z() > min_depth) || !X1.allFinite()) return false;

    const double iz = 1.0 / X1.z();
    out.predicted = V2(g.fx * X1.x() * iz + g.cx, g.fy * X1.y() * iz + g.cy);
    out.residual = u - out.predicted;
    out.depth = X1.z();

    Eigen::Matrix<double, 2, 3> Jpi;
    Jpi << g.fx * iz, 0, -g.fx * X1.x() * iz * iz,
           0, g.fy * iz, -g.fy * X1.y() * iz * iz;
    const Eigen::Matrix<double, 2, 3> JY = Jpi * g.R_cam_body;  // d h / d Y
    const M3 A = g.Dr1.transpose() * cur.R.transpose();          // d Y / d P_w

    out.J_rot = JY * g.Dr1.transpose() * skew(a);
    out.J_pos = -JY * A;
    out.J_clone_rot = -JY * A * clone.R * skew(b);
    out.J_clone_pos = JY * A;
    out.J_X = JY * A * clone.R * g.Dr0 * R_BC;
    return true;
}

/// 2x2 measurement covariance of one feature: pixel noise on the tracked point, plus the
/// sonar depth noise (along the viewing ray of the previous camera) and the previous pixel
/// noise, pushed through the projection.
inline Eigen::Matrix2d feature_covariance(const FeatureLinearization &f, const V3 &X,
                                          double sigma_px, double sigma_depth,
                                          double fx, double fy)
{
    Eigen::Matrix3d SX = Eigen::Matrix3d::Zero();
    if (X.z() > 1e-6)
    {
        const V3 ray = X / X.z();  // dX/dz
        SX += sigma_depth * sigma_depth * ray * ray.transpose();
        // previous pixel noise: dX/du0 = z * diag(1/fx, 1/fy, 0)
        SX(0, 0) += sigma_px * sigma_px * X.z() * X.z() / (fx * fx);
        SX(1, 1) += sigma_px * sigma_px * X.z() * X.z() / (fy * fy);
    }
    return sigma_px * sigma_px * Eigen::Matrix2d::Identity() + f.J_X * SX * f.J_X.transpose();
}

}  // namespace visual_reprojection

#endif  // VISUAL_REPROJECTION_HPP
