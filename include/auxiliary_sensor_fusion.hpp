#ifndef AUXILIARY_SENSOR_FUSION_HPP
#define AUXILIARY_SENSOR_FUSION_HPP

#include "october_heading.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/fluid_pressure.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/magnetic_field.hpp>

#include "common_lib.h"
#include "dvl_measurement_model.hpp"
#include "magnetometer_heading_model.hpp"
#include "sensor_parameter_utils.hpp"
#include "use-ikfom.hpp"

class AuxiliarySensorFusion
{
public:
    using Ekf = esekfom::esekf<state_ikfom, process_noise_ikfom::DOF, input_ikfom>;
    using DvlMsg = geometry_msgs::msg::TwistWithCovarianceStamped;
    using PressureMsg = sensor_msgs::msg::FluidPressure;
    using MagMsg = sensor_msgs::msg::MagneticField;

    enum class MeasurementKind
    {
        Dvl,
        Pressure,
        Magnetometer
    };

    struct TimedMeasurement
    {
        double timestamp = 0.0;
        MeasurementKind kind = MeasurementKind::Dvl;
        DvlMsg::ConstSharedPtr dvl;
        PressureMsg::ConstSharedPtr pressure;
        MagMsg::ConstSharedPtr magnetometer;
        double lag = 0.;
        size_t compass = 0;
    };

    struct LateMeasurementCounts
    {
        std::size_t dvl = 0;
        std::size_t pressure = 0;
        std::size_t magnetometer = 0;

        std::size_t total() const
        {
            return dvl + pressure + magnetometer;
        }
    };

    void declare_parameters(rclcpp::Node &node);

    void load_parameters(rclcpp::Node &node);

    // thesis/sup-visual: camera (visual velocity) update, applied through the same linear update
    // as the DVL / pressure corrections.
    bool apply_external_update(const Eigen::VectorXd &residual,
                               const Eigen::MatrixXd &H,
                               const Eigen::MatrixXd &R,
                               Ekf &kf, int freeze_begin = -1, int freeze_len = 0)
    {
        return apply_linear_update(residual, H, R, kf, freeze_begin, freeze_len);
    }

    // thesis/sup-visual deterministic replay: when set, every DVL / pressure /
    // magnetometer message is handed to this hook (stamp, rank, deliver)
    // instead of being buffered straight away. Rank: 1 DVL, 2 pressure,
    // 3/4 magnetometer 1/2. Must be set before create_subscriptions.
    using IngressHook = std::function<void(double, int, std::function<void()>)>;
    void set_ingress_hook(IngressHook hook) { ingress_hook_ = std::move(hook); }

    void create_subscriptions(
        rclcpp::Node &node,
        const rclcpp::CallbackGroup::SharedPtr &dvl_callback_group,
        const rclcpp::CallbackGroup::SharedPtr &pressure_callback_group,
        const rclcpp::CallbackGroup::SharedPtr &mag_callback_group);

    std::vector<TimedMeasurement> take_timed_measurements(double begin_time,
                                                          double end_time);

    bool apply_timed_measurement(
        const TimedMeasurement &measurement,
        const std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu_msgs,
        Ekf &kf);

    std::optional<V3D> dvl_velocity_at_imu(
        const DvlMsg &message, const V3D &gyro_bias,
        const std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu_msgs) const;

    LateMeasurementCounts take_late_measurement_counts();

    void warn_timeouts(rclcpp::Node &node, double end_time) const;

    struct Availability
    {
        double dvl_stamp, pressure_stamp, magnetometer_stamp;
        double dvl_timeout, pressure_timeout, magnetometer_timeout;
    };
    Availability availability() const;

    struct WatermarkStatus
    {
        double safe_time = -1.0;
        bool dvl_holding = false;
        bool pressure_holding = false;
        bool magnetometer_holding = false;
        bool dvl_missing = false;
        bool pressure_missing = false;
        bool magnetometer_missing = false;
    };
    WatermarkStatus correction_watermark(
        double latest_imu_time, double first_imu_time,
        bool draining) const;

    bool dvl_enabled() const;
    bool pressure_enabled() const;
    bool mag_enabled() const;
    bool scalar_aiding() const;
    void age_compasses(double timestamp);
    int active_compass() const {
        return compasses_[0].reference.available && compasses_[1].reference.available
            ? 3 : active_ + 1;
    }
    const char *north_status() const {
        if (!reference.available) return startup_enu_yaw ? "provisional" : "unavailable";
        if (joint_.ambiguous) return "ambiguous_primary";
        return joint_used_ ? "joint" : "single";
    }
    double startup_gap() const { return joint_.separation; }
    double startup_dip_gap() const { return joint_.inclination_gap; }
    double noise_scale(size_t i) const { return compasses_[i].noise_scale; }
    size_t compass_switches() const { return switches_; }
    size_t compass_updates(size_t i) const { return compasses_[i].updates; }
    size_t compass_samples(size_t i) const { return compasses_[i].samples; }
    bool compass_ready(size_t i) const { return compasses_[i].reference.available; }
    // ENU is independent of subsequent changes of the yaw aiding sensor.
    uwfl2::CompassReference reference;
    std::optional<double> startup_enu_yaw;
    size_t independent = 0;
    double dvl_b_init_cov() const;
    double pressure_b_init_cov() const;

    void initialize_pressure_reference_pose(const state_ikfom &state);

    // Shared by auxiliary and IMU measurement corrections.
    static typename Ekf::cov transport_covariance_after_boxplus(
        const typename Ekf::cov &P,
        state_ikfom prior_state,
        state_ikfom updated_state,
        const typename Ekf::vectorized_state &dx);

private:
    struct ImuAngularSample
    {
        V3D raw_gyro = V3D::Zero();
        M3D covariance = M3D::Zero();
        bool covariance_valid = false;
        bool valid = false;
    };

    struct DvlObservation
    {
        V3D measurement = V3D::Zero();
        M3D covariance = M3D::Identity();
        ImuAngularSample imu;
        bool valid = false;
    };

    struct DvlLinearization
    {
        V3D measurement = V3D::Zero();
        V3D prediction = V3D::Zero();
        V3D residual = V3D::Zero();
        Eigen::Matrix<double, 3, state_ikfom::DOF> H =
            Eigen::Matrix<double, 3, state_ikfom::DOF>::Zero();
        M3D R = M3D::Identity();
        bool valid = false;
    };

    static bool finite_vector(const Eigen::VectorXd &v);

    double pressure_scale(const state_ikfom &state) const;

    // Use the message covariance when valid, but never below the configured fallback.
    // This prevents unrealistically tight bag-recorded covariances from overwhelming the EKF.
    double covariance_or_fallback(double value, double fallback) const;

    ImuAngularSample imu_angular_sample(const sensor_msgs::msg::Imu &msg) const;

    // Pick the raw IMU sample whose stamp is closest to the DVL timestamp.
    ImuAngularSample imu_angular_sample_at_time(
        double target_t,
        const std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> &imu_msgs) const;

    V3D dvl_measurement(const DvlMsg &msg) const;

    M3D dvl_measurement_covariance(const DvlMsg &msg) const;

    DvlObservation make_dvl_observation(const DvlMsg &msg,
                                        const ImuAngularSample &imu_sample,
                                        const state_ikfom &state) const;

    DvlLinearization build_dvl_linearization(const DvlObservation &observation,
                                             const state_ikfom &state) const;

    bool dvl_measurement_is_valid(const DvlLinearization &dvl) const;


    double pressure_sensor_height(const state_ikfom &state) const;

    double pressure_prediction(const state_ikfom &state) const;

    double pressure_residual(const PressureMsg &msg, const state_ikfom &state) const;

    bool pressure_reference_ready_or_collect(const PressureMsg &msg,
                                             const state_ikfom &state);

    bool apply_dvl_update(const DvlMsg &msg,
                          const ImuAngularSample &imu_sample,
                          Ekf &kf);

    bool apply_pressure_update(const PressureMsg &msg, Ekf &kf);

    bool apply_pressure_depth_update(const Eigen::VectorXd &residual,
                                     const Eigen::MatrixXd &H,
                                     const Eigen::MatrixXd &R,
                                     Ekf &kf);

    // freeze_begin/freeze_len (thesis/sup-visual, default none): error-state rows whose gain is
    // forced to zero, so this update cannot change them (Joseph form keeps P consistent).
    bool apply_linear_update(const Eigen::VectorXd &residual,
                             const Eigen::MatrixXd &H,
                             const Eigen::MatrixXd &R,
                             Ekf &kf, int freeze_begin = -1, int freeze_len = 0);

    std::vector<DvlMsg::ConstSharedPtr> take_dvl_measurements(double begin_time, double end_time);

    std::vector<PressureMsg::ConstSharedPtr> take_pressure_measurements(double begin_time, double end_time);

    void dvl_callback(const DvlMsg::ConstSharedPtr msg);
    IngressHook ingress_hook_;

    void pressure_callback(const PressureMsg::ConstSharedPtr msg);

    struct Compass
    {
        bool mag_enable_ = false;
        std::string mag_topic_ = "/auv/imu/magnetic_field";
        double mag_timeout_ = 0.25;
        double mag_cov_ = 1.849e-11;
        Eigen::Vector2d mag_expected_field_ = Eigen::Vector2d::Zero();
        V3D mag_hard_iron_ = V3D::Zero();
        M3D mag_sensor_to_body_ = M3D::Identity();
        bool scalar_ = false;
        V3D last_mag_raw_ = V3D::Zero();
        bool last_mag_raw_valid_ = false;
        std::deque<MagMsg::ConstSharedPtr> mag_buffer_;
        double last_timestamp_mag_ = -1.0;
        rclcpp::Subscription<MagMsg>::SharedPtr sub_mag_;
        uwfl2::CompassCadence cadence;
        uwfl2::CompassBudget budget;
        double noise_scale = 1.;
        uwfl2::CompassReference reference;
        size_t samples = 0, updates = 0;
        double period() const { return std::max(.09, mag_timeout_); }
    };
    Compass compasses_[2];
    uwfl2::JointNorth joint_;
    bool joint_used_ = false;
    int preferred_ = 0, active_ = -1, previous_ = -1;
    size_t switches_ = 0;
    double startup_time_ = -1.;
    void mag_callback(size_t index, const MagMsg::ConstSharedPtr msg);

    // Rotate the reported magnetic field into the FAST-LIO body frame.
    V3D magnetic_field_body(const Compass &sensor, const MagMsg &msg) const;

    std::vector<MagMsg::ConstSharedPtr> take_mag_measurements(Compass &sensor, double begin_time, double end_time);

    bool apply_mag_update(int index, const MagMsg &msg, Ekf &kf, const M3D &back);

    bool dvl_enable_ = false;
    bool pressure_enable_ = false;
    std::string dvl_topic_ = "/auv/dvl";
    std::string pressure_topic_ = "/auv/pressure/scaled2";
    double dvl_frequency_ = 15.0;
    double dvl_timeout_ = 0.25;
    double dvl_max_transport_delay_ = 0.0;
    double pressure_timeout_ = 0.25;
    double dvl_velocity_cov_ = 4e-4;
    double dvl_b_init_cov_ = 1e-8;
    double pressure_cov_ = 1e4;
    double pressure_b_init_cov_ = 1e4;
    V3D pressure_up_local_ = V3D::UnitZ();
    double pressure_fluid_density_ = 1025.0;
    double pressure_reference_pa_ = 0.0;
    double pressure_reference_height_ = 0.0;
    static constexpr int kPressureReferenceSamples = 20;
    double pressure_init_sum_ = 0.0;
    int pressure_init_samples_collected_ = 0;
    bool pressure_ref_finalized_ = false;
    bool pressure_reference_pose_ready_ = false;
    double last_pressure_raw_ = 0.0;
    bool last_pressure_raw_valid_ = false;
    V3D dvl_T_ = V3D::Zero();
    M3D dvl_R_ = M3D::Identity();
    // Pressure origin in body coordinates and pressure-frame-to-body rotation.
    // Fluid pressure is a scalar, so the sensor orientation does not change
    // the measurement; pressure_R_ completes the configured sensor pose.
    V3D pressure_T_ = V3D::Zero();
    M3D pressure_R_ = M3D::Identity();
    mutable std::mutex mutex_;
    std::deque<DvlMsg::ConstSharedPtr> dvl_buffer_;
    std::deque<PressureMsg::ConstSharedPtr> pressure_buffer_;
    LateMeasurementCounts late_measurement_counts_;
    double last_timestamp_dvl_ = -1.0;
    double last_timestamp_pressure_ = -1.0;
    rclcpp::Subscription<DvlMsg>::SharedPtr sub_dvl_;
    rclcpp::Subscription<PressureMsg>::SharedPtr sub_pressure_;
};

#endif
