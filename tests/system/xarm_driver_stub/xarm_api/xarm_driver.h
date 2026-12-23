// Stand-in for xarm_api/xarm_driver.h in test_effort_states.py: the xArm driver without the SDK and without any
// connection. It gives fixed joint states, so UFRobotSystemHardware runs with no arm behind it.
#pragma once
#include <string>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

struct XARM_MODE { static const int POSE = 0, SERVO = 1, VELO_JOINT = 4; };
struct XARM_STATE { static const int START = 0; };

struct StubArm
{
    void clean_error() {}
    void clean_warn() {}
    void motion_enable(bool) {}
    void set_mode(int) {}
    void set_state(int) {}
    int vc_set_joint_velocity(float *, bool, int) { return 0; }
    int set_servo_angle_j(float *, int, int, int) { return 0; }
};

namespace xarm_api
{
    class XArmDriver
    {
    public:
        void init(rclcpp::Node::SharedPtr &, std::string &, bool) {}
        sensor_msgs::msg::JointState *get_joint_states() { return &msg_; }
        std::string controller_error_interpreter(int) { return "stub"; }

        int update_joint_states(bool)
        {
            msg_.position.resize(7);
            msg_.velocity.resize(7);
            msg_.effort.resize(7);
            for (int i = 0; i < 7; i++) {
                msg_.position[i] = 0.1 * (i + 1);
                msg_.velocity[i] = 0.01 * (i + 1);
                msg_.effort[i] = 10.0 * (i + 1);
            }
            return 0;
        }

        StubArm stub_;
        StubArm *arm = &stub_;
        int curr_state = 0, curr_err = 0, curr_mode = XARM_MODE::SERVO;

    private:
        sensor_msgs::msg::JointState msg_;
    };
}
