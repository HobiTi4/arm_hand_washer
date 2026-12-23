# A window to wipe: the glass of one window pane, as perception reports it (in simulation: the scene's ground truth).
# Published on /window (reliable, transient local: late subscribers get the last window).

# frame_id: the frame of the pose, normally link_base (the arm base)
std_msgs/Header header

# Centre of the glass surface. Orientation: x along the width, to the right seen from the robot, y up along the height,
# z the glass normal pointing out of the glass towards the robot.
geometry_msgs/Pose pose

# Size of the visible glass [m], along x and y of the pose
float64 width
float64 height
