# A flat surface to wipe: the glass of one window pane or a whiteboard, as perception reports it (in simulation: the
# scene's ground truth).
# Published on /window (reliable, transient local: late subscribers get the last window).

# frame_id: the frame of the pose, normally link_base (the arm base)
std_msgs/Header header

# Centre of the glass surface. Orientation: x along the width, y up along the height,
# z the glass normal pointing out of the glass towards the robot.
geometry_msgs/Pose pose

# What the surface is: decides which obstacles are around it (frame and sill, or a board on a wall). Empty = window.
string KIND_WINDOW=window
string KIND_BOARD=board
string kind

# Size of the surface to wipe (visible glass, or the board inside its frame) [m], along x and y of the pose
float64 width
float64 height
