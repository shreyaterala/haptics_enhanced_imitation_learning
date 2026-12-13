# haptics_enhanced_imitation_learning

## Bilateral Teleoperation
Follow the installation instructions from [the bilateral_teleop branch of https://github.com/noahdrakes/sawIntuitiveResearchKit](https://github.com/noahdrakes/sawIntuitiveResearchKit/tree/bilateral_teleop)

```
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
cd src/dvrk/dvrk_config_jhu/jhu-dVRK
ros2 run dvrk_robot dvrk_system -j system-MTMR-PSM2-bilateral-teleop.json -m manager-MTMR-PSM2-bilateral-ros.json -K -C -p 0.001 -e IRE_IPYTHON
run study_gui.py
```
## Force Sensor
Follow the setup instructions from [the sawATIForceSensor repository](https://github.com/jhu-saw/sawATIForceSensor)

## Data Collection
### ROS topics being collected
* Action Space
  * /PSM2/measured_js – measured joint position, velocity, and effort (only use position & velocity)
  * /PSM2/jaw/measured_js – measured jaw position, velocity, and effort (only use position & velocity)
* State Space
  * /PSM2/setpoint_js – commanded joint position, velocity, and effort (only use position & velocity)
  * /PSM2/jaw/setpoint_js – commanded jaw position, velocity, and effort (only use position & velocity)
* PSM Force Topics
  * /PSM2/spatial/measured_cf - spatial measured force/torque
  * /PSM2/body/measured_cf - body measured force/torque
  * /PSM2/gravity_compensation/setpoint_js – commanded gravity compensation
    * used as joint_force = arm_effort – gravity_compensation
    * arm_effort = joint effort from measured_js
* External Force Topics
  * /measured_cf - Cartesian force (x, y, z) | 3 | ATI NetFT
* Wrist Cameras
  * /wrist/cam1/image_raw – wrist camera 1
  * /wrist/cam2/image_raw – wrist camera 2
* Stereo Endoscope
  * /console1/right/image_raw
  * /console1/left/image_raw

### Data collection instructions
1. start publishing stereo camera topics 
```
source /opt/ros/jazzy/setup.bash 
cd ~/ros2_ws  
source install/setup.bash 
ros2 launch dvrk_video decklink_stereo_goovis.launch.py stereo_rig_name:=console1 
```

2. start publishing wrist camera topics
 ```
source dvrk_venv/bin/activate
source /opt/ros/jazzy/setup.bash
cd ~/haptics_enhanced_imitation_learning/data_collection
python wrist_cameras_video.py
```

3. start publishing force sensor topic
```
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws  
source install/setup.bash 
ros2 run ati_ft ati_ft -i 192.168.1.1 -r 0.001
```
* re-bias the sensor at startup

4. start teleop/bilateral teleop
```
  cd ~/ros2_ws
  source /opt/ros/jazzy/setup.bash
  source install/setup.bash
  cd src/dvrk/dvrk_config_jhu/jhu-dVRK
  ros2 run dvrk_robot dvrk_system -j system-MTMR-PSM2-bilateral-teleop.json -m manager-MTMR-PSM2-bilateral-ros.json -K -C -p 0.001 -e IRE_IPYTHON
  run study_gui.py
```

5. start data collection
* **Option A: PyQt Graphical Interface (Recommended)**
```bash
source dvrk_venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
cd ~/haptics_enhanced_imitation_learning/data_collection
python record_gui.py
```
*You can also launch the GUI via `python record_dvrk_episodes.py --gui`.*

* **Option B: Terminal / CLI Mode (Headless / SSH)**
```bash
source dvrk_venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
cd ~/haptics_enhanced_imitation_learning/data_collection
python record_dvrk_episodes.py --no-gui --psm PSM2 --fps 1000 --image_fps 20 --seconds_per_episode 10
```
Press `q` to start recording a trial. Once the trial finishes, the script will show the capture statistics and prompt you to `Save episode_XXX? [Y/n]` or discard it.

### Replaying recorded episodes
To validate and list the recorded trajectories without moving the robot:
```bash
python replay_hdf5_episodes.py /path/to/episode_directory
```

To view the recorded video alongside synchronized observed joint position (`qpos`), commanded action, joint velocity, and force/torque plots without moving the robot:
```bash
python replay_hdf5_episodes.py /path/to/episode_directory --visualize
```
The viewer uses the `left` camera when available (otherwise the first camera); select a different feed with `--camera right`, `--camera wrist_1`, or `--camera wrist_2`.

For the HDF5 episodes recorded by the CIS2 dVRK recorder, use `replay_old_hdf5_episodes.py`. It defaults to `/home/vkamath7/cis2_haptics/CIS2_Haptics_Enhanced_Imitation_Learning/act_dvrk/data_recording/dvrk_dataset` and handles the recorder's one-image-per-action layout and BGR camera frames. Its viewer displays observed joint position (`qpos`) beside the commanded action:
```bash
python replay_old_hdf5_episodes.py --visualize
```
You can pass another episode directory as the first argument. To move the robot through the recorded commands instead of only visualizing them, use `--execute`. Before each episode, the script moves to the mean of the episodes' first recorded joint positions; verify the robot is enabled and the motion path is clear before confirming:
```bash
python replay_old_hdf5_episodes.py --execute
```

To replay each `episode_*.hdf5` in filename order on a dVRK PSM, first source the ROS 2 and dVRK environments as above, then explicitly enable playback:
```bash
python replay_hdf5_episodes.py /path/to/episode_directory --psm PSM2 --execute
```
Live robot playback also opens the synchronized viewer. The script asks for confirmation before playback and before each episode. Before replaying each episode, it moves the arm and jaw to the mean of `observations/qpos[0]` across the input directory using `move_jp`; verify the robot is enabled and the motion path is clear before confirming. This is not a homing or recovery motion. `--speed` changes playback speed relative to recorded timestamps (for example, `--speed 0.5` plays at half speed). Playback sends only the recorded `/action` joint positions (six arm joints and one jaw joint); recorded images, forces, and measured states are displayed, not sent to the robot.