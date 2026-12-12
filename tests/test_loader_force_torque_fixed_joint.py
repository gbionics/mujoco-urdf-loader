import xml.etree.ElementTree as ET

import idyntree.bindings as idyntree
import mujoco
import numpy as np
import resolve_robotics_uri_py as rru

from mujoco_urdf_loader.loader import (
    ForceTorqueSensorCfg,
    URDFtoMuJoCoLoader,
    URDFtoMuJoCoLoaderCfg,
)
from mujoco_urdf_loader.urdf_fcn import get_mesh_path

GRAVITY = np.array([0.0, 0.0, -9.81])

# A two-link pendulum whose second link is split in two by a fixed joint, which
# is how URDF models describe a force/torque sensor in the middle of a link.
_FT_URDF = """
<robot name="ft_test_robot">
    <link name="base">
        <inertial>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <mass value="1.0"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
        </inertial>
    </link>
    <link name="upper">
        <inertial>
            <origin xyz="0 0 -0.25" rpy="0 0 0"/>
            <mass value="1.0"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
        </inertial>
    </link>
    <link name="lower">
        <inertial>
            <origin xyz="0.1 0.05 -0.2" rpy="0 0 0"/>
            <mass value="2.0"/>
            <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
        </inertial>
    </link>
    <joint name="shoulder" type="revolute">
        <parent link="base"/>
        <child link="upper"/>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <axis xyz="0 1 0"/>
        <limit lower="-3" upper="3" effort="100" velocity="10"/>
    </joint>
    <joint name="ft_sensor_joint" type="fixed">
        <parent link="upper"/>
        <child link="lower"/>
        <origin xyz="0 0 -0.5" rpy="0.3 -0.2 0.1"/>
    </joint>
</robot>
"""


def _write_ft_urdf(tmp_path) -> str:
    urdf_path = tmp_path / "ft_test_robot.urdf"
    urdf_path.write_text(_FT_URDF)
    return str(urdf_path)


def _static_sensor_wrench(model, data, sensor_name: str) -> np.ndarray:
    force = data.sensordata[model.sensor_adr[model.sensor(sensor_name).id] :][:3]
    torque_id = model.sensor(f"{sensor_name}_torque").id
    torque = data.sensordata[model.sensor_adr[torque_id] :][:3]
    return np.concatenate([force, torque])


def _hold_static(model, data, qpos_by_joint: dict):
    """Set a configuration and compute sensors with zero velocity/acceleration."""
    data.qpos[:] = 0.0
    data.qpos[3] = 1.0  # floating base identity quaternion
    for name, value in qpos_by_joint.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    mujoco.mj_inverse(model, data)


def test_force_torque_sensor_on_fixed_joint_measures_supported_weight(tmp_path):
    urdf_path = _write_ft_urdf(tmp_path)
    cfg = URDFtoMuJoCoLoaderCfg(
        observed_joints=["shoulder"],
        force_torque_sensors_cfg=[
            ForceTorqueSensorCfg(joint="ft_sensor_joint", sensor_name="ft")
        ],
    )
    loader = URDFtoMuJoCoLoader.load_urdf(urdf_path, str(tmp_path), cfg)

    # The child link of the fixed joint is kept as its own body, and the sensor
    # site sits at its origin (the fixed joint frame).
    lower_body = loader.mjcf.find(".//body[@name='lower']")
    assert lower_body is not None
    assert lower_body.find("./site[@name='ft_sensor_joint_ft_site']") is not None
    assert lower_body.find("./joint") is None
    # No placeholder left behind by the conversion.
    assert all(
        not site.attrib["name"].startswith("__") for site in loader.mjcf.iter("site")
    )

    model = mujoco.MjModel.from_xml_string(loader.get_mjcf_string())
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)

    for shoulder in [-1.0, 0.0, 0.7]:
        _hold_static(model, data, {"shoulder": shoulder})

        body_id = model.body("lower").id
        site_id = model.site("ft_sensor_joint_ft_site").id
        np.testing.assert_allclose(data.site_xpos[site_id], data.xpos[body_id])
        np.testing.assert_allclose(data.site_xmat[site_id], data.xmat[body_id])

        # The parent holds the child against gravity: the measured wrench is
        # minus the gravity wrench of the child, about the sensor origin,
        # expressed in the sensor frame.
        mass = model.body_subtreemass[body_id]
        com = data.subtree_com[body_id]
        sensor_pos = data.site_xpos[site_id]
        sensor_rot = data.site_xmat[site_id].reshape(3, 3)
        force_world = -mass * GRAVITY
        torque_world = -np.cross(com - sensor_pos, mass * GRAVITY)
        expected = np.concatenate(
            [sensor_rot.T @ force_world, sensor_rot.T @ torque_world]
        )

        np.testing.assert_allclose(mass, 2.0)
        np.testing.assert_allclose(
            _static_sensor_wrench(model, data, "ft"), expected, atol=1e-8
        )


def test_fixed_joint_child_is_still_fused_without_force_torque_sensor(tmp_path):
    urdf_path = _write_ft_urdf(tmp_path)
    cfg = URDFtoMuJoCoLoaderCfg(observed_joints=["shoulder"])
    loader = URDFtoMuJoCoLoader.load_urdf(urdf_path, str(tmp_path), cfg)

    assert loader.mjcf.find(".//body[@name='lower']") is None
    model = mujoco.MjModel.from_xml_string(loader.get_mjcf_string())
    np.testing.assert_allclose(model.body_subtreemass[model.body("upper").id], 3.0)


def test_ergocub_sn001_fixed_joint_force_torque_sensors_match_idyntree():
    urdf_path = str(
        rru.resolve_robotics_uri("package://ergoCub/robots/ergoCubSN001/model.urdf")
    )
    urdf_root = ET.parse(urdf_path).getroot()
    observed_joints = [
        joint.attrib["name"]
        for joint in urdf_root.findall("joint")
        if joint.attrib["type"] in ("revolute", "continuous")
    ]
    ft_joints = ["l_arm_ft_sensor", "r_arm_ft_sensor", "l_leg_ft_sensor"]
    child_of = {
        joint.attrib["name"]: joint.find("child").attrib["link"]
        for joint in urdf_root.findall("joint")
    }
    cfg = URDFtoMuJoCoLoaderCfg(
        observed_joints=observed_joints,
        force_torque_sensors_cfg=[
            ForceTorqueSensorCfg(joint=joint, sensor_name=joint) for joint in ft_joints
        ],
        all_missing_joints_as_sites=True,
    )
    loader = URDFtoMuJoCoLoader.load_urdf(urdf_path, get_mesh_path(urdf_root), cfg)
    model = mujoco.MjModel.from_xml_string(loader.get_mjcf_string())
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)

    # Reference: full iDynTree model, gravity wrench of the subtree past each sensor.
    idt_loader = idyntree.ModelLoader()
    assert idt_loader.loadModelFromFile(urdf_path)
    idt_model = idt_loader.model()
    kin_dyn = idyntree.KinDynComputations()
    assert kin_dyn.loadRobotModel(idt_model)

    children = {}
    for joint in urdf_root.findall("joint"):
        children.setdefault(joint.find("parent").attrib["link"], []).append(
            joint.find("child").attrib["link"]
        )

    def subtree(link):
        return [link] + [l for c in children.get(link, []) for l in subtree(c)]

    rng = np.random.default_rng(0)
    for _ in range(3):
        q = {}
        for name in observed_joints:
            jid = model.joint(name).id
            low, high = model.jnt_range[jid] if model.jnt_limited[jid] else (-1, 1)
            q[name] = rng.uniform(low, high)
        _hold_static(model, data, q)

        s = idyntree.VectorDynSize(idt_model.getNrOfDOFs())
        s.zero()
        for name, value in q.items():
            joint = idt_model.getJoint(idt_model.getJointIndex(name))
            s.setVal(joint.getDOFsOffset(), value)
        ds = idyntree.VectorDynSize(idt_model.getNrOfDOFs())
        ds.zero()
        gravity = idyntree.Vector3()
        gravity.zero()
        gravity.setVal(2, GRAVITY[2])
        kin_dyn.setRobotState(
            idyntree.Transform.Identity(), s, idyntree.Twist(), ds, gravity
        )

        for joint in ft_joints:
            child = child_of[joint]
            sensor_tf = kin_dyn.getWorldTransform(child)
            sensor_pos = sensor_tf.getPosition().toNumPy()
            sensor_rot = sensor_tf.getRotation().toNumPy()

            force = np.zeros(3)
            torque = np.zeros(3)
            for link in subtree(child):
                link_idx = idt_model.getLinkIndex(link)
                if link_idx < 0:
                    continue  # additional frame, no mass
                inertia = idt_model.getLink(link_idx).getInertia()
                link_tf = kin_dyn.getWorldTransform(link)
                com = (
                    link_tf.getPosition().toNumPy()
                    + link_tf.getRotation().toNumPy()
                    @ inertia.getCenterOfMass().toNumPy()
                )
                weight = inertia.getMass() * GRAVITY
                force += weight
                torque += np.cross(com - sensor_pos, weight)
            expected = np.concatenate([sensor_rot.T @ -force, sensor_rot.T @ -torque])

            site_id = model.site(f"{joint}_ft_site").id
            np.testing.assert_allclose(data.site_xpos[site_id], sensor_pos, atol=1e-5)
            np.testing.assert_allclose(
                _static_sensor_wrench(model, data, joint), expected, atol=1e-3
            )
