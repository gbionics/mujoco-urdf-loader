import os
import tempfile
import xml.etree.ElementTree as ET
from typing import List, Optional

import mujoco

# Prefix of the placeholder sites/sensors used to keep static bodies unfused.
_KEEP_BODY_PREFIX = "__keep_body__"


def load_urdf_into_mjcf(
    robot_urdf: ET.Element, static_bodies_to_keep: Optional[List[str]] = None
) -> ET.Element:
    """
    Convert a URDF into MJCF using the MuJoCo compiler.

    Args:
        robot_urdf (ET.Element): The URDF root element.
        static_bodies_to_keep (List[str]): Names of bodies attached to their parent
            by a fixed joint that must not be fused into the parent (MuJoCo fuses
            static bodies by default when loading a URDF). This is needed, for
            example, to measure the wrench transmitted across a fixed joint with
            a force/torque sensor.

    Returns:
        ET.Element: The MJCF root element.
    """
    model_str = ET.tostring(robot_urdf, encoding="unicode", method="xml")

    if static_bodies_to_keep:
        # MuJoCo does not fuse a static body that holds the site of a force/torque
        # sensor, since fusing would remove the joint the sensor measures across.
        # Add a placeholder site + sensor to each body to keep, compile, and
        # remove the placeholders from the saved MJCF afterwards.
        spec = mujoco.MjSpec.from_string(model_str)
        for body_name in static_bodies_to_keep:
            body = spec.body(body_name)
            if body is None:
                raise ValueError(f"Body {body_name} not found in the model.")
            site_name = f"{_KEEP_BODY_PREFIX}{body_name}"
            body.add_site(name=site_name)
            spec.add_sensor(
                name=site_name,
                type=mujoco.mjtSensor.mjSENS_FORCE,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=site_name,
            )
        spec.compile()
        mjcf_file = ET.fromstring(spec.to_xml())
        _remove_keep_body_placeholders(mjcf_file)
        return mjcf_file

    model = mujoco.MjModel.from_xml_string(model_str)

    # Use delete=False to allow mujoco to write to the file on Windows
    # (Windows doesn't allow opening a file that's already open)
    f = tempfile.NamedTemporaryFile(mode="w+", suffix=".xml", delete=False)
    try:
        f.close()  # Close the file so mujoco can write to it
        mujoco.mj_saveLastXML(f.name, model)
        mjcf_file = ET.parse(f.name).getroot()
    finally:
        os.unlink(f.name)  # Clean up the temp file

    return mjcf_file


def _remove_keep_body_placeholders(mjcf: ET.Element) -> None:
    """Remove the placeholder sites and sensors added by load_urdf_into_mjcf."""
    for parent in list(mjcf.iter()):
        for child in list(parent):
            if child.attrib.get("name", "").startswith(_KEEP_BODY_PREFIX):
                parent.remove(child)
    sensor = mjcf.find("sensor")
    if sensor is not None and len(sensor) == 0:
        mjcf.remove(sensor)
