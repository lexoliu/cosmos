# Reference autopilot used by the script editor in spec 02 / spec 08.
# The processor reads orbital elements and radio commands each 20 Hz tick,
# then drives the main thruster to reach and circularise at TARGET_ALTITUDE_M.

import actuator
import orbit
import radio
import sensor
import system

TARGET_ALTITUDE_M = 100_000.0


def tick():
    msg = radio.recv(0)
    if msg is not None:
        system.log("info", f"cmd len={len(msg)}")

    elements = orbit.current()
    if elements.apoapsis_m < TARGET_ALTITUDE_M:
        actuator.thruster_set_power(1.0)
    elif elements.periapsis_m < TARGET_ALTITUDE_M:
        actuator.thruster_set_power(0.3)
    else:
        actuator.thruster_set_power(0.0)
