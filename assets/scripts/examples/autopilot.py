# Reference autopilot used by the script editor in spec 02 / spec 08.
# The processor reads altitude and velocity, then drives the main thruster
# to capture a target altitude with a circularisation burn.

TARGET_ALTITUDE_M = 100_000.0


def step():
    altitude_m = sensor.gps()[1]
    if altitude_m < TARGET_ALTITUDE_M:
        thruster.set_power(1.0)
        return

    elements = orbit.current()
    if elements.periapsis < TARGET_ALTITUDE_M:
        thruster.set_power(0.3)
    else:
        thruster.set_power(0.0)


while True:
    step()
    system.yield_tick()
