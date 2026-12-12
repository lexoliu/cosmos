# 08. Industry, Scripting, and Automation

## Industry model

The industry design is a major part of the game identity. It is not optional late-game flavour — it is one of the central progression systems, interleaved with exploration and survival from the earliest hours.

The design provides four layers of engineering capability, each strictly more powerful than the last:

1. **Signal/logic layer** (redstone-like but stronger): wires, gates, sensors, actuators, timers.
2. **Mechanical layer** (Space Engineers style): motors, pistons, hinges, rotators.
3. **Logistics layer** (Factorio style): conveyors, sorters, containers, pipes, pumps, recipe machines.
4. **Computation layer** (beyond redstone): processing blocks + Python scripting + advanced Wasm deployment, full programmatic control.

A single production line can smoothly evolve from manual → mechanical → electrical → scripted as the player progresses.

## Signal system

### Signal types

Defined in `core/src/signal.rs` as part of `MaterialDef`:

```
SignalStrength = u8          // 0-15
SignalChannel  = u8          // 0-15 (16 independent channels)

SignalBehavior {
    None,                                // does not participate in signal network
    Wire { max_channels: u8 },           // propagates signal, attenuates 1 per block
    Source { strength: SignalStrength }, // constant source: switch, button, pressure plate
    Gate(GateKind),                      // logic gate
    Sensor(SensorKind),                  // reads world state
    Actuator(ActuatorKind),              // acts on world
    Timer { period_ticks: u32 },         // periodic pulse
}

GateKind { And, Or, Not, Xor, Latch, Comparator }
SensorKind { Temperature, Light, Pressure, EntityDetect, ItemDetect }
ActuatorKind { Piston, Motor, Valve, Lamp, Dispenser }
```

**TOML serialisation**: `SignalBehavior` is represented in `materials.toml` as flat fields with a custom `Deserialize` implementation:

```toml
signal_type = "wire"
signal_max_channels = 16
# or
signal_type = "gate"
signal_gate_kind = "and"
# or
signal_type = "none"           # default, can be omitted
```

### Signal network update

`industry/src/signal_network.rs`:

- Each tick traverses active signal chunks (`ActiveChunks[SimKind::Signal]`).
- BFS propagation from sources along wires with per-block attenuation.
- Logic gate evaluation: read input-face signals → compute based on `GateKind` → write output-face signal.
- Wire blocks support 16 channels (colours) — different channels on the same wire do not interfere.
- Update frequency: every game tick (20 Hz).
- Signal change → triggers actuator actions (dispatched to physics/mechanical systems).
- **Parallel optimisation**: disconnected signal subgraphs (unconnected wire groups) are processed in parallel via `rayon::par_iter` BFS.

## Mechanical components

`industry/src/mechanical.rs`:

```
MechanicalState {
    kind: MechanicalKind,
    signal_input: SignalStrength,
    current_value: f32,                 // current state (piston extension m, motor angular vel rad/s, etc.)
    target_value: f32,                  // target (set by signal or script)
}

MechanicalKind {
    Piston { max_extension_m: u8 },
    Motor { max_angular_velocity_rad_per_s: f32 },
    Hinge { max_angle_rad: f32 },
    Rotator,                            // 360° continuous rotation
}
```

- Signal-driven: signal strength 0 → fully retracted/stopped, 15 → max extension/max velocity.
- Physics coupling: mechanical state changes → VoxelBody system updates associated voxel positions.
- Motor + wheel → drivable vehicle (VoxelBody from Physics provides the rigid body support).
- Piston/hinge + structural connectivity → physically correct movable structures (gates, bridges, elevators).

## Logistics network

`industry/src/logistics.rs`:

```
ItemStack {
    material: MaterialId,
    count: u16,
}

LogisticsKind {
    Belt { direction: Direction, speed_m_per_s: f32 },
    Sorter { filter: Option<MaterialId> },
    Container { capacity: u16 },
    Pipe { fluid_only: bool },
    Pump { rate_m3_per_s: f32 },
    Hopper,
}

LogisticsState {
    kind: LogisticsKind,
    items: SmallVec<[ItemStack; 4]>,
    powered: bool,
}
```

- **Conveyor visual**: items appear as small voxel models moving along the belt (pure overlay animation, no ECS entities).
- **Sorter**: reads passing item MaterialId → matches filter → diverts to side output.
- **Container**: supports script API (`container.list()`, `container.insert()`, `container.extract()`).
- **Pipes + pumps**: unified with the simulation layer's fluid system — pipe-internal fluid follows the same physics rules.
- **Tick update**: items advance along belt at `speed_m_per_s` → reach end/sorter → routing decision.
- **Backpressure**: output buffer full → machine stops producing (prevents infinite production).

## Machine and recipe system

### Recipe definitions

`core/src/recipe.rs`:

```
RecipeId = u16

RecipeDef {
    name: String,                       // i18n key
    machine_material: MaterialId,
    inputs: Vec<RecipeSlot>,
    outputs: Vec<RecipeSlot>,
    duration_ticks: u32,
    energy_per_tick_j: f32,             // 0 = no power needed
    min_temperature_k: Option<f32>,
}

RecipeSlot {
    material: MaterialId,
    count: u16,
}

RecipeRegistry { /* loads from recipes.toml, fail-fast on undefined references */ }
```

`assets/recipes.toml` defines all recipes as data.

### Machine runtime

`industry/src/machine.rs`:

```
MachineState {
    recipe: Option<RecipeId>,
    progress: u32,
    input_buffer: SmallVec<[ItemStack; 4]>,
    output_buffer: SmallVec<[ItemStack; 4]>,
    powered: bool,
    temperature_k: f32,
}

MachineStatus { Idle, Working, Blocked, Unpowered }
```

Machine tick: check input_buffer satisfies recipe → has power / has temperature → progress++ → complete → produce to output_buffer. Output buffer full → stop working (backpressure). Hopper/conveyor auto-extracts output → machine resumes.

### Machine catalogue (data-driven via TOML)

| Machine | Function | Age |
|---|---|---|
| Stone mill | Ore → crushed powder | Stone |
| Furnace | Powder/ore + fuel → ingot (requires temperature) | Metallurgy |
| Casting table | Ingot → tool/part mould | Metallurgy |
| Steam engine | Water + fuel → mechanical energy (drives belts/pistons) | Steam |
| Crusher | Ore → 2× powder (electric, doubles yield) | Electrical |
| Press | Ingot → plate/wire/tube (electric) | Electrical |
| Chemical reactor | Multiple inputs → composite materials/fuel/plastic | Electrical |
| Assembler | Parts → complex components (circuit board, motor, sensor) | Electrical |
| 3D printer | Metal powder/plastic → precision parts | Space |

## Power network

`industry/src/power.rs`:

```
PowerNetwork {
    id: u64,
    generators: SmallVec<[WorldPos; 8]>,
    consumers: SmallVec<[WorldPos; 32]>,
    total_supply_w: f32,
    total_demand_w: f32,
    satisfaction: f32,                  // supply / demand ratio, clamped to 1.0
}
```

- **Wire blocks**: connected wire blocks form a power network (Union-Find maintains connectivity).
- **Generators**: fuel generator (combustion → electricity), solar panel (light → electricity), nuclear reactor (late-game).
- **Consumers**: all machines with `energy_per_tick_j > 0`, plus lights, heaters, sensors.
- **Load balancing**: `satisfaction = min(supply / demand, 1.0)`.
  - satisfaction < 1.0 → all consumers proportionally throttled (brownout, not blackout).
  - satisfaction = 0 → complete shutdown.
- Power networks update per-chunk; cross-chunk wires synchronise via ChunkMessage.
- Each tick: tally supply/demand → compute satisfaction → broadcast to all consumers.
- **Visual feedback**: wire blocks glow faintly when powered (dynamic emission adjustment), go dark when unpowered.

## Agriculture

Agriculture is a subsystem of `cosmos-industry`, using sparse overlays rather than extending every voxel.

### Crop definitions

`core/src/crop.rs`:

```
CropId = u16

CropStageDef {
    duration_ticks: u32,
    model_material: MaterialId,
    min_light: f32,
    min_temperature_k: f32,
    max_temperature_k: f32,
    water_per_tick: f32,
    nutrient_per_tick: f32,
}

CropDef {
    name: String,                       // i18n key
    stages: Vec<CropStageDef>,
    yield_material: MaterialId,
    yield_count: u8,
    seed_material: MaterialId,
    can_ratoon: bool,                   // regrows after harvest (e.g., sugarcane)
}

CropRegistry { /* loads from crops.toml */ }
```

`assets/crops.toml` defines approximately 15 initial crops with full growth parameters.

### Agriculture overlay

`industry/src/agriculture.rs`:

```
CropState {
    crop_id: CropId,
    stage: u8,
    progress: u32,
    water_deficit: f32,
    nutrient_deficit: f32,
}

SoilState {
    moisture: f32,                      // 0..1
    nutrient: f32,                      // 0..1
}

ChunkAgriData {
    crops: FxHashMap<LocalPos, CropState>,
    soils: FxHashMap<LocalPos, SoilState>,
}
```

**Design decision**: overlay, not voxel extension. Rationale:

- Vast majority of voxels are not farmland — extending Voxel struct wastes memory.
- Agriculture updates at lower frequency than thermal/fluid, enabling independent scheduling.
- Overlay FxHashMap allocated only for chunks containing farmland — memory ≈ O(actual farmland count).

### Growth tick

Registered in `ActiveChunks[SimKind::Agriculture]`. Each tick (or every 4 ticks for CPU savings):

1. Read voxel temperature from `ChunkData`.
2. Compute light: cast a short ray along local radial `+r_hat` accumulating optical transmittance `Π (1.0 - MaterialDef.optical.opacity)` (so transparent glass greenhouse roofs transmit sunlight while opaque rock blocks it), plus inverse-square irradiance from nearby emissive voxels (`emission > threshold`).
3. Read `SoilState.moisture` and `.nutrient`.
4. If all conditions meet `CropStageDef` requirements → `progress += 1`.
5. If conditions unmet → accumulate deficit (affects yield, does not immediately kill).
6. `progress >= duration_ticks` → advance stage, update voxel appearance material.
7. Final stage complete → mark "harvestable" (player right-click or automated harvester).

Soil moisture naturally evaporates each tick (temperature-dependent) + consumed by crops. Soil nutrient is only consumed by crops (restored by fertiliser blocks / compost). When chunks reload after offline time, the catch-up rule from spec 07 advances each crop by `min(N, time_to_next_stage)` ticks analytically rather than tick by tick.

### Irrigation coupling

- Water fluid flowing into farmland-adjacent voxels → `SoilState.moisture` increases.
- Irrigation pipes (pipe blocks + pump) enable remote water delivery to farming areas.
- Coupled with the unified fluid system: `fluid_level > 0` and material is water → auto-moistens adjacent soil.
- Over-irrigation: moisture > 0.9 → slowed growth (root oxygen deprivation).

### Greenhouse mechanism

Leverages existing simulation systems:

- Enclosed space (airtight room) + heater → controllable temperature.
- Artificial light blocks (voxels with emission > threshold) → satisfy crop light requirements.
- Enables cross-planet agriculture (farming on frozen or desert planets).

## Scripting system

### Execution engine

The scripting system is based on a **unified host capability model** with two execution runtimes:

- **RustPython** for Python-first interactive scripting: immediate feedback, editable source-of-truth, in-game debugging.
- **Wasmtime component execution** for advanced Wasm deployment: efficient long-running controllers, stronger runtime budgeting, native-code cache restore.
- **A shared gameplay capability surface** bound through WIT for the Wasm-side runtime and mirrored into RustPython objects/modules for Python.

Python is a first-class player-facing language. Wasm is an advanced deployment target for expert players and high-efficiency automation hubs.

**Capability-based sandbox**: no WASI permissions by default. No file access, no network access. Only the game API is exposed, regardless of runtime.

### Compilation flow

1. Player writes script in the in-game editor (client-side).
2. Player chooses a runtime target: **Python / RustPython** for immediate interactive execution, or **Wasm** for advanced deployment and lower runtime cost.
3. Client uploads `editor_buffer` (player-visible editable text) and `program` (the executable payload).
4. **Server** validates the program according to `program`:
   - Python: parse/compile to RustPython bytecode, enforce size/module restrictions.
   - Wasm: validate component bytes via Wasmtime (format, version, size limits, component-model compatibility against the processor WIT world).
5. Server instantiates and runs the selected runtime through one shared host capability interface.
6. On server restart: reload Python programs from `ScriptProgram::Python` or Wasm programs from `ScriptProgram::Wasm` + compiled cache, then resume.

Size limits remain runtime-specific and configurable; Python source and Wasm component payloads are budgeted independently.

### Compute chips and execution budgets

Scripts are not "free." A processing block must have a **compute chip** installed before it can execute. Chip quality determines:

| Parameter | Controlled by chip tier |
|---|---|
| Compute budget per tick | Higher tier = more budget |
| Maximum runtime memory | Higher tier = larger memory |
| Concurrency / execution slots | Higher tier = more parallel capacity |
| Infrastructure cost | Higher tier = more power, cooling, physical space |

Runtime mapping (strictly deterministic, zero wall-clock timers):

- **Wasm** enforces per-tick compute budget via Wasmtime deterministic fuel and enforces `max_memory_bytes` / `max_table_elements` via `wasmtime::Store::limiter`.
- **Python** enforces per-tick compute budget via deterministic RustPython VM bytecode instruction-step counters (active during both top-level module initialisation and `tick()`) and a custom bounded heap allocator, with dangerous builtins (`eval`, `exec`, `compile`, unrestricted `__import__`) removed. There are **no** wall-clock watchdog threads and **no** AST-rewriting generators.
- For the same chip tier, Wasm consumes fewer budget units per operation than Python, rewarding advanced deployment without hiding Python from beginners.

Chip tiers:

| Chip | Source planet | Capability |
|---|---|---|
| Stone Logic Chip | Early-game basic materials | Low fuel, simple state machines and timers only |
| Silicon Control Chip | Mid-game industrial chain | Standard automation controller |
| Cryo Compute Chip | Frozen planet exclusive | Higher fuel, lower energy draw |
| Radiation-hardened AI Chip | Radiation planet exclusive | High-end scripting, robot control, scheduling hubs |

### Global compute-budget enforcement

The total script compute budget per tick is `ServerConfig.script_fuel_ceiling_per_tick` (a deterministic fuel/step total rather than a wall-clock microsecond timer, calibrated so full saturation stays within ~5 ms on target hardware). Only **currently running** (`running == true`) processors participate in budget allocation — stopped processors consume zero budget.

When `Σ active_chip_budget > script_fuel_ceiling_per_tick`, the engine applies a deterministic priority sort and trims excess:

1. **Priority class**, highest first:
   - `LifeSupport`: processors flagged as life-support critical (oxygen control, pressurisation, thermal regulation).
   - `Active`: scripts that produced actuator/signal/display effects within the last 200 ticks.
   - `Idle`: scripts polling without state-changing output.
2. **Power and cooling state**: a processor under power brownout (`satisfaction < 0.5`) or outside its chip's thermal operating band starts at 50% of its nominal chip budget.
3. **Region activity**: processors in chunks with no player within 128 chunks drop to 10% budget.

Trimming proceeds from the bottom of the sorted list until `Σ granted <= ceiling`.

**Overbudget & circuit-breaker semantics**: scripts use an explicit per-tick callback (`tick()`). If a single `tick()` invocation exhausts its granted fuel/step quota, that tick's invocation terminates cleanly, uncommitted actuator effects from the aborted tick are discarded, persistent state in linear memory / globals / `disk` remains intact for the next tick, and a quota trap is recorded. Any script that traps (quota exhaustion, out-of-memory, panic/exception) **three times within 1 200 ticks (60 s)** trips the circuit-breaker: `running` is set to `false` and a `ScriptError` is broadcast to the owner.

### Safe local AOT compilation cache

Wasmtime `Component::deserialize` executes raw native machine code and is **unsafe on untrusted bytes**. Therefore:

- `ScriptRecord` in `world.redb`, save `.zip` exports, and network packets **never** carry serialized native code — only validated `ScriptProgram::Wasm { component_bytes }` or `ScriptProgram::Python { source }`.
- Host-side AOT caching is strictly an ephemeral local cache under `dirs::cache_dir()/cosmos/wasm-aot/`, keyed by `blake3(wasmtime_version || engine_precompile_compatibility_hash || component_bytes)` and populated solely by the local process's own `Engine::precompile_component`.

### Execution scheduling and non-blocking I/O

- Each 20 Hz engine tick dispatches active processors across a **dedicated script worker pool** (separate from simulation `rayon` workers; Python interpreters own per-instance `Send` state without `!Send` cross-thread aliasing).
- Every script exports `tick()`, called once per engine tick. Cross-tick state lives in Python module globals, Wasm linear memory, or persistent `disk` pages — all of which survive chunk unload and server restart (unlike mid-stack call frames).
- **Non-blocking host I/O**: `radio.recv(channel)` returns `option<list<u8>>` (`None` in Python) immediately when no packet is queued; `disk.read(addr)` / `disk.write(addr, data)` accesses processor-local paged memory synchronously within the tick's step/fuel quota.

## Processor WIT world

The single source of truth for the script API lives at `assets/wit/processor.wit`. Wasm components target this world directly, and the RustPython host bindings expose the exact same modules, parameter orders, relative `s16` block offsets, and SI units (`rad/s`, `m`, `K`, `Pa`, `W`):

```wit
package cosmos:processor@0.1.0;

interface types {
    record vec3 { x: f32, y: f32, z: f32 }
    record world-pos { x: s64, y: s64, z: s64 }
    record orbit-elements {
        semi-major-axis-m: f64,
        eccentricity: f64,
        inclination-rad: f64,
        periapsis-m: f64,
        apoapsis-m: f64,
    }
    record hohmann-plan {
        burn1-dv: f64,
        burn2-dv: f64,
        transfer-time-s: f64,
    }
    record radar-contact { id: u64, pos: vec3, velocity: vec3 }
    record creature-info { id: u64, species: string, pos: vec3, health: f32 }
    enum machine-status { idle, working, blocked, unpowered }
    enum log-level { trace, debug, info, warn, error }
}

interface sensor {
    use types.{vec3, world-pos, radar-contact, creature-info};

    distance: func() -> f32;
    gps: func() -> world-pos;
    velocity: func() -> vec3;
    temperature: func() -> f32;                             // kelvin
    pressure: func() -> f32;                                // pascal
    voxel: func(dx: s16, dy: s16, dz: s16) -> u16;          // solid MaterialId at relative offset
    radar: func(range-m: f32) -> list<radar-contact>;
    creatures: func(range-m: f32) -> list<creature-info>;
}

interface actuator {
    motor-set-angular-velocity: func(dx: s16, dy: s16, dz: s16, rad-per-s: f32);
    piston-set-target: func(dx: s16, dy: s16, dz: s16, extension-m: f32);
    hinge-set-angle: func(dx: s16, dy: s16, dz: s16, angle-rad: f32);
    thruster-set-power: func(fraction: f32);
    weapon-fire: func();
    weapon-target-nearest-creature: func(range-m: f32);
    weapon-target-creature: func(creature-id: u64);
    builder-place: func(dx: s16, dy: s16, dz: s16, material-id: u16);
    builder-remove: func(dx: s16, dy: s16, dz: s16);
}

interface radio {
    send: func(channel: u8, payload: list<u8>);
    recv: func(channel: u8) -> option<list<u8>>;            // non-blocking: none when queue is empty
}

interface disk {
    read: func(addr: u32) -> list<u8>;
    write: func(addr: u32, data: list<u8>);
}

interface system {
    use types.{log-level};
    tick: func() -> u64;
    self-id: func() -> u64;
    log: func(level: log-level, message: string);
}

interface display {
    print: func(message: string);
    clear: func();
    pixel: func(x: u32, y: u32, rgba: u32);
}

interface agri {
    soil-moisture: func(dx: s16, dy: s16, dz: s16) -> f32;
    soil-nutrient: func(dx: s16, dy: s16, dz: s16) -> f32;
    crop-stage: func(dx: s16, dy: s16, dz: s16) -> u8;
    crop-harvestable: func(dx: s16, dy: s16, dz: s16) -> bool;
    harvest: func(dx: s16, dy: s16, dz: s16);
    plant: func(dx: s16, dy: s16, dz: s16, seed-id: u16);
    fertilize: func(dx: s16, dy: s16, dz: s16);
}

interface signal-io {
    read: func(dx: s16, dy: s16, dz: s16, channel: u8) -> u8;
    write: func(dx: s16, dy: s16, dz: s16, channel: u8, value: u8);
}

interface logistics-io {
    container-list: func(dx: s16, dy: s16, dz: s16) -> list<tuple<u16, u16>>;
    container-insert: func(dx: s16, dy: s16, dz: s16, material-id: u16, count: u16) -> u16;
    container-extract: func(dx: s16, dy: s16, dz: s16, material-id: u16, count: u16) -> u16;
    belt-speed: func(dx: s16, dy: s16, dz: s16) -> f32;
    sorter-set-filter: func(dx: s16, dy: s16, dz: s16, material-id: u16);
}

interface machine-io {
    use types.{machine-status};
    status: func(dx: s16, dy: s16, dz: s16) -> machine-status;
    progress: func(dx: s16, dy: s16, dz: s16) -> f32;      // 0..1
    set-recipe: func(dx: s16, dy: s16, dz: s16, recipe-name: string);
}

interface power-io {
    supply: func(dx: s16, dy: s16, dz: s16) -> f32;         // watts
    demand: func(dx: s16, dy: s16, dz: s16) -> f32;         // watts
    satisfaction: func(dx: s16, dy: s16, dz: s16) -> f32;   // 0..1
}

interface orbit {
    use types.{orbit-elements, hohmann-plan};
    current: func() -> orbit-elements;
    hohmann: func(target-altitude-m: f64) -> hohmann-plan;
    circularize: func() -> f64;
}

interface random {
    /// Deterministic Pcg64 seeded by (world_seed, processor_pos, tick).
    next-u64: func() -> u64;
    next-f32: func() -> f32;
}

world processor {
    import sensor;
    import actuator;
    import radio;
    import disk;
    import system;
    import display;
    import agri;
    import signal-io;
    import logistics-io;
    import machine-io;
    import power-io;
    import orbit;
    import random;

    /// Invoked once per 20 Hz engine tick on active processors.
    export tick: func();
}
```

### Python 1:1 module surface

Python modules mirror the WIT interfaces 1:1 with snake_case identifiers (`sensor`, `actuator`, `radio`, `disk`, `system`, `display`, `agri`, `signal_io`, `logistics_io`, `machine_io`, `power_io`, `orbit`, `random`) and define `def tick():`:

```python
import actuator
import orbit
import radio
import sensor
import system

TARGET_ALTITUDE_M = 100_000.0

def tick():
    msg = radio.recv(0)                     # returns bytes or None immediately
    if msg is not None:
        system.log("info", f"cmd len={len(msg)}")

    elements = orbit.current()
    if elements.apoapsis_m < TARGET_ALTITUDE_M:
        actuator.thruster_set_power(1.0)
    elif elements.periapsis_m < TARGET_ALTITUDE_M:
        actuator.thruster_set_power(0.3)
    else:
        actuator.thruster_set_power(0.0)
```

A reference autopilot using these calls lives at `assets/scripts/examples/autopilot.py` and is loaded into the script editor as a starter template (referenced from spec 02).

### Dual-runtime design rules

- There is exactly **one** gameplay semantics layer for scripting. Python and Wasm are two front-ends to the same host behaviour.
- A capability available in Python must have the same behaviour in Wasm, and vice versa, unless explicitly marked experimental in the WIT file.
- Python is optimised for iteration and readability.
- Wasm is optimised for deployment efficiency, lower budget usage, and expert-authored controllers.
- Players may prototype in Python and later migrate hot-path controllers to Wasm without changing game-side semantics.

### Script editor UI

- egui panel: code editing area (monospace font + syntax highlighting) + output terminal + run/stop/reset buttons + runtime target selector (`Python` / `Wasm`).
- UI prominently displays: installed chip tier / fuel_per_tick / memory limit / power status.
- Local edit in Python mode runs immediately through RustPython for interactive feedback.
- Local edit in Wasm mode is an authoring buffer only; save stores the executable Wasm component separately from the text buffer.
- Save sends `editor_buffer + program` to server.
- Error messages display in terminal panel, distinguishing:
  - Python parse/runtime errors.
  - Wasm validation/component build errors.
  - Server validation errors.
  - Runtime traps / overbudget pauses / API errors.

## Multi-language support

While Python is the default player-facing language, the Wasm runtime accepts any toolchain that emits a component satisfying the `processor` WIT world:

- Rust (native wasm target).
- TinyGo.
- AssemblyScript.
- Any future wasm-targeting language.

The scripting system is unified at the host-capability level, not at the source-language level. RustPython and Wasmtime coexist under one quota and semantics model.

## Future: AI inference

The long-term design leaves room for AI inference inside the scripting ecosystem. This is explicitly a far-future direction — the architecture leaves space for inference backends without assuming the feature exists now. The `InferenceEngine` trait in the rendering/platform layer can serve double duty for in-game scripted AI workloads.
