# 08. Industry, Scripting, and Automation

## Industry model

The industry design is a major part of the game identity. It is not optional late-game flavor — it is one of the central progression systems, interleaved with exploration and survival from the earliest hours.

The design provides four layers of engineering capability, each strictly more powerful than the last:

1. **Signal/logic layer** (redstone-like but stronger): wires, gates, sensors, actuators, timers
2. **Mechanical layer** (Space Engineers style): motors, pistons, hinges, rotators
3. **Logistics layer** (Factorio style): conveyors, sorters, containers, pipes, pumps, recipe machines
4. **Computation layer** (beyond redstone): processing blocks + Python scripting, full programmatic control

A single production line can smoothly evolve from manual → mechanical → electrical → scripted as the player progresses.

## Signal system

### Signal types

Defined in `core/src/signal.rs` as part of `MaterialDef`:

```
SignalStrength = u8          // 0-15
SignalChannel = u8           // 0-15 (16 independent channels)

SignalBehavior {
    None,                                // does not participate in signal network
    Wire { max_channels: u8 },           // propagates signal, attenuates 1 per block
    Source { strength: u8 },             // constant source: switch, button, pressure plate
    Gate(GateKind),                      // logic gate
    Sensor(SensorKind),                  // reads world state
    Actuator(ActuatorKind),              // acts on world
    Timer { period_ticks: u32 },         // periodic pulse
}

GateKind { And, Or, Not, Xor, Latch, Comparator }
SensorKind { Temperature, Light, Pressure, EntityDetect, ItemDetect }
ActuatorKind { Piston, Motor, Valve, Lamp, Dispenser }
```

**TOML serialization**: `SignalBehavior` is represented in `materials.toml` as flat fields with a custom `Deserialize` implementation:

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

- Each tick traverses active signal chunks (`ActiveChunks.signal`)
- BFS propagation from sources along wires with per-block attenuation
- Logic gate evaluation: read input-face signals → compute based on `GateKind` → write output-face signal
- Wire blocks support 16 channels (colors) — different channels on the same wire do not interfere
- Update frequency: every game tick (20 Hz)
- Signal change → triggers actuator actions (dispatched to physics/mechanical systems)
- **Parallel optimization**: disconnected signal subgraphs (unconnected wire groups) are processed in parallel via `rayon::par_iter` BFS

## Mechanical components

`industry/src/mechanical.rs`:

```
MechanicalState {
    kind: MechanicalKind,
    signal_input: SignalStrength,       // received signal strength
    current_value: f32,                // current state (piston position, motor RPM, etc.)
    target_value: f32,                 // target (set by signal or Python)
}

MechanicalKind {
    Piston { max_extension: u8 },      // extends 1-12 blocks
    Motor { max_rpm: f32 },            // drives rotation
    Hinge { max_angle: f32 },          // doors, flaps
    Rotator,                           // 360° continuous rotation
}
```

- Signal-driven: signal strength 0 → fully retracted/stopped, 15 → max extension/max RPM
- Physics coupling: mechanical state changes → VoxelBody system updates associated voxel positions
- Motor + wheel → drivable vehicle (VoxelBody from Physics provides the rigid body support)
- Piston/hinge + structural connectivity → physically correct movable structures (gates, bridges, elevators)

## Logistics network

`industry/src/logistics.rs`:

```
ItemStack {
    material: MaterialId,
    count: u16,
}

LogisticsKind {
    Belt { direction: Direction, speed: f32 },     // conveyor belt
    Sorter { filter: Option<MaterialId> },          // filters specific material
    Container { capacity: u16 },                    // chest/box
    Pipe { fluid_only: bool },                      // pipe (fluid or item)
    Pump { rate: f32 },                             // drives pipe flow
    Hopper,                                         // auto-extracts from above container
}

LogisticsState {
    kind: LogisticsKind,
    items: SmallVec<[ItemStack; 4]>,                // items on belt/in pipe
    powered: bool,
}
```

- **Conveyor visual**: items appear as small voxel models moving along the belt (pure overlay animation, no ECS entities)
- **Sorter**: reads passing item MaterialId → matches filter → diverts to side output
- **Container**: supports Python API (`container.list()`, `container.insert()`, `container.extract()`)
- **Pipes + pumps**: unified with the simulation layer's fluid system — pipe-internal fluid follows the same physics rules
- **Tick update**: items advance along belt at `speed` → reach end/sorter → routing decision
- **Backpressure**: output buffer full → machine stops producing (prevents infinite production)

## Machine and recipe system

### Recipe definitions

`core/src/recipe.rs`:

```
RecipeId = u16

RecipeDef {
    name: String,
    machine_material: MaterialId,       // which machine block type
    inputs: Vec<RecipeSlot>,
    outputs: Vec<RecipeSlot>,
    duration_ticks: u32,
    energy_per_tick: f32,               // 0 = no power needed
    min_temperature: Option<u16>,       // some recipes need high temperature
}

RecipeSlot {
    material: MaterialId,
    count: u16,
}

RecipeRegistry { /* loads from recipes.toml */ }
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
    temperature: u16,
}

MachineStatus { Idle, Working, Blocked, Unpowered }
```

Machine tick: check input_buffer satisfies recipe → has power / has temperature → progress++ → complete → produce to output_buffer. Output buffer full → stop working (backpressure). Hopper/conveyor auto-extracts output → machine resumes.

### Machine catalog (data-driven via TOML)

| Machine | Function | Age |
|---------|----------|-----|
| Stone mill | Ore → crushed powder | Stone |
| Furnace | Powder/ore + fuel → ingot (requires temperature) | Metallurgy |
| Casting table | Ingot → tool/part mold | Metallurgy |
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
    total_supply: f32,                    // total generation (W)
    total_demand: f32,                    // total consumption (W)
    satisfaction: f32,                    // supply / demand ratio
}
```

- **Wire blocks**: connected wire blocks form a power network (Union-Find maintains connectivity)
- **Generators**: fuel generator (combustion → electricity), solar panel (light → electricity), nuclear reactor (late-game)
- **Consumers**: all machines with `energy_per_tick > 0`, plus lights, heaters, sensors
- **Load balancing**: `satisfaction = min(supply / demand, 1.0)`
  - satisfaction < 1.0 → all consumers proportionally throttled (brownout, not blackout)
  - satisfaction = 0 → complete shutdown
- Power networks update per-chunk; cross-chunk wires synchronize via ChunkMessage
- Each tick: tally supply/demand → compute satisfaction → broadcast to all consumers
- **Visual feedback**: wire blocks glow faintly when powered (dynamic emission adjustment), go dark when unpowered

## Agriculture

Agriculture is a subsystem of `cosmos-industry`, using sparse overlays rather than extending every voxel.

### Crop definitions

`core/src/crop.rs`:

```
CropId = u16

CropStageDef {
    duration_ticks: u32,
    model_material: MaterialId,       // visual appearance per stage
    min_light: f32,
    min_temperature: u16,
    max_temperature: u16,
    water_per_tick: f32,
    nutrient_per_tick: f32,
}

CropDef {
    name: String,
    stages: Vec<CropStageDef>,
    yield_material: MaterialId,
    yield_count: u8,
    seed_material: MaterialId,
    can_ratoon: bool,                  // regrows after harvest (e.g., sugarcane)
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
    moisture: f32,         // 0.0-1.0
    nutrient: f32,         // 0.0-1.0
}

ChunkAgriData {
    crops: FxHashMap<LocalPos, CropState>,
    soils: FxHashMap<LocalPos, SoilState>,
}
```

**Design decision**: overlay, not voxel extension. Rationale:

- Vast majority of voxels are not farmland — extending Voxel struct wastes memory
- Agriculture updates at lower frequency than thermal/fluid, enabling independent scheduling
- Overlay FxHashMap allocated only for chunks containing farmland — memory ≈ O(actual farmland count)

### Growth tick

Registered in `ActiveChunks.agriculture`. Each tick (or every 4 ticks for CPU savings):

1. Read voxel temperature from `ChunkData`
2. Compute light: upward ray cast checking obstruction (simplified: check N voxels above for transparency)
3. Read `SoilState.moisture` and `.nutrient`
4. If all conditions meet `CropStageDef` requirements → `progress += 1`
5. If conditions unmet → accumulate deficit (affects yield, does not immediately kill)
6. `progress >= duration_ticks` → advance stage, update voxel appearance material
7. Final stage complete → mark "harvestable" (player right-click or automated harvester)

Soil moisture naturally evaporates each tick (temperature-dependent) + consumed by crops. Soil nutrient is only consumed by crops (restored by fertilizer blocks / compost).

### Irrigation coupling

- Water fluid flowing into farmland-adjacent voxels → `SoilState.moisture` increases
- Irrigation pipes (pipe blocks + pump) enable remote water delivery to farming areas
- Coupled with the unified fluid system: `fluid_level > 0` and material is water → auto-moistens adjacent soil
- Over-irrigation: moisture > 0.9 → slowed growth (root oxygen deprivation)

### Greenhouse mechanism

Leverages existing simulation systems:

- Enclosed space (airtight room) + heater → controllable temperature
- Artificial light blocks (voxels with emission > threshold) → satisfy crop light requirements
- Enables cross-planet agriculture (farming on frozen or desert planets)

## Scripting system

### Execution engine

The scripting system is based on:

- **Wasmtime** for execution: each processing block gets its own wasm component/module instance (isolated store)
- **WIT** (Wasm Interface Types) for API definition: `wit-bindgen` generates host bindings with a stable ABI
- **Waspy** as the Python-facing compilation front-end: compiles Python source code to wasm

**Capability-based sandbox**: no WASI permissions by default. No file access, no network access. Only the game API is exposed.

### Compilation flow

This is a critical architectural decision:

1. Player writes script in the in-game editor (client-side)
2. **Client** compiles Python → wasm using Waspy
3. Client uploads both `source_code` (UTF-8, for editing/auditing) and `wasm_bytes` (compiled artifact) to server
4. **Server** validates `wasm_bytes` via wasmtime (format, version, size limits)
5. Server instantiates and runs the wasm — the server **never** runs Waspy and **never** interprets Python
6. On server restart: load `wasm_bytes` from storage → validate → instantiate → resume

Size limits: 64 KB source code + 256 KB wasm (configurable, prevents abuse).

### Compute chips and execution budgets

Scripts are not "free." A processing block must have a **compute chip** installed before it can execute. Chip quality determines:

| Parameter | Controlled by chip tier |
|-----------|------------------------|
| Wasmtime fuel per tick | Higher tier = more fuel |
| Maximum linear memory | Higher tier = larger memory |
| Concurrency / execution slots | Higher tier = more parallel capacity |
| Infrastructure cost | Higher tier = more power, cooling, physical space |

Chip tiers:

| Chip | Source planet | Capability |
|------|-------------|------------|
| Stone Logic Chip | Early-game basic materials | Low fuel, simple state machines and timers only |
| Silicon Control Chip | Mid-game industrial chain | Standard automation controller |
| Cryo Compute Chip | Frozen planet exclusive | Higher fuel, lower energy draw |
| Radiation-hardened AI Chip | Radiation planet exclusive | High-end scripting, robot control, scheduling hubs |

**Server cost control**: total server wasmtime budget = sum of all installed chip budgets. In-world chip scarcity + power/cooling/space costs indirectly bound total server-side script CPU consumption.

### Script runtime

`cosmos-script` provides:

- `ScriptRuntime` managing `ProcessorInstance` map (WorldPos → running instance)
- `ComputeChip` enum with tier definitions
- `ScriptQuota` with fuel, memory, and table limits per chip tier
- `ScriptValidator` using wasmtime for wasm validation

### AOT compilation cache

Wasmtime JIT compilation has non-trivial startup cost per module. To eliminate this on server restart:

- When a script is first validated, `wasmtime::Module::serialize()` produces a native-code blob cached in redb alongside the wasm bytes
- `ScriptRecord` extends with `compiled_cache: Option<Vec<u8>>`
- On server restart: `Module::deserialize()` restores the pre-compiled module in single-digit milliseconds (vs. hundreds of ms for JIT recompilation)
- Cache is invalidated when wasm bytes change (player re-uploads) or wasmtime version changes (compiler ABI mismatch)

### Execution scheduling

- Each physics tick: all active scripts execute in a **dedicated script thread pool** (not shared with simulation)
- Per-execution budget via **wasmtime fuel/epoch interrupt** (not interpreter instruction counts)
- Fuel sourced from chip tier: low-tier chips give minimal fuel, high-tier chips give more fuel + larger memory limit + higher concurrency
- **Global budget control**: server sets a global fuel budget ceiling; if total installed-chip budget exceeds ceiling, dynamic trimming by priority/power-state/region-activity
- Overbudget → pause, resume at next tick from breakpoint

**Async host calls**: blocking API calls (`radio.recv()`, `sensor.radar()`, `disk.read()`) do not block the wasm instance. The host function returns a **pending** status and suspends the wasm execution via `wasmtime::Caller` stack switching. The script thread pool resumes the instance on the next tick when the result is available (delivered via an internal completion queue). From the Python script's perspective, `data = radio.recv(ch)` appears synchronous; from the runtime's perspective, the wasm instance yields and is rescheduled, freeing the thread for other scripts.

### Game API

Exposed as WASM host functions (WIT-defined, `wit-bindgen`-generated bindings):

```python
# Sensors
sensor.distance()           # distance ahead
sensor.gps()                # (x, y, z) coordinates
sensor.radar(range=100)     # [{id, pos, vel}, ...]
sensor.voxel(dx, dy, dz)    # material ID
sensor.temperature()        # self temperature K

# Actuators
motor.set_speed(rpm)        # motor
piston.set_target(pos)      # piston
thruster.set_power(pct)     # thruster
weapon.fire()               # weapon
builder.place(material_id)  # place block
builder.remove()            # remove block

# Communication
radio.send(channel, data)   # send (serialized bytes)
radio.recv(channel)         # receive

# Storage
disk.read(addr)             # persistent read
disk.write(addr, data)      # persistent write

# System
system.tick()               # current tick
system.self_id()            # own entity ID
display.print(msg)          # output to processing block screen

# Agriculture (Phase 13 extension)
agri.soil_moisture(dx, dy, dz)
agri.soil_nutrient(dx, dy, dz)
agri.crop_stage(dx, dy, dz)
agri.crop_harvestable(dx, dy, dz)
agri.harvest(dx, dy, dz)
agri.plant(dx, dy, dz, seed_id)
agri.fertilize(dx, dy, dz)

# Signal (Phase 14 extension)
signal.read(dx, dy, dz, channel=0)
signal.write(dx, dy, dz, value, channel=0)

# Logistics (Phase 14 extension)
container.list(dx, dy, dz)
container.insert(dx, dy, dz, material_id, count)
container.extract(dx, dy, dz, material_id, count)
belt.speed(dx, dy, dz)
sorter.set_filter(dx, dy, dz, material_id)

# Machine (Phase 14 extension)
machine.status(dx, dy, dz)        # "idle"/"working"/"blocked"/"unpowered"
machine.recipe(dx, dy, dz)
machine.progress(dx, dy, dz)
machine.set_recipe(dx, dy, dz, recipe_name)

# Power (Phase 14 extension)
power.supply(dx, dy, dz)
power.demand(dx, dy, dz)
power.satisfaction(dx, dy, dz)

# Orbital mechanics (Phase 4 extension)
orbit.current()
orbit.hohmann(target_alt)
orbit.circularize()
```

Use case examples: autonomous mining robots, navigation autopilot, defense turret AI, factory production line controllers, automated farms.

### Script editor UI

- egui panel: code editing area (monospace font + syntax highlighting) + output terminal + run/stop/reset buttons
- UI prominently displays: installed chip tier / fuel_per_tick / memory limit / power status
- Local edit → client calls Waspy to compile wasm → save sends `source_code + wasm_bytes` to server
- Error messages display in terminal panel (distinguishing: Waspy compile errors / server validation errors / runtime traps)

## Multi-language support

While Waspy provides the Python front-end, the Wasmtime runtime accepts any language that compiles to wasm:

- Rust (native wasm target)
- TinyGo
- AssemblyScript
- Any future wasm-targeting language

The scripting runtime is unified as Wasmtime — no interpreter (RustPython is not used).

## Future: AI inference

The long-term design leaves room for AI inference inside the scripting ecosystem. This is explicitly a far-future direction — the architecture is intended to leave space for inference backends without assuming the feature exists now. The `InferenceEngine` trait in the rendering/platform layer can serve double duty for in-game Python AI workloads.
