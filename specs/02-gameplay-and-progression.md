# 02. Gameplay and Progression

## Game modes

| Mode | Description | Target player |
|---|---|---|
| **Survival** | Scarce resources, gathering, crafting, shelter building. Health, hunger, oxygen, body temperature, radiation systems. Hostile creatures at night and underground. Items drop on death. | Hardcore, challenge-driven |
| **Creative** | Unlimited resources, no damage, flight. Full material and tool palette. Focused on building and mechanical design. | Builders, automation enthusiasts |
| **Educational** | Physics and chemistry simulation sandbox. Visualise heat conduction, phase changes, gravitational orbits. Built-in experiment scenarios (volcano, atmosphere, orbital mechanics). Adjustable parameters. | Students, educators, science enthusiasts |
| **Adventure** | Natural terrain is indestructible (only player-placed blocks can be broken). Procedurally placed ruins and caves. World-state-triggered encounters. | Exploration-driven |

Adventure mode honours the design rule "no forced sequences" (see spec 09): there are no cutscenes, no input-locked tutorials, and no scripted boss arenas. Encounters arise from the same simulation that everything else does — a guardian creature inside a ruin attacks because it perceives the player, not because the player crossed an invisible trigger volume.

## Survival systems

The player carries five survival dimensions coupled directly to SI environmental fields:

```
Player state:
├── Health (HP)         — normalized physiological integrity, 0..100; reduced by injury/fall/attack, restored by food
├── Hunger              — normalized caloric reserve, 0..100; continuously consumed; governs HP recovery
├── Oxygen (O₂)         — normalized blood/suit oxygen reserve, 0..100; gated by ambient pressure (Pa) and suit tank capacity (s)
├── Body temperature    — core temperature in kelvin (K, homeothermic norm 310.15 K); governed by metabolic balance and insulation
└── Radiation           — equivalent dose accumulator in sieverts (Sv), mitigated by shielding equipment
```

These dimensions drive meaningful base-building, equipment, and exploration decisions. A player on a frozen planet needs insulation and heating; a player on a radiation planet needs shielding and decontamination.

## Technology ladder

Progression is structured into six ages:

```
Stone Age → Metallurgy Age → Steam Age → Electrical Age → Space Age → Interstellar Age
  stone tools    furnace/casting   steam engines    circuits/motors   rockets/ships   FTL/warp
  wood shelter   metal buildings   pipes/automation  Python scripting  stations        galaxy exploration
```

Each age unlocks new materials, new recipes, and new mechanical components. Advancing requires materials from the previous age. Critically, the starter planet does not contain every material needed to complete the technology tree — the player must leave.

### Time estimates

- Stone Age: first 30 minutes
- Metallurgy Age: 1-3 hours
- Steam Age: 3-8 hours
- Electrical Age: 8-20 hours
- Space Age: 20-50 hours
- Interstellar Age: 50+ hours

## Exploration as progression

Planet types gate major branches of technology. Each planet type locks at least one technology branch behind its unique materials:

| Planet type | Characteristics | Resources | Technology lock |
|---|---|---|---|
| Starter (Earth-like) | Temperate, oceans, atmosphere, diverse biomes | Basic minerals, wood, water | — |
| Desert | Extreme day heat / night cold, no surface water | Rare metals, silicon, glass precursors | Advanced optics / solar panels |
| Frozen | Full ice coverage, sub-surface oceans | Ice, special ores, cryogenic materials | Superconductors / cryogenic compute chips |
| Volcanic | Lava lakes, high temperature, toxic gases | Obsidian, diamond, carbon-fibre precursors | FTL engine core materials |
| Gas giant | No solid surface, orbital station harvesting | Rare gases, He-3 | Fusion reactor fuel |
| Asteroid belt | Fragmented, microgravity | Iron, nickel, platinum-group metals | Large station structural materials |
| Radiation | High-radiation zones, heavy shielding required | Radioactive minerals, high-purity silicon crystals | Advanced computers / AI chips / top-tier compute chips |

**Design principle**: key technology core materials are bound to specific planet types, forcing exploration. A player cannot complete the full technology tree on the starter planet alone.

## Early-game loop (first 2 hours)

The first two hours must feel like Minecraft's opening — the player naturally learns to survive, build, smelt, and attempt a first expedition, and develops strong anticipation for "industry / automation / space."

### Spawn point design

Players spawn near `PlanetDef.spawn_point`, which guarantees: trees, stone, shallow water, and basic ore veins (copper, iron) within visible range. No forced tutorial popups — guidance uses lightweight task hints + achievement toasts (see spec 09).

### 0-10 minutes: survive

- Goal: find trees (L-system generated, biome-specific species — see spec 04b) → make crude tools → mine stone → start a fire
- Positive feedback: unlock achievements (Lumberjack / Stonemason / Fire Starter)
- Risk: night approaches, temperature drops (body temperature system is perceptible), campfire becomes an obvious goal

### 10-30 minutes: establish a base

- Goal: build a simple shelter — an enclosed volume of at least 27 m³ (the minimum that supports human activity for a brief period). Place bed/sleeping bag → set respawn point.
- Positive feedback: achievement (Home Sweet Home) + "starter area map marker" ability (reduces frustration from getting lost)

### 30-60 minutes: smelting and tool upgrades

- Goal: discover ore vein → build furnace → smelt first metal ingot
- Positive feedback: tool efficiency jumps noticeably + achievement (Alchemist)
- Teaching moment: temperature and phase change are visible — ore melts, smoke rises, heat diffuses

### 60-120 minutes: first small industrial line

- Goal: build the first "mechanical production line": mining → conveying → smelting → storage
- Progression path:
  - Early: conveyors and pipes (basic mechanical)
  - Mid: power networks + sensors/actuators
  - Late: processing blocks + Python automation
- Positive feedback: achievements (Industrial Revolution / Automation Pioneer) + unlock "next stage hint": build first vehicle / small aircraft

### Post-2-hour motivation

- New resources: rare metals found only on other planets or in ruins
- New blueprints: ruins provide thruster, shield, and advanced sensor blueprints
- New challenges: extreme planetary environments (heat, cold, radiation, vacuum) drive equipment and base upgrades

## Procedural points of interest (POI)

### Underground cave systems

3D worm noise generates connected caves containing ore veins, underground lakes, and rare crystals (see spec 03 cave generation).

### Surface ruins

Procedurally generated abandoned buildings and mechanical wreckage containing blueprint fragments and advanced materials.

### Space debris

Abandoned ships and stations in planetary orbits. Players can enter, explore, and disassemble for recovery.

### Anomaly zones

Anti-gravity zones (`g` overridden), high-radiation zones, and temperature-extreme regions containing rare minerals.

**Discovery reward**: every POI has a unique blueprint, recipe, or material as an exploration reward, encouraging players to leave their comfort zone.

## Ship building

Ship construction is a core gameplay pillar (comparable to Space Engineers + Starbase):

- Build hull voxel by voxel → physics engine computes centre of mass and inertia tensor
- Install thrusters (direction + thrust determines manoeuvrability), control seat (pilot seat), storage, weapons
- Atmospheric flight vs space flight physics differ (air resistance / lift vs pure Newtonian mechanics)
- Collision causes voxel-level damage → structural fracture → emergency repair tension

## Base building

- **Pressurisation**: enclosed spaces can be pressurised → no spacesuit needed indoors
- **Power networks**: generators → wire blocks → powered devices
- **Defence systems**: automated turrets (Python AI-controlled), shield generators

## Hostile threats

- **Environmental**: extreme temperatures, vacuum, radiation, meteor impacts, volcanic eruptions
- **Biological**: voxel-bodied creatures with behaviour DAG AI, needs-driven decision making, and voxel-native pathfinding (see spec 04b). Planet-specific fauna: wolves and boars on temperate worlds, sand worms in deserts, ice bears on frozen planets, fire salamanders on volcanic worlds. Nocturnal creatures are photophobic (flee light sources). Underground creatures detect players via hearing and vibration. Creatures drop species-specific materials (meat, hide, chitin, bone) used in crafting.
- **PvP** (optional): piracy, territory disputes
- **Physics challenges**: orbital mechanics (Hohmann transfer, rendezvous), landing (controlled deceleration thrust)

## Automation as game progression

Automation unfolds in four layers:

1. **Manual play**: hand-mining, hand-crafting, manual placement
2. **Simple mechanics**: conveyors, pipes, hoppers — physical transport
3. **Electrical networks and sensors**: signal wires, logic gates, timers, sensors, actuators
4. **Processing blocks and scripts**: Python-first scripting with a unified host capability surface, plus advanced Wasm deployment for full programmatic control

This ladder is central to the game's identity. Each layer provides a genuine capability increase, not just a convenience shortcut.

## Compute chips as progression items

A processing block must have a compute chip installed before it can run scripted logic. Chip quality affects:

- compute budget per tick (Wasmtime fuel for Wasm; interpreter step + allocation budgets for Python)
- memory limit
- concurrency / execution capacity
- infrastructure pressure: power consumption, cooling requirement, physical space

Chip tiers are tied to specific planet types:

| Chip | Source | Capability |
|---|---|---|
| Stone Logic Chip | Early game, basic materials | Low fuel, simple state machines / timers only |
| Silicon Control Chip | Mid-game industrial | Standard automation controller |
| Cryo Compute Chip | Frozen planet exclusive | Higher fuel, lower power draw |
| Radiation-hardened AI Chip | Radiation planet exclusive | High-end scripting, robotics, scheduling hubs |

This achieves two goals simultaneously:

1. Stronger automation becomes a gameplay objective.
2. Server-side script cost is bounded by in-world compute hardware scarcity (see spec 08 for global ceiling enforcement).

## Long-term AI inference

The design reserves a far-future path for AI inference inside the game's scripting environment. That is not a current implementation goal, but the architecture is intended to leave space for inference backends rather than assuming the feature exists now.

## Achievement system

Achievements serve as both feedback and lightweight player guidance, structured as a tree by technology age:

```
Start Game
├── Stone Age
│   ├── Lumberjack — obtain first wood block
│   ├── Stonemason — craft stone tools
│   ├── Home Sweet Home — build shelter (enclosed volume ≥ 27 m³)
│   └── Fire Starter — light first campfire
├── Metallurgy Age
│   ├── Alchemist — smelt first metal ingot in furnace
│   ├── Iron Age — craft iron tools
│   └── Master Builder — build structure over 1 000 voxels
├── Steam Age
│   ├── Industrial Revolution — build first steam engine
│   ├── Automation Pioneer — first automated production line
│   └── Pipe Master — connect 10+ pipes
├── Electrical Age
│   ├── Hello World — run first Python script
│   ├── Robot Engineer — script-control robot to move 100 m
│   ├── Assembly Line King — automated factory produces 1 000 items
│   └── Programmer — write 100+ lines of script
├── Space Age
│   ├── Liftoff! — ship leaves planet atmosphere for the first time
│   ├── One Small Step — land on a second planet
│   ├── Interstellar Traveller — visit 5 different planets
│   └── Station Commander — build orbital station
├── Exploration
│   ├── Spelunker — discover underground cave
│   ├── Archaeologist — discover ruins and obtain blueprint
│   ├── Deep Diver — reach the ocean floor
│   └── Void Traveller — fly 10 000 m in space
├── Survival
│   ├── Hunger Games — survive after hunger reaches 0
│   ├── Ice and Fire — survive on both frozen and volcanic planets
│   ├── Brink of Suffocation — replenish oxygen within 1 second of depletion
│   └── Immortal — cumulatively recover 1 000 HP
└── Social
    ├── Encounter — meet another player for the first time
    ├── Trader — complete first trade
    ├── In The Same Boat — two players ride the same ship
    └── City Founder — guild membership exceeds 10
```

### Implementation

- `AchievementRegistry` loads definitions from `assets/achievements.toml` (id, name, description, parent, criteria)
- `PlayerAchievements` tracks unlocked achievements + progress counters, persisted in `PLAYER_TABLE`
- Trigger detection is embedded in subsystems: placing voxels → check build achievements, script execution → check programming achievements
- UI: top-right toast notification on unlock (egui), achievement menu displays tree-structured progress

## Items and inventory

### Item model

Items are not separate entities floating in the world. An item is a compact reference to a material or crafted object carried in the player's inventory:

```
ItemId = u16

ItemDef {
    name: String,                       // i18n key
    kind: ItemKind,
    max_stack: u16,                     // max per slot (1 for tools, 64 for materials)
    material: Option<MaterialId>,
}

ItemKind {
    Block { material: MaterialId },
    Tool { tool_type: ToolType, tier: u8, durability: u32, efficiency: f32 },
    Equipment { slot: EquipSlot, stats: EquipStats },
    Consumable { effect: ConsumableEffect },
    Component,
    Fuel { energy_per_unit_j: f32 },
}

ToolType { Pickaxe, Axe, Shovel, Sword, Hammer, Wrench }
```

All definitions loaded from `assets/items.toml`.

### Inventory

```
Inventory {
    slots: Vec<ItemSlot>,              // capacity = 27 + Σ backpack_inventory_bonus
    hotbar: [usize; 9],                // indices into slots
    cursor: Option<ItemStack>,         // held during UI interaction
}

ItemSlot {
    stack: Option<ItemStack>,
}

ItemStack {
    item: ItemId,
    count: u16,
    durability: Option<u32>,
}
```

Base inventory capacity is **27 slots**. Equipping a backpack widens capacity by `EquipStats.inventory_bonus` (typically 9-18 additional slots depending on tier). Total slots are recomputed any time backpack equipment changes.

### Tool mechanics

Tool efficiency determines mining speed:

```
mine_time_seconds = base_hardness / (tool_efficiency * tier_multiplier)
tier_multiplier:    stone = 1.0, copper = 1.5, iron = 2.0, steel = 3.0, advanced = 5.0
```

A tool without sufficient tier cannot mine materials above its hardness class. Each swing consumes 1 durability. Durability 0 → tool breaks (removed from inventory). Tools are crafted at the casting table / assembler (no menu — world interaction per crafting philosophy).

### Item-world interaction

The "no crafting menu" philosophy means items enter machines through direct world interaction:

- **Place into machine**: target a machine block (furnace, crusher, assembler) and right-click with an item in hand → item transfers from inventory to machine's input buffer.
- **Extract from machine**: right-click machine with empty hand → extract from output buffer to inventory.
- **Drop into world**: drop item → small voxel entity placed on the ground (single-voxel, decays after 5 minutes if not picked up).
- **Conveyor integration**: hoppers and conveyors adjacent to machines auto-extract outputs, eliminating manual transfer in automated setups.
- **Fuel insertion**: right-click furnace/generator with fuel item → placed in fuel slot.

Machine UI (egui popup on right-click) shows input/output buffer contents and progress, but all item movement uses the above interactions — never drag-and-drop in a crafting grid.

## Player stats and combat

### Survival formulas

```
PlayerStats {
    health: f32,                        // 0-100, death at 0
    hunger: f32,                        // 0-100, starvation at 0
    oxygen: f32,                        // 0-100, suffocation at 0
    body_temperature_k: f32,            // core body temperature, norm 310.15 K (37 °C), safe core band 308.0-312.0 K
    radiation_dose_sv: f32,             // accumulated equivalent dose (Sv)
}
```

**Hunger**: decreases at 0.5 / minute base rate. Sprinting doubles rate. At hunger=0, health drains at 1 HP/second. Eating food restores hunger (amount per food type defined in `items.toml`). Health regeneration requires hunger > 50: regen rate = 0.5 HP/second.

**Oxygen**: in breathable gas (`fluid_type` carrying oxygen at partial pressure equivalent to total air pressure `>= 50 kPa` and not submerged), oxygen stays at 100 (passive refill). In vacuum, underwater, or thin/anoxic atmosphere (`< 50 kPa`), oxygen decreases at 2.0/second base rate. Helmet and backpack oxygen tanks scale effective duration by `(1.0 + oxygen_capacity_seconds / 50.0)`. At oxygen=0, health drains at 5 HP/second.

**Body temperature (homeothermic metabolic balance)**: resting human metabolism and thermoregulation maintain core body temperature at `T_norm = 310.15 K` (`37 °C`) across an unequipped ambient thermal-neutral band of `283.0–305.0 K` (`10–32 °C`), which comfortably covers the starter planet's `288 K` (`15 °C`) mean surface temperature. Equipped gear widens the tolerable ambient band to:

```
T_ambient_min = 283.0 - total_insulation_k
T_ambient_max = 305.0 + 0.5 * total_insulation_k
```

When local ambient temperature `T_env` stays inside `[T_ambient_min, T_ambient_max]`, core temperature relaxes back toward `310.15 K` at `(310.15 - T_body) / τ_recover` (`τ_recover = 60.0 s`). When `T_env` falls below `T_ambient_min` or exceeds `T_ambient_max` by `ΔT_excess`, core temperature drifts at `(ΔT_excess / τ_body)` K/s (`τ_body = 120.0 s`). Outside the safe core band `308.0–312.0 K` (`35–39 °C`), health drains at `0.5 * |T_body - T_core_edge|` HP/second (severe hypothermia below `301 K`; lethal hyperthermia above `317 K`).

**Radiation**: increases at `radiation_flux * (1.0 - shielding_factor) * dt` (Sv/s) in radiation zones. Decreases at 0.0001 Sv/second outside radiation zones. At dose > 0.5 Sv, periodic damage ticks. At dose = 1.0 Sv, rapid death. Radiation suit provides shielding_factor 0.8-0.95 depending on tier.

### Damage and armour

```
effective_damage = raw_damage * (1.0 - armor_reduction)
armor_reduction  = min(total_armor / (total_armor + 100.0), 0.9)  // diminishing returns, 90% cap
```

Damage is applied to body parts (spec 04b) — directional hit detection determines which part receives damage. Armour value comes from equipment on the relevant body part (helmet protects head, suit protects torso, etc.).

### Combat

**Melee**: left-click with tool/sword → ray cast forward (2.5 m range) → hit entity or creature → apply damage. Attack speed depends on tool type and arm health. Knockback impulse applied to target VoxelBody.

**Ranged**: crafted projectile weapons (bow, rail gun) fire a physics projectile — a small VoxelBody with velocity. Projectile follows ballistic arc (affected by gravity). On collision with entity or terrain: damage + voxel destruction at impact point. Projectile crafting requires components from the industrial chain.

**Explosive**: TNT and grenades are placed/thrown items that detonate after a fuse timer. Explosion destroys voxels in a sphere radius, applies damage and impulse to nearby entities. Destruction radius and damage defined per explosive type in `items.toml`.

### Equipment system

```
EquipSlot { Helmet, Suit, Legs, Boots, Backpack }
```

Held tools and weapons occupy the 9-slot `hotbar` rather than an armour `EquipSlot`.

```
EquipStats {
    armor: f32,                         // damage reduction contribution
    insulation_k: f32,                  // temperature comfort range widening (K)
    radiation_shielding: f32,           // 0..1
    oxygen_capacity_seconds: f32,       // tank seconds at full breathing rate
    inventory_bonus: u8,                // additional inventory slots (backpack)
    speed_modifier: f32,                // movement speed multiplier (heavy armour slows)
    jetpack_fuel: f32,                  // zero-g EVA fuel capacity (backpack)
}
```

Equipment tiers follow the technology ladder:

| Tier | Material | Armour | Insulation | Radiation | Notes |
|---|---|---|---|---|---|
| Cloth | Fibre + hide | 5 | 5 K | 0.0 | Early game |
| Leather | Treated hide | 10 | 10 K | 0.0 | Stone age |
| Iron | Iron ingots | 25 | 15 K | 0.1 | Metallurgy age |
| Steel | Steel alloy | 40 | 20 K | 0.2 | Steam age |
| Composite | Carbon fibre + ceramic | 60 | 40 K | 0.5 | Electrical age |
| Spacesuit | Advanced composites | 50 | 80 K | 0.8 | Space age, includes O₂ system |
| Radiation suit | Lead-lined composite | 35 | 30 K | 0.95 | Radiation planet |

**Spacesuit**: provides pressurisation (prevents vacuum damage), oxygen supply (capacity depends on backpack tank), thermal insulation for space. Required for EVA. Has durability — micrometeorite hits and combat degrade it.

All equipment has durability. Durability decreases on damage received (armour) or over time (suit in hostile environment). Repair at a workbench using the same base materials.

### Death and respawn

- On death: all inventory items drop as a lootable container VoxelBody at the death location
- Equipment drops with the inventory (not kept on respawn)
- Respawn location priority: bed/sleeping bag → planet spawn point → world spawn
- Dropped items persist for 10 minutes (configurable), then despawn
- In multiplayer: other players can loot the dropped container
- Death counter tracked in player stats (for achievements and leaderboard)

## Vehicle controls

### Entering a vehicle

The player right-clicks a **control seat** block placed on a VoxelBody → player "enters" the vehicle:

- Player body is attached to the seat position (fixed relative to VoxelBody)
- Camera remains first-person, now moves with the vehicle
- Input mode switches from player movement to vehicle control
- HUD switches to pilot overlay

### Control scheme

**Atmospheric flight** (within planet atmosphere):

| Input | Action |
|---|---|
| W / S | Pitch down / up |
| A / D | Yaw left / right |
| Q / E | Roll left / right |
| Shift | Throttle up |
| Ctrl | Throttle down |
| Space | Toggle hover mode (if VTOL thrusters present) |

Aerodynamic model (unified with spec 04 fluid mechanics): local medium density `ρ_medium = P_local * M_gas / (R * T_local)` (kg/m³). Lift `F_lift = 0.5 * ρ_medium * C_L(α) * A_wing * |v|² * lift_dir` (counted from wing-material voxels). Drag `F_drag = -0.5 * ρ_medium * C_d * A_cross * v * |v|`. Wing `C_L(α)` stalls smoothly beyond the critical angle of attack or below minimum dynamic pressure.

**Space flight** (outside atmosphere, no aerodynamics):

| Input | Action |
|---|---|
| W / S | Thrust forward / backward (main engines) |
| A / D | Strafe left / right (RCS thrusters) |
| Q / E | Roll |
| Mouse X / Y | Pitch / Yaw (rotation via RCS) |
| Shift | Boost (high throttle) |
| Z | Kill rotation (stability assist) |
| X | Kill relative velocity (match target / brake) |

Newtonian physics: no speed limit in space, no friction. Thrust depends on thruster blocks (count × individual thrust). RCS placement determines rotational authority — badly placed RCS causes unwanted torque.

**Transition**: atmospheric ↔ space is seamless. As atmosphere density approaches zero, aerodynamic forces fade and control switches from flight-model to Newtonian automatically.

### Pilot HUD

Overlay displayed when seated in a control seat:

```
┌─────────────────────────────────────────────────────┐
│  Speed: 142 m/s    Alt: 3 200 m    Fuel: 78%       │
│                                                     │
│              ┌──────────────┐                       │
│              │  Attitude    │  Orbital info          │
│              │  indicator   │  (space only):         │
│              │  (artificial │  Ap: 12 400 m          │
│              │   horizon)   │  Pe:  3 100 m          │
│              └──────────────┘  Incl: 12.3°           │
│                                                     │
│  Throttle: ████████░░ 80%   Thrust: 24 000 N        │
│  [SAS: ON]  [RCS: ON]  [Gear: UP]                   │
└─────────────────────────────────────────────────────┘
```

- **Speed**: magnitude of velocity relative to nearest planet surface (or relative to orbital reference body in space)
- **Altitude**: distance above terrain (planetary) or above sea level
- **Fuel**: percentage of total fuel remaining across all fuel tanks
- **Attitude indicator**: artificial horizon showing pitch/roll relative to planet surface normal
- **Orbital info** (space only): apoapsis, periapsis, inclination, time to next maneuver node
- **Throttle**: bar + percentage
- **Thrust**: total thrust in Newtons from all active thrusters
- **Status toggles**: SAS (stability assist), RCS (rotation control), landing gear

### Autopilot (scripted)

Autopilot is not a built-in feature — it is implemented via the scripting system (spec 08). A processing block on the ship with a compute chip can run Python or Wasm scripts that read sensor data and control thrusters. The reference implementation lives at `assets/scripts/examples/autopilot.py` and is loaded into the script editor as a starter template.

This aligns with the "automation is progression" design — basic ships require manual piloting, advanced ships with compute chips enable autopilot.

## Trade system

### Face-to-face trade

Two players within interaction range (3 m) can initiate a trade:

- Player A right-clicks Player B → trade request notification
- Player B accepts → trade window opens for both
- Each side places items in their offer slots (egui panel showing both sides)
- Both sides must click "Confirm" → items swap atomically
- Either side can cancel at any time before both confirm
- Server validates: both players still in range, items still in inventory, no duplication

### Asynchronous trade — market terminals

Players craft and place a **market terminal block** (Electrical Age recipe). A terminal is a block entity with two roles:

- **Sell order**: deposit items + ask price → other players within signal/communication range can buy
- **Buy order**: deposit currency + bid price → sellers can fulfil

Terminals are scoped by their power network and the player-claimed territory containing them (so a guild base can run a private market). Long-range trade between bases is bridged by **trade beacons** — a high-tier processing block with a radio antenna that relays orders to other beacons within signal-strength range.

There is no global auction house and no NPC merchants. Every order is between two real players, validated atomically by the server.

### Anti-fraud

- Items cannot be modified after both players have confirmed.
- Server performs atomic swap (both transfers succeed or neither does).
- Trade log persisted in `EVENT_TABLE` for dispute resolution.

## Multiplayer interactions

- **Territory system**: players can claim area ownership and set access permissions (public / friends-only / guild-only / private).
- **Trade system**: face-to-face trade UI + market terminals + trade beacons + ship-based cargo transport + interplanetary trade routes.
- **Guilds / alliances**: shared bases, blueprints, tech tree progress, guild chat channels.
- **PvP / PvE toggle**: server-configurable, or zone-based (safe zones / combat zones).
- **Leaderboards**: exploration progress, build scale, automation efficiency, combat stats.
