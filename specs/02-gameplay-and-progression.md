# 02. Gameplay and Progression

## Game modes

| Mode | Description | Target player |
|------|-------------|---------------|
| **Survival** | Scarce resources, gathering, crafting, shelter building. Health, hunger, oxygen, body temperature, radiation systems. Hostile creatures at night and underground. Items drop on death. | Hardcore, challenge-driven |
| **Creative** | Unlimited resources, no damage, flight. Full material and tool palette. Focused on building and mechanical design. | Builders, automation enthusiasts |
| **Educational** | Physics and chemistry simulation sandbox. Visualize heat conduction, phase changes, gravitational orbits. Built-in experiment scenarios (volcano, atmosphere, orbital mechanics). Adjustable parameters. | Students, educators, science enthusiasts |
| **Adventure** | Natural terrain is indestructible (only player-placed blocks can be broken). Explore procedurally generated ruins and caves. Puzzles and bosses. | Exploration-driven |

## Survival systems

The player carries five survival dimensions:

```
Player state:
├── Health (HP)         — reduced by injury/fall/attack, restored by food
├── Hunger              — continuously consumed, affects HP recovery rate
├── Oxygen (O₂)         — consumed in space/underwater, requires tanks or atmosphere
├── Body Temperature    — affected by environment, sustained over/under causes HP drain
└── Radiation           — certain planets/minerals, mitigated by protective equipment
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
|-------------|-----------------|-----------|-----------------|
| Starter (Earth-like) | Temperate climate, oceans, atmosphere, diverse biomes | Basic minerals, wood, water | — |
| Desert | Extreme day heat / night cold, no water | Rare metals, silicon, glass precursors | Advanced optics / solar panels |
| Frozen | Full ice coverage, underground oceans | Ice, special ores, cryogenic materials | Superconductors / cryogenic compute chips |
| Volcanic | Lava lakes, high temperature, toxic gases | Obsidian, diamond, carbon fiber precursors | FTL engine core materials |
| Gas giant | No solid surface, orbital station harvesting | Rare gases, He-3 | Fusion reactor fuel |
| Asteroid belt | Fragmented environment, microgravity | Iron, nickel, platinum-group metals | Large station structural materials |
| Radiation | High radiation zones, heavy shielding required | Radioactive minerals, high-purity silicon crystals | Advanced computers / AI chips / top-tier compute chips |

**Design principle**: key technology core materials are bound to specific planet types, forcing exploration. A player cannot complete the full technology tree on the starter planet alone.

## Early-game loop (first 2 hours)

The first two hours must feel like Minecraft's opening — the player naturally learns to survive, build, smelt, and attempt a first expedition, and develops strong anticipation for "industry / automation / space."

### Spawn point design

Players spawn near `PlanetDef.spawn_point`, which guarantees: trees, stone, shallow water, and basic ore veins (copper, iron) are within visible range. No forced tutorial popups — guidance uses lightweight task hints + achievement toasts.

### 0-10 minutes: survive

- Goal: find trees → make crude tools → mine stone → start a fire
- Positive feedback: unlock achievements (Lumberjack / Stonemason / Fire Starter)
- Risk: night approaches, temperature drops (body temperature system is perceptible), campfire becomes an obvious goal

### 10-30 minutes: establish a base

- Goal: build a simple shelter (enclosed space ≥ 27 voxels) → place bed/sleeping bag (set respawn point)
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

3D worm noise generates connected caves containing ore veins, underground lakes, and rare crystals.

### Surface ruins

Procedurally generated abandoned buildings and mechanical wreckage containing blueprint fragments and advanced materials.

### Space debris

Abandoned ships and stations in planetary orbits. Players can enter, explore, and disassemble for recovery.

### Anomaly zones

Anti-gravity zones, time dilation zones (simulation tick rate variation), and high-radiation zones containing rare minerals.

**Discovery reward**: every POI has a unique blueprint, recipe, or material as an exploration reward, encouraging players to leave their comfort zone.

## Ship building

Ship construction is a core gameplay pillar (comparable to Space Engineers + Starbase):

- Build hull voxel by voxel → physics engine computes center of mass and inertia tensor
- Install thrusters (direction + thrust determines maneuverability), control seat (pilot seat), storage, weapons
- Atmospheric flight vs space flight physics differ (air resistance / lift vs pure Newtonian mechanics)
- Collision causes voxel-level damage → structural fracture → emergency repair tension

## Base building

- **Pressurization**: enclosed spaces can be pressurized → no spacesuit needed indoors
- **Power networks**: generators → wire blocks → powered devices
- **Defense systems**: automated turrets (Python AI-controlled), shield generators

## Hostile threats

- **Environmental**: extreme temperatures, vacuum, radiation, meteor impacts, volcanic eruptions
- **Biological**: procedurally generated hostile creatures (based on planet type), active at night and underground
- **PvP** (optional): piracy, territory disputes
- **Physics challenges**: orbital mechanics (correct Hohmann transfer required), landing (controlled deceleration thrust)

## Automation as game progression

Automation unfolds in four layers:

1. **Manual play**: hand-mining, hand-crafting, manual placement
2. **Simple mechanics**: conveyors, pipes, hoppers — physical transport
3. **Electrical networks and sensors**: signal wires, logic gates, timers, sensors, actuators
4. **Processing blocks and scripts**: Python-facing scripting via Wasmtime, full programmatic control

This ladder is central to the game's identity. Each layer provides a genuine capability increase, not just a convenience shortcut.

## Compute chips as progression items

A processing block must have a compute chip installed before it can run scripted logic. Chip quality affects:

- Wasmtime fuel per tick
- memory limit
- concurrency / execution capacity
- infrastructure pressure: power consumption, cooling requirement, physical space

Chip tiers are tied to specific planet types:

| Chip | Source | Capability |
|------|--------|------------|
| Stone Logic Chip | Early game, basic materials | Low fuel, simple state machines / timers only |
| Silicon Control Chip | Mid-game industrial | Standard automation controller |
| Cryo Compute Chip | Frozen planet exclusive | Higher fuel, lower power draw |
| Radiation-hardened AI Chip | Radiation planet exclusive | High-end scripting, robotics, scheduling hubs |

This achieves two goals simultaneously:

1. Stronger automation becomes a gameplay objective
2. Server-side script cost is bounded by in-world compute hardware scarcity

## Long-term AI inference

The design reserves a far-future path for AI inference inside the game's Python-facing environment. That is not a current implementation goal, but the architecture is intended to leave space for inference backends rather than assuming the feature exists now.

## Achievement system

Achievements serve as both feedback and lightweight player guidance, structured as a tree by technology age:

```
Start Game
├── Stone Age
│   ├── Lumberjack — obtain first wood block
│   ├── Stonemason — craft stone tools
│   ├── Home Sweet Home — build shelter (enclosed space ≥ 27 voxels)
│   └── Fire Starter — light first campfire
├── Metallurgy Age
│   ├── Alchemist — smelt first metal ingot in furnace
│   ├── Iron Age — craft iron tools
│   └── Master Builder — build structure over 1000 voxels
├── Steam Age
│   ├── Industrial Revolution — build first steam engine
│   ├── Automation Pioneer — first automated production line
│   └── Pipe Master — connect 10+ pipes
├── Electrical Age
│   ├── Hello World — run first Python script
│   ├── Robot Engineer — script-control robot to move 100 voxels
│   ├── Assembly Line King — automated factory produces 1000 items
│   └── Programmer — write 100+ lines of script
├── Space Age
│   ├── Liftoff! — ship leaves planet atmosphere for the first time
│   ├── One Small Step — land on a second planet
│   ├── Interstellar Traveler — visit 5 different planets
│   └── Station Commander — build orbital station
├── Exploration
│   ├── Spelunker — discover underground cave
│   ├── Archaeologist — discover ruins and obtain blueprint
│   ├── Deep Diver — reach the ocean floor
│   └── Void Traveler — fly 10000 voxels in space
├── Survival
│   ├── Hunger Games — survive after hunger reaches 0
│   ├── Ice and Fire — survive on both frozen and volcanic planets
│   ├── Brink of Suffocation — replenish oxygen within 1 second of depletion
│   └── Immortal — cumulatively recover 1000 HP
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

## Multiplayer interactions

- **Territory system**: players can claim area ownership and set access permissions (public / friends-only / guild-only / private)
- **Trade system**: face-to-face trade UI + ship-based cargo transport + interplanetary trade routes
- **Guilds / alliances**: shared bases, blueprints, tech tree progress, guild chat channels
- **PvP / PvE toggle**: server-configurable, or zone-based (safe zones / combat zones)
- **Leaderboards**: exploration progress, build scale, automation efficiency, combat stats
