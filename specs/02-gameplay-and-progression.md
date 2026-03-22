# 02. Gameplay and Progression

## Modes

The planned game supports multiple modes:

- Survival
- Creative
- Educational
- Adventure

The current repository does not implement all mode-specific logic yet, but the plan establishes them as part of the product scope.

## Survival systems

The gameplay plan includes these player survival dimensions:

- health
- hunger
- oxygen
- body temperature
- radiation

These are intended to drive meaningful base-building, equipment, and exploration decisions.

## Progression ladder

The technology ladder is described as:

- Stone Age
- Metallurgy Age
- Steam Age
- Electrical Age
- Space Age
- Interstellar Age

This progression is tied to world exploration rather than purely local crafting. The plan explicitly states that the starter planet should not contain every material needed to finish the technology tree.

## Exploration as progression

Planet types are intended to gate major branches of technology. Examples in the plan include:

- desert planets for optics and solar materials
- frozen planets for low-temperature computation materials
- volcanic planets for advanced engine materials
- radiation planets for high-end compute and AI chips

This is important because scripting and automation power are not treated as free abstractions. They are a reward structure.

## Early-game loop

The plan defines a strong first-two-hours curve:

- survive the first night
- establish the first shelter
- smelt the first metal
- construct the first small industrial line

The progression is supposed to feel like a continuous acceleration of capability.

## Automation as game progression

Automation unfolds in layers:

- manual play
- simple mechanics
- electrical networks and sensors
- processing blocks and scripts

That ladder is central to the game’s identity.

## Compute chips as progression items

The scripting plan now explicitly requires **compute chips**.

A processing block must have a chip installed before it can run scripted logic. Chip quality affects:

- Wasmtime fuel per tick
- memory limit
- concurrency / execution capacity
- infrastructure pressure such as power, cooling, and space requirements

This achieves two goals at once:

1. stronger automation becomes a gameplay objective
2. server-side script cost is bounded by in-world compute hardware

## Long-term AI inference

The design also reserves a far-future path for AI inference inside the game’s Python-facing environment. That is not a current implementation goal, but it is part of the long-range product direction.
