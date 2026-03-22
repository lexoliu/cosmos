# 08. UI, Social Systems, and Achievements

## UI direction

The UI stack is based on:

- winit for windowing/input
- egui for in-game UI
- a compute-presented launch shell and menu path in the current client

The existing repository already contains:

- localized startup/menu/loading shell
- language switching
- loading-state tracking
- present-shader-driven menu and shell presentation

## Planned gameplay UI layers

The plan includes UI support for:

- start menu and settings
- loading and world-prewarm progress
- in-game HUD
- chat UI
- achievements UI
- machine/industry UI
- scripting editor and terminal
- building tools and blueprint tools

## Chat and social systems

The gameplay design calls for:

- quick chat
- whisper/private messaging
- system messages
- player interaction affordances
- guild/alliance and trade-oriented systems later

The codebase already includes protocol surfaces for chat packets and broadcasts.

## Achievements

The plan defines a broad achievement tree across:

- age progression
- exploration
- survival
- social interaction
- automation and scripting

This is intended both as feedback and as lightweight player guidance.

## Progress communication

The client startup shell already shows the design preference for visible progress, localized text, and stateful loading rather than a fake instant transition into game.

That same philosophy carries into future UI work across construction, automation, and progression surfaces.
