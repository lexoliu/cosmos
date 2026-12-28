mod weather;

use egui::TextureHandle;
use egui_wgpu::{Renderer, RendererOptions, ScreenDescriptor};
use egui_winit::State as EguiState;
use gilrs::{Axis, Button, EventType, GamepadId, Gilrs};
use image::codecs::jpeg::JpegEncoder;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

use crate::app::{AppScreen, CosmosApp, LoadingSession};
use crate::camera::{CameraMove, CameraState};
use crate::game_mode::GameMode;
use crate::interaction::AchievementToastViewModel;
use crate::loading::LoadingPhase;
use crate::network_session::{RemoteEvent, RemoteSessionController};
use crate::player::{GravityContext, MoveIntent, PlayerBody};
use crate::render_bridge::RenderBridge;
use crate::save;
use crate::settings::{
    BindingAction, GamepadBindingAction, GamepadButtonBinding, InputBinding, InputBindings,
    PendingBinding,
};
use crate::streaming::ChunkStreamer;
use crate::ui::fade::{TOAST_VISIBLE_DURATION, toast_alpha};
use crate::ui::fonts::configure_egui_fonts;
use crate::ui::{HudOverlayState, PauseMenuAction, VisibleToast, draw_screen_ui};
use cosmos::ship_render::ShipRenderBridge;
use cosmos_core::coord::WorldPos;
use cosmos_engine::player_sim::MineOutcome;
use cosmos_engine::{
    EngineCommand, EngineConfig, EngineConsumers, EngineRuntime, ServerMode, SimulationStages,
    TickPacing,
};
use cosmos_physics::{FlightControlInput, InputFocus};
use cosmos_render::{
    AtmosphereComposition, DynamicResolutionController, GpuContext, PlanetAtmosphereConfig,
    PlanetImpostorDesc, PlanetImpostorGpu, RenderScale,
};
use glam::DVec3;

fn apply_camera(
    presenter: &mut cosmos_render::ComputePresenter,
    camera: CameraState,
) -> Result<(), std::num::TryFromIntError> {
    presenter.set_camera_origin(
        i32::try_from(camera.position.x)?,
        i32::try_from(camera.position.y)?,
        i32::try_from(camera.position.z)?,
    );
    let [x, y, z] = camera.eye_offset;
    presenter.set_camera_offset(x, y, z);
    presenter.set_camera_frame(camera.frame.to_array());
    presenter.set_camera_angles(camera.yaw_radians, camera.pitch_radians);
    Ok(())
}

fn local_body(session: &crate::ingame::InGameSession, spawn: WorldPos) -> PlayerBody {
    let pos = PlayerBody::spawn_at(spawn).world_position_dvec3();
    let gravity = GravityContext::from_planets(session.planets().iter(), pos);
    PlayerBody::spawn_on_surface_with_gravity(
        session.world().voxels(),
        session.materials(),
        spawn,
        &gravity,
    )
}

fn publish_body(
    session: &mut crate::ingame::InGameSession,
    camera: &mut Option<CameraState>,
    body: &PlayerBody,
) {
    session.sync_player_body(body);
    let (voxel, eye) = body.eye();
    let view = camera.get_or_insert_with(|| CameraState::from_spawn(voxel));
    view.set_position(voxel);
    view.frame = body.frame();
    view.set_eye_offset(eye.x, eye.y, eye.z);
}

/// Keep the grid pose and view in the same gravity frame across prediction,
/// server corrections and swim strokes.
fn publish_remote<'a>(
    session: &crate::ingame::InGameSession,
    camera: &'a mut Option<CameraState>,
) -> &'a mut CameraState {
    let feet = session.player_position();
    let view = camera.get_or_insert_with(|| CameraState::from_spawn(feet));
    let up = glam::I64Vec3::from_array(session.active_planet().radial_up_step(feet)).as_vec3();
    let previous = (view.frame * glam::Vec3::Y).round();
    if previous != up {
        // Each grid step preserves the tangent frame or crosses a cardinal face.
        view.frame = (glam::Quat::from_rotation_arc(previous, up) * view.frame).normalize();
    }
    let eye = session.eye_offset();
    view.set_position(feet);
    view.set_eye_offset(eye.x, eye.y, eye.z);
    view
}

fn apply_respawn(
    session: &mut crate::ingame::InGameSession,
    camera: &mut Option<CameraState>,
    body: &mut Option<PlayerBody>,
) -> bool {
    if session.is_remote() {
        return false;
    }
    let Some(spawn) = session.take_respawn_position() else {
        return false;
    };
    *camera = None;
    publish_body(session, camera, body.insert(local_body(session, spawn)));
    true
}

struct ActiveToast {
    toast: AchievementToastViewModel,
    created_at: Instant,
}

struct EguiRuntime {
    ctx: egui::Context,
    state: EguiState,
    renderer: Renderer,
    toasts: Vec<ActiveToast>,
    chat_message_times: Vec<Instant>,
}

struct SaveThumbnailTexture {
    path: std::path::PathBuf,
    texture: TextureHandle,
}

fn fps_cap_interval(fps_cap: Option<u16>) -> Option<Duration> {
    let fps = fps_cap?;
    Some(Duration::from_secs_f64(1.0 / f64::from(fps)))
}

/// Keep small wake-up delays from accumulating into a slower cadence.
/// An unsolicited early redraw or a missed interval starts a fresh cadence.
fn frame_deadline(requested: Option<Instant>, started: Instant, interval: Duration) -> Instant {
    let anchor = requested.filter(|at| *at <= started && started.duration_since(*at) < interval);
    anchor.unwrap_or(started) + interval
}

/// Simulation rate, independent of how fast frames are drawn.
const WORLD_TICK_RATE_HZ: u32 = 20;
const WORLD_TICK_INTERVAL: Duration =
    Duration::from_nanos(1_000_000_000 / WORLD_TICK_RATE_HZ as u64);
/// Most simulation time one frame will ever try to make up. After a long stall
/// — a breakpoint, a window drag, a slow chunk load — the backlog is dropped
/// instead of running hundreds of ticks and stalling again.
const MAX_WORLD_TICK_CATCH_UP: Duration = Duration::from_millis(250);

/// Maximum elapsed time between two Jump presses to toggle Creative flight.
const DOUBLE_TAP_FLIGHT_WINDOW: Duration = Duration::from_millis(300);

/// Detects double-taps on a single digital input (such as Space for Creative flight).
#[derive(Debug, Clone, Copy, Default)]
struct DoubleTapDetector {
    last_press: Option<Instant>,
}

impl DoubleTapDetector {
    fn record_press(&mut self, now: Instant) -> bool {
        if let Some(previous) = self.last_press
            && now.saturating_duration_since(previous) <= DOUBLE_TAP_FLIGHT_WINDOW
        {
            self.last_press = None;
            return true;
        }
        self.last_press = Some(now);
        false
    }

    const fn reset(&mut self) {
        self.last_press = None;
    }
}

/// Default window size, in logical pixels.
const DEFAULT_WINDOW_WIDTH: f64 = 1280.0;
const DEFAULT_WINDOW_HEIGHT: f64 = 720.0;

// Seed the controller by physical pixel count. Equal-sized images cost
// the same on a Retina window and a full-screen external display.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the scale is bounded by the render settings"
)]
fn initial_render_scale(
    width: u32,
    height: u32,
    ceiling: RenderScale,
    backend: cosmos_render::UpscalerBackend,
) -> RenderScale {
    // The 60 Hz starter coast settles near 960x540 on the profiled M2 Max.
    // Keep the default window's ray count for portable reconstruction.
    let budget = if backend == cosmos_render::UpscalerBackend::MetalFx {
        960.0 * 540.0
    } else {
        DEFAULT_WINDOW_WIDTH * DEFAULT_WINDOW_HEIGHT
    };
    let pixels = f64::from(width) * f64::from(height);
    RenderScale::clamp((budget / pixels).sqrt().min(f64::from(ceiling.get())) as f32)
}

#[allow(clippy::struct_excessive_bools)]
pub struct ClientRuntime {
    app: CosmosApp,
    gilrs: Gilrs,
    active_gamepad: Option<GamepadId>,
    runtime: tokio::runtime::Runtime,
    window: Option<std::sync::Arc<Window>>,
    window_id: Option<WindowId>,
    gpu: Option<GpuContext>,
    egui: Option<EguiRuntime>,
    render_bridge: RenderBridge,
    weather: weather::WeatherVisuals,
    ship_render_bridge: ShipRenderBridge,
    engine_mode: Option<ServerMode>,
    engine_consumers: Option<EngineConsumers>,
    remote_session: Option<RemoteSessionController>,
    camera: Option<CameraState>,
    save_thumbnail: Option<SaveThumbnailTexture>,
    frame_index: u32,
    scene_uploaded: bool,
    /// Generation of the scene the presenter currently holds; `None` means it
    /// holds nothing yet, so the next frame must upload whatever the bridge has.
    uploaded_scene_generation: Option<u64>,
    /// Last active frame. Pauses clear this anchor without consuming a partial tick.
    world_tick_clock: Option<Instant>,
    /// Simulated time short of the next world tick.
    world_tick_remainder: Duration,
    /// Continuous player body. Local sessions only; a remote session's
    /// position is the server's.
    player_body: Option<PlayerBody>,
    held_movement: HeldMovement,
    remote_stride: RemoteStride,
    held_flight: HeldFlightInput,
    primary_held: bool,
    jump_double_tap: DoubleTapDetector,
    cursor_grabbed: bool,
    /// Wall time the previous frame took, for integrating the player body.
    last_frame_seconds: f32,
    /// Accumulated unpaused visual animation time in seconds (drives foliage wind
    /// sway, radial Gerstner water waves, drifting clouds, and star scintillation).
    render_time_s: f32,
    /// Trades internal resolution for frame rate when the budget is missed.
    /// `None` while the player has dynamic resolution turned off.
    dynamic_resolution: Option<DynamicResolutionController>,
    /// Keeps terrain generated around the player. Local sessions only; a
    /// remote session's chunks arrive from the server.
    chunk_streamer: Option<ChunkStreamer>,
    next_redraw_at: Option<Instant>,
    debug_overlay_visible: bool,
    hud_overlay: HudOverlayState,
    pause_menu_visible: bool,
    last_frame_started_at: Option<Instant>,
    smoothed_fps: f32,
    last_window_title: String,
}

/// Pace whole-metre inputs independently of OS repeat and display refresh.
#[derive(Debug, Default)]
struct RemoteStride {
    remaining_m: f64,
    lateral_share: f32,
}

impl RemoteStride {
    fn advance(&mut self, intent: MoveIntent, dt: f32) -> Option<CameraMove> {
        let travel = f64::from(cosmos::actors::player_profile().movement.speed) * f64::from(dt);
        let axes = glam::Vec2::new(intent.right, intent.forward);
        if axes == glam::Vec2::ZERO {
            self.remaining_m = (self.remaining_m - travel).max(0.0);
            self.lateral_share = 0.0;
            return None;
        }
        // The first press responds immediately. Charge a full stride even
        // against a wall, so a held direction retries after surfacing.
        self.remaining_m =
            f64::mul_add(travel, -f64::from(axes.length().min(1.0)), self.remaining_m);
        if self.remaining_m >= 0.0 {
            return None;
        }
        self.remaining_m += 1.0;
        // The existing input stream carries one axis per step. Interleave
        // diagonals in proportion to stick travel without doubling speed.
        self.lateral_share += axes.x.abs() / (axes.x.abs() + axes.y.abs());
        if self.lateral_share >= 1.0 {
            self.lateral_share -= 1.0;
            Some(if axes.x > 0.0 {
                CameraMove::Right
            } else {
                CameraMove::Left
            })
        } else {
            Some(if axes.y > 0.0 {
                CameraMove::Forward
            } else {
                CameraMove::Backward
            })
        }
    }
}

/// Movement keys held down right now.
///
/// Movement used to be driven from key-press *events*, so walking ran at the
/// operating system's key-repeat rate: a step, a pause, then a stutter. A body
/// integrated once per frame needs to know what is held, not what was pressed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[allow(clippy::struct_excessive_bools)]
struct HeldMovement {
    stick: glam::Vec2,
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    jump: bool,
    crouch: bool,
    sprint: bool,
}

impl HeldMovement {
    const fn slot(&mut self, slot: MovementSlot) -> &mut bool {
        match slot {
            MovementSlot::Forward => &mut self.forward,
            MovementSlot::Backward => &mut self.backward,
            MovementSlot::Left => &mut self.left,
            MovementSlot::Right => &mut self.right,
            MovementSlot::Jump => &mut self.jump,
            MovementSlot::Crouch => &mut self.crouch,
            MovementSlot::Sprint => &mut self.sprint,
        }
    }

    fn set_stick(&mut self, x: f32, y: f32) {
        // Match the look stick's neutral zone, keeping full analogue travel outside it.
        const DEAD_ZONE: f32 = 0.2;
        let axes = glam::Vec2::new(x, y);
        let throttle = (axes.length().min(1.0) - DEAD_ZONE).max(0.0) / (1.0 - DEAD_ZONE);
        self.stick = axes.normalize_or_zero() * throttle;
    }

    fn intent(self, yaw: f32) -> MoveIntent {
        let forward = f32::from(u8::from(self.forward)) - f32::from(u8::from(self.backward));
        let right = f32::from(u8::from(self.right)) - f32::from(u8::from(self.left));
        MoveIntent {
            forward: (forward + self.stick.y).clamp(-1.0, 1.0),
            right: (right + self.stick.x).clamp(-1.0, 1.0),
            jump: self.jump,
            crouch: self.crouch,
            sprint: self.sprint,
            yaw,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MovementSlot {
    Forward,
    Backward,
    Left,
    Right,
    Jump,
    Crouch,
    Sprint,
}

/// Which movement slot a key drives, if any.
fn movement_slot(bindings: &InputBindings, key: &Key) -> Option<MovementSlot> {
    [
        (BindingAction::Jump, MovementSlot::Jump),
        (BindingAction::Crouch, MovementSlot::Crouch),
        (BindingAction::Sprint, MovementSlot::Sprint),
        (BindingAction::MoveForward, MovementSlot::Forward),
        (BindingAction::MoveBackward, MovementSlot::Backward),
        (BindingAction::MoveLeft, MovementSlot::Left),
        (BindingAction::MoveRight, MovementSlot::Right),
    ]
    .into_iter()
    .find_map(|(action, slot)| bindings.binding(action).matches_key(key).then_some(slot))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(clippy::struct_excessive_bools)]
struct HeldFlightInput {
    pitch_up: bool,
    pitch_down: bool,
    yaw_left: bool,
    yaw_right: bool,
    roll_left: bool,
    roll_right: bool,
    throttle_up: bool,
    throttle_down: bool,
    boost: bool,
    pending_toggle_sas: bool,
}

impl HeldFlightInput {
    fn update_key(
        &mut self,
        logical_key: &Key,
        physical_key: PhysicalKey,
        pressed: bool,
        repeat: bool,
    ) -> bool {
        if let PhysicalKey::Code(code) = physical_key {
            match code {
                KeyCode::KeyW => {
                    self.pitch_up = pressed;
                    return true;
                }
                KeyCode::KeyS => {
                    self.pitch_down = pressed;
                    return true;
                }
                KeyCode::KeyA => {
                    self.yaw_left = pressed;
                    return true;
                }
                KeyCode::KeyD => {
                    self.yaw_right = pressed;
                    return true;
                }
                KeyCode::KeyQ => {
                    self.roll_left = pressed;
                    return true;
                }
                KeyCode::KeyE => {
                    self.roll_right = pressed;
                    return true;
                }
                KeyCode::KeyT => {
                    if pressed && !repeat {
                        self.pending_toggle_sas = true;
                    }
                    return true;
                }
                KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                    self.throttle_up = pressed;
                    return true;
                }
                KeyCode::ControlLeft | KeyCode::ControlRight => {
                    self.throttle_down = pressed;
                    return true;
                }
                KeyCode::Space => {
                    self.boost = pressed;
                    return true;
                }
                _ => {}
            }
        }
        match logical_key {
            Key::Character(text) if text.eq_ignore_ascii_case("w") => {
                self.pitch_up = pressed;
                true
            }
            Key::Character(text) if text.eq_ignore_ascii_case("s") => {
                self.pitch_down = pressed;
                true
            }
            Key::Character(text) if text.eq_ignore_ascii_case("a") => {
                self.yaw_left = pressed;
                true
            }
            Key::Character(text) if text.eq_ignore_ascii_case("d") => {
                self.yaw_right = pressed;
                true
            }
            Key::Character(text) if text.eq_ignore_ascii_case("q") => {
                self.roll_left = pressed;
                true
            }
            Key::Character(text) if text.eq_ignore_ascii_case("e") => {
                self.roll_right = pressed;
                true
            }
            Key::Character(text) if text.eq_ignore_ascii_case("t") => {
                if pressed && !repeat {
                    self.pending_toggle_sas = true;
                }
                true
            }
            Key::Named(NamedKey::Shift) => {
                self.throttle_up = pressed;
                true
            }
            Key::Named(NamedKey::Control) => {
                self.throttle_down = pressed;
                true
            }
            Key::Named(NamedKey::Space) => {
                self.boost = pressed;
                true
            }
            _ => false,
        }
    }

    fn take_control_input(&mut self) -> FlightControlInput {
        let toggle_sas = std::mem::take(&mut self.pending_toggle_sas);
        let pitch = f64::from(u8::from(self.pitch_up)) - f64::from(u8::from(self.pitch_down));
        let yaw = f64::from(u8::from(self.yaw_right)) - f64::from(u8::from(self.yaw_left));
        let roll = f64::from(u8::from(self.roll_right)) - f64::from(u8::from(self.roll_left));
        let mut throttle_delta = (f64::from(u8::from(self.throttle_up))
            - f64::from(u8::from(self.throttle_down)))
            * 0.65;
        if self.boost && !self.throttle_down {
            throttle_delta = throttle_delta.max(0.85);
        }
        FlightControlInput {
            pitch,
            yaw,
            roll,
            heave: if self.boost { 1.0 } else { 0.0 },
            throttle_delta,
            boost: self.boost,
            toggle_sas,
            ..FlightControlInput::default()
        }
    }
}

/// What the interface is doing that would justify taking input from the game.
///
/// This decision used to be egui's: every window event went to
/// `State::on_window_event` first and whatever it reported as `consumed` was
/// withheld from the game. Two separate faults came out of that. egui reports
/// the keyboard consumed whenever *any* widget holds focus, and focus persists
/// until something takes it away, so one stray click on a text field silently
/// swallowed WASD for the rest of the session. And it reports the pointer
/// consumed from hover state -- but a locked cursor never moves, so it went on
/// hovering whatever HUD panel sat under the frozen position and claimed every
/// click, which is why breaking and placing blocks did nothing.
///
/// The game's own state is the honest answer, and it is a pure function of
/// flags, so it can be tested without a window or a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
struct InterfaceState {
    in_session: bool,
    pause_menu_visible: bool,
    chat_open: bool,
    script_editor_open: bool,
    machine_panel_open: bool,
    crafting_station_open: bool,
    inventory_open: bool,
    death_screen_open: bool,
}

impl InterfaceState {
    /// Outside a session, behind the pause menu, on the death screen, or with a modal/text
    /// surface open, the interface owns input. Otherwise the player does.
    const fn owns_input(self) -> bool {
        !self.in_session
            || self.pause_menu_visible
            || self.chat_open
            || self.script_editor_open
            || self.machine_panel_open
            || self.crafting_station_open
            || self.inventory_open
            || self.death_screen_open
    }

    /// Whether egui should be shown this event at all.
    ///
    /// Withheld rather than merely overruled: egui updates its hover state
    /// from pointer events it is shown, so letting them through and ignoring
    /// the verdict would still leave it hovering a panel it cannot see the
    /// cursor leave.
    const fn egui_should_see(self, pointer_event: bool) -> bool {
        !pointer_event || self.owns_input()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputAction {
    None,
    MenuNext,
    MenuPrev,
    MenuModeNext,
    MenuModePrev,
    Activate,
    OpenChat,
    ToggleScriptEditor,
    TogglePauseMenu,
    SelectQuickbar(usize),
    ReturnToMenu,
    Exit,
    BreakTarget,
    InteractTarget,
    QuickbarPrevious,
    QuickbarNext,
}

impl ClientRuntime {
    pub fn new(app: CosmosApp) -> Self {
        let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
        let gilrs = Gilrs::new().expect("failed to initialize gamepad input");
        Self {
            app,
            gilrs,
            active_gamepad: None,
            runtime,
            window: None,
            window_id: None,
            gpu: None,
            egui: None,
            render_bridge: RenderBridge::new(),
            weather: weather::WeatherVisuals::default(),
            ship_render_bridge: ShipRenderBridge::new(),
            engine_mode: None,
            engine_consumers: None,
            remote_session: None,
            camera: None,
            save_thumbnail: None,
            frame_index: 0,
            scene_uploaded: false,
            uploaded_scene_generation: None,
            world_tick_clock: None,
            world_tick_remainder: Duration::ZERO,
            player_body: None,
            held_movement: HeldMovement::default(),
            remote_stride: RemoteStride::default(),
            held_flight: HeldFlightInput::default(),
            primary_held: false,
            jump_double_tap: DoubleTapDetector::default(),
            cursor_grabbed: false,
            last_frame_seconds: 0.0,
            render_time_s: 0.0,
            dynamic_resolution: None,
            chunk_streamer: None,
            next_redraw_at: None,
            debug_overlay_visible: false,
            hud_overlay: HudOverlayState::default(),
            pause_menu_visible: false,
            last_frame_started_at: None,
            smoothed_fps: 0.0,
            last_window_title: String::new(),
        }
    }

    const fn map_gamepad_button(button: Button) -> Option<GamepadButtonBinding> {
        match button {
            Button::South => Some(GamepadButtonBinding::South),
            Button::East => Some(GamepadButtonBinding::East),
            Button::North => Some(GamepadButtonBinding::North),
            Button::West => Some(GamepadButtonBinding::West),
            Button::LeftTrigger => Some(GamepadButtonBinding::LeftTrigger),
            Button::RightTrigger => Some(GamepadButtonBinding::RightTrigger),
            Button::LeftTrigger2 => Some(GamepadButtonBinding::LeftTrigger2),
            Button::RightTrigger2 => Some(GamepadButtonBinding::RightTrigger2),
            Button::LeftThumb => Some(GamepadButtonBinding::LeftThumb),
            Button::RightThumb => Some(GamepadButtonBinding::RightThumb),
            Button::Select => Some(GamepadButtonBinding::Select),
            Button::Start => Some(GamepadButtonBinding::Start),
            Button::DPadUp => Some(GamepadButtonBinding::DPadUp),
            Button::DPadDown => Some(GamepadButtonBinding::DPadDown),
            Button::DPadLeft => Some(GamepadButtonBinding::DPadLeft),
            Button::DPadRight => Some(GamepadButtonBinding::DPadRight),
            _ => None,
        }
    }

    fn poll_gamepad(&mut self, event_loop: &ActiveEventLoop) {
        while let Some(event) = self.gilrs.next_event() {
            self.active_gamepad = Some(event.id);
            match event.event {
                EventType::Connected => {
                    self.active_gamepad = Some(event.id);
                }
                EventType::Disconnected => {
                    self.hud_overlay.gamepad_prompts = false;
                    self.clear_held_inputs();
                    if self.active_gamepad == Some(event.id) {
                        self.active_gamepad = self.gilrs.gamepads().next().map(|(id, _)| id);
                    }
                }
                EventType::ButtonPressed(button, _) => {
                    if let Some(binding) = Self::map_gamepad_button(button) {
                        self.hud_overlay.gamepad_prompts = true;
                        self.handle_gamepad_movement_button(binding, true);
                        self.handle_gamepad_button_pressed(event_loop, binding);
                    }
                }
                EventType::ButtonReleased(button, _) => {
                    if let Some(binding) = Self::map_gamepad_button(button) {
                        self.handle_gamepad_movement_button(binding, false);
                        if binding
                            == self
                                .app
                                .settings
                                .gamepad
                                .binding(GamepadBindingAction::BreakTarget)
                        {
                            self.release_primary();
                        }
                    }
                }
                _ => {}
            }
        }
        self.apply_gamepad_axes();
    }

    fn handle_gamepad_movement_button(&mut self, binding: GamepadButtonBinding, pressed: bool) {
        let interface_owns_input = self.interface_owns_input();
        let gamepad = &self.app.settings.gamepad;
        let slot = if gamepad.binding(GamepadBindingAction::Jump) == binding {
            Some(MovementSlot::Jump)
        } else if gamepad.binding(GamepadBindingAction::Crouch) == binding {
            Some(MovementSlot::Crouch)
        } else if gamepad.binding(GamepadBindingAction::Sprint) == binding {
            Some(MovementSlot::Sprint)
        } else {
            None
        };
        if let Some(slot) = slot {
            *self.held_movement.slot(slot) = pressed && !interface_owns_input;
            if slot == MovementSlot::Jump
                && pressed
                && !interface_owns_input
                && self.is_local_creative_session()
                && self.jump_double_tap.record_press(Instant::now())
            {
                self.toggle_creative_flight();
            }
        }
    }

    const fn is_local_creative_session(&self) -> bool {
        matches!(
            &self.app.screen,
            AppScreen::InGame(session)
                if matches!(session.game_mode(), GameMode::Creative) && !session.is_remote()
        )
    }

    fn toggle_creative_flight(&mut self) {
        let AppScreen::InGame(session) = &self.app.screen else {
            return;
        };
        if session.game_mode() != GameMode::Creative || session.is_remote() {
            return;
        }
        let body = self
            .player_body
            .get_or_insert_with(|| local_body(session, session.player_position()));
        body.toggle_flying();
    }

    fn handle_gamepad_button_pressed(
        &mut self,
        event_loop: &ActiveEventLoop,
        binding: GamepadButtonBinding,
    ) {
        let pending_binding = match &self.app.screen {
            AppScreen::Settings(state) => state.awaiting_binding,
            AppScreen::StartMenu(_)
            | AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Exiting => None,
        };
        if let Some(PendingBinding::Gamepad(action)) = pending_binding {
            self.app.rebind_gamepad_control(action, binding);
            if let AppScreen::Settings(state) = &mut self.app.screen {
                state.awaiting_binding = None;
            }
            self.update_window_title();
            return;
        }
        if pending_binding.is_some() {
            return;
        }
        let action = match &self.app.screen {
            AppScreen::StartMenu(_) => match binding {
                GamepadButtonBinding::DPadDown => InputAction::MenuNext,
                GamepadButtonBinding::DPadUp => InputAction::MenuPrev,
                GamepadButtonBinding::DPadRight => InputAction::MenuModeNext,
                GamepadButtonBinding::DPadLeft => InputAction::MenuModePrev,
                GamepadButtonBinding::South => InputAction::Activate,
                GamepadButtonBinding::East | GamepadButtonBinding::Start => InputAction::Exit,
                _ => InputAction::None,
            },
            AppScreen::Loading(_) | AppScreen::RemoteLoading(_) => InputAction::None,
            AppScreen::InGame(session) => {
                if session.chat().is_open() {
                    match binding {
                        GamepadButtonBinding::East => InputAction::Activate,
                        _ => InputAction::None,
                    }
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::OpenChat)
                    == binding
                {
                    InputAction::OpenChat
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::ToggleScriptEditor)
                    == binding
                {
                    InputAction::ToggleScriptEditor
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::InteractTarget)
                    == binding
                {
                    InputAction::InteractTarget
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::BreakTarget)
                    == binding
                {
                    InputAction::BreakTarget
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::QuickbarPrevious)
                    == binding
                {
                    InputAction::QuickbarPrevious
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::QuickbarNext)
                    == binding
                {
                    InputAction::QuickbarNext
                } else if binding == GamepadButtonBinding::Start {
                    InputAction::ReturnToMenu
                } else {
                    InputAction::None
                }
            }
            AppScreen::Settings(_) => match binding {
                GamepadButtonBinding::East | GamepadButtonBinding::Start => {
                    InputAction::ReturnToMenu
                }
                _ => InputAction::None,
            },
            AppScreen::Exiting => InputAction::Exit,
        };
        self.apply_input_action(event_loop, action);
    }

    fn apply_gamepad_axes(&mut self) {
        self.held_movement.stick = glam::Vec2::ZERO;
        let Some(gamepad_id) = self.active_gamepad else {
            return;
        };
        if self.in_game_inputs_locked() {
            return;
        }
        let Some(camera) = &mut self.camera else {
            return;
        };
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        if session.chat().is_open() {
            return;
        }
        let gamepad = self.gilrs.gamepad(gamepad_id);
        let turn_x = gamepad.value(Axis::RightStickX);
        let turn_y = gamepad.value(Axis::RightStickY);
        if turn_x.abs() >= 0.2 || turn_y.abs() >= 0.2 {
            // Preserve six pointer units per 60 Hz frame at any display refresh.
            let scale = f64::from(self.last_frame_seconds) * 360.0;
            camera.turn(f64::from(turn_x) * scale, -f64::from(turn_y) * scale);
        }

        let x = gamepad.value(Axis::LeftStickX);
        let y = gamepad.value(Axis::LeftStickY);
        self.held_movement.set_stick(x, y);
    }

    fn apply_pause_menu_action(&mut self, event_loop: &ActiveEventLoop, action: PauseMenuAction) {
        match action {
            PauseMenuAction::None => {}
            PauseMenuAction::Resume => {
                self.pause_menu_visible = false;
            }
            PauseMenuAction::OpenSettings => {
                self.pause_menu_visible = false;
                self.app.open_settings_from_game();
            }
            PauseMenuAction::ReferenceScreenshot => {
                self.pause_menu_visible = false;
                self.capture_and_notify_reference_screenshot();
            }
            PauseMenuAction::HostGame => {
                self.app.host_current_session();
                self.pause_menu_visible = false;
            }
            PauseMenuAction::ReturnToMenu => {
                self.pause_menu_visible = false;
                self.apply_input_action(event_loop, InputAction::ReturnToMenu);
            }
            PauseMenuAction::ExitGame => {
                self.pause_menu_visible = false;
                self.apply_input_action(event_loop, InputAction::Exit);
            }
        }
    }

    const fn in_game_inputs_locked(&self) -> bool {
        self.pause_menu_visible
            || self.hud_overlay.show_inventory
            || matches!(
                &self.app.screen,
                AppScreen::InGame(session)
                    if session.is_dead()
                        || session.machine_panel().is_some()
                        || session.crafting_station().is_some()
                        || session.script_editor().is_some()
            )
    }

    /// Whether the interface, rather than the game, should receive input.
    const fn interface_owns_input(&self) -> bool {
        self.interface_state().owns_input()
    }

    const fn interface_state(&self) -> InterfaceState {
        match &self.app.screen {
            AppScreen::InGame(session) => InterfaceState {
                in_session: true,
                pause_menu_visible: self.pause_menu_visible,
                chat_open: session.chat().is_open(),
                script_editor_open: session.script_editor().is_some(),
                machine_panel_open: session.machine_panel().is_some(),
                crafting_station_open: session.crafting_station().is_some(),
                inventory_open: self.hud_overlay.show_inventory,
                death_screen_open: session.is_dead(),
            },
            _ => InterfaceState {
                in_session: false,
                pause_menu_visible: self.pause_menu_visible,
                chat_open: false,
                script_editor_open: false,
                machine_panel_open: false,
                crafting_station_open: false,
                inventory_open: false,
                death_screen_open: false,
            },
        }
    }

    fn apply_input_action(&mut self, event_loop: &ActiveEventLoop, action: InputAction) {
        if self.pause_menu_visible
            && matches!(
                action,
                InputAction::BreakTarget
                    | InputAction::InteractTarget
                    | InputAction::SelectQuickbar(_)
                    | InputAction::QuickbarNext
                    | InputAction::QuickbarPrevious
                    | InputAction::OpenChat
                    | InputAction::ToggleScriptEditor
            )
        {
            return;
        }
        match action {
            InputAction::None => return,
            InputAction::MenuNext
            | InputAction::MenuPrev
            | InputAction::MenuModeNext
            | InputAction::MenuModePrev => {
                if let AppScreen::StartMenu(menu) = &mut self.app.screen {
                    apply_start_menu_action(menu, action);
                }
            }
            InputAction::Activate => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.close_chat();
                } else {
                    self.app.activate_menu_selection();
                    self.reset_scene_upload();
                }
            }
            InputAction::OpenChat => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.open_chat();
                }
            }
            InputAction::ToggleScriptEditor => self.toggle_script_editor(),
            InputAction::SelectQuickbar(slot) => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.select_slot(slot);
                }
            }
            InputAction::QuickbarPrevious => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.cycle_slot(-1);
                }
            }
            InputAction::QuickbarNext => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.cycle_slot(1);
                }
            }
            InputAction::BreakTarget => self.press_primary(),
            InputAction::InteractTarget => self.press_secondary(),
            InputAction::TogglePauseMenu => {
                if matches!(self.app.screen, AppScreen::InGame(_)) {
                    self.pause_menu_visible = !self.pause_menu_visible;
                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
                }
            }
            InputAction::ReturnToMenu => {
                self.close_remote_session();
                let thumbnail = self.capture_save_thumbnail();
                self.app
                    .return_to_start_menu_with_thumbnail(thumbnail.as_deref());
                self.reset_scene_upload();
            }
            InputAction::Exit => {
                self.close_remote_session();
                let thumbnail = self.capture_save_thumbnail();
                self.app.prepare_exit_with_thumbnail(thumbnail.as_deref());
                event_loop.exit();
            }
        }
        self.update_window_title();
    }

    fn toggle_script_editor(&mut self) {
        if let AppScreen::InGame(session) = &mut self.app.screen {
            if session.script_editor().is_some() {
                session.close_script_editor();
            } else if let Some(target) = session.target() {
                let _ = session.interact_target();
                if session.target() != Some(target) && session.script_editor().is_none() {
                    session
                        .apply_probe(crate::ingame::InteractionProbeResult { hit: Some(target) });
                }
            }
        }
    }

    pub fn run(self) -> Result<(), winit::error::EventLoopError> {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut runtime = self;
        event_loop.run_app(&mut runtime)
    }

    fn update_window_title(&mut self) {
        let Some(window) = &self.window else {
            return;
        };

        let title = match &self.app.screen {
            AppScreen::StartMenu(menu) => {
                let localizer = &self.app.localizer;
                let language_label = self.current_language_label();
                format!(
                    "{} — {} — {} — {}",
                    localizer.get("menu.title"),
                    menu.selected().label(localizer),
                    menu.selected_mode().label(localizer),
                    language_label
                )
            }
            AppScreen::Loading(session) => {
                let localizer = &self.app.localizer;
                let state = session.state();
                format!(
                    "{} — {} {}/{}",
                    localizer.get("loading.title"),
                    state.localized_label(localizer),
                    state.completed_steps(),
                    state.total_steps()
                )
            }
            AppScreen::RemoteLoading(state) => {
                let localizer = &self.app.localizer;
                let loading = state.state();
                format!(
                    "{} — {} {}/{}",
                    localizer.get("loading.title"),
                    loading.localized_label(localizer),
                    loading.completed_steps(),
                    loading.total_steps()
                )
            }
            AppScreen::InGame(session) => {
                let localizer = &self.app.localizer;
                format!(
                    "{} — {} — {}",
                    localizer.get("menu.title"),
                    session.active_planet().name,
                    session.game_mode().label(localizer),
                )
            }
            AppScreen::Settings(_) => {
                format!(
                    "{} — {}",
                    self.app.localizer.get("settings.title"),
                    self.current_language_label()
                )
            }
            AppScreen::Exiting => self.app.localizer.get("menu.title").to_owned(),
        };
        if self.last_window_title != title {
            window.set_title(&title);
            self.last_window_title = title;
        }
    }

    fn current_language_label(&self) -> &str {
        self.app
            .localizer
            .language_label(self.app.localizer.language())
    }

    fn frame_interval(&self) -> Option<Duration> {
        fps_cap_interval(self.app.settings.fps_cap)
    }

    fn schedule_next_redraw(&mut self, event_loop: &ActiveEventLoop) {
        let Some(window) = &self.window else {
            return;
        };
        if let Some(frame_interval) = self.frame_interval() {
            let started = self.last_frame_started_at.expect("redraw follows a frame");
            let next_redraw_at = frame_deadline(self.next_redraw_at, started, frame_interval);
            if next_redraw_at > Instant::now() {
                self.next_redraw_at = Some(next_redraw_at);
                event_loop.set_control_flow(ControlFlow::WaitUntil(next_redraw_at));
                return;
            }
        }
        self.next_redraw_at = None;
        event_loop.set_control_flow(ControlFlow::Poll);
        window.request_redraw();
    }

    fn shutdown_local_engine(&mut self) {
        if let Some(mode) = self.engine_mode.take() {
            let _ = mode.shutdown();
        }
        self.engine_consumers = None;
    }

    fn ensure_local_engine_running(&mut self) {
        let AppScreen::InGame(session) = &self.app.screen else {
            self.shutdown_local_engine();
            return;
        };
        if session.is_remote() {
            self.shutdown_local_engine();
            return;
        }
        if self.engine_mode.is_none() {
            let mut config = EngineConfig::headless_manual(session.active_planet().seed);
            config.planet_name.clone_from(&session.active_planet().name);
            config.pacing = TickPacing::FixedRate {
                interval: WORLD_TICK_INTERVAL,
            };
            config.simulation.stages = SimulationStages::ALL;
            match EngineRuntime::spawn(config) {
                Ok((handle, consumers)) => {
                    let _ = handle.try_send(EngineCommand::RegisterPlayer {
                        player_id: cosmos_net::PlayerId(1),
                        name: self.app.local_identity.code().to_string(),
                        position: session.player_position(),
                    });
                    self.engine_mode = Some(ServerMode::singleplayer(handle));
                    self.engine_consumers = Some(consumers);
                }
                Err(error) => {
                    tracing::error!(%error, "failed to spawn local cosmos-engine runtime");
                }
            }
        }
    }

    fn poll_local_engine_host_upgrade(&mut self) {
        let Some(bind_addr) = self.app.take_pending_host_bind() else {
            return;
        };
        self.ensure_local_engine_running();
        let Some(mode) = self.engine_mode.take() else {
            return;
        };
        match mode.open_to_network(bind_addr, self.runtime.handle()) {
            Ok(hosted_mode) => {
                if let Some(bound) = hosted_mode.host_bind_addr() {
                    tracing::info!(
                        bind_addr = %bound,
                        "upgraded live singleplayer session to ServerMode::Host in place"
                    );
                }
                self.engine_mode = Some(hosted_mode);
            }
            Err(transition_err) => {
                let (preserved, error) = transition_err.into_parts();
                tracing::error!(%error, %bind_addr, "in-place Host listener bind failed");
                self.engine_mode = Some(preserved);
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.set_host_mode(false);
                }
            }
        }
    }

    fn drain_local_engine_snapshots(&mut self) {
        let Some(consumers) = self.engine_consumers.as_ref() else {
            return;
        };
        while let Ok(snapshot) = consumers.render_rx.try_recv() {
            let _ = self.render_bridge.apply_render_snapshot(&snapshot);
        }
    }

    fn clear_presenter_scene(&mut self) {
        if self.uploaded_scene_generation.take().is_some()
            && let Some(gpu) = &mut self.gpu
        {
            gpu.presenter.clear_particles(&gpu.queue);
            gpu.presenter.scene_arena_mut().clear();
            let _ = gpu.presenter.flush_scene_arena(&gpu.device, &gpu.queue);
            self.render_bridge.mark_presenter_unsynced();
        }
    }

    fn reset_scene_upload(&mut self) {
        self.shutdown_local_engine();
        self.clear_presenter_scene();
        self.render_bridge = RenderBridge::new();
        self.weather = weather::WeatherVisuals::default();
        self.ship_render_bridge = ShipRenderBridge::new();
        self.camera = None;
        self.save_thumbnail = None;
        self.scene_uploaded = false;
        self.player_body = None;
        self.clear_held_inputs();
        self.chunk_streamer = None;
        self.pause_menu_visible = false;
    }

    fn close_remote_session(&mut self) {
        if let Some(remote_session) = self.remote_session.take() {
            remote_session.close();
        }
    }

    fn return_to_menu_with_network_error(&mut self, message: String) {
        self.close_remote_session();
        self.app.return_to_start_menu();
        self.reset_scene_upload();
        if let AppScreen::StartMenu(menu) = &mut self.app.screen {
            menu.set_network_error(message);
        }
    }

    fn apply_remote_frame(&mut self, frame: cosmos_net::ServerFrame) {
        if !matches!(self.app.screen, AppScreen::InGame(_)) {
            self.app.enter_remote_game(GameMode::Survival);
            self.reset_scene_upload();
        }
        let AppScreen::InGame(session) = &mut self.app.screen else {
            panic!("remote frame requires in-game session");
        };
        if frame.tick.0 != session.world_tick() {
            self.world_tick_remainder = Duration::ZERO;
            self.world_tick_clock = None;
        }
        session.set_world_tick(frame.tick.0);
        for routed in frame.into_routed_packets() {
            session.apply_server_packet(&routed.packet);
        }
        session.finalize_remote_frame();
        self.render_bridge.sync_session(session);
        publish_remote(session, &mut self.camera);
        self.app.complete_remote_loading();
        self.scene_uploaded = true;
    }

    fn flush_remote_client_packets(&mut self) {
        let Some(remote_session) = self.remote_session.as_ref() else {
            return;
        };
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        for packet in session.drain_client_packets() {
            remote_session.send(packet);
        }
    }

    fn poll_remote_session(&mut self) {
        if self.app.remote_loading_launch().is_some() && self.remote_session.is_none() {
            let launch = self
                .app
                .remote_loading_launch()
                .expect("remote loading screen requires launch config");
            let remote_session =
                RemoteSessionController::spawn(self.app.local_identity.secret_bytes(), launch)
                    .unwrap_or_else(|error| panic!("spawn remote session controller: {error}"));
            self.remote_session = Some(remote_session);
            self.app
                .set_remote_loading_phase(LoadingPhase::ConnectServer);
            self.update_window_title();
        }

        loop {
            let event = self
                .remote_session
                .as_ref()
                .and_then(RemoteSessionController::try_recv);
            let Some(event) = event else {
                break;
            };
            match event {
                RemoteEvent::Connected => {
                    self.app.set_remote_loading_phase(LoadingPhase::SyncWorld);
                }
                RemoteEvent::Frame(frame) => self.apply_remote_frame(frame),
                RemoteEvent::Failed(message) => {
                    self.return_to_menu_with_network_error(message);
                    break;
                }
                RemoteEvent::Closed => {
                    self.return_to_menu_with_network_error("connection closed".to_owned());
                    break;
                }
            }
        }

        if self.app.remote_session_active() {
            self.flush_remote_client_packets();
        } else if !matches!(self.app.screen, AppScreen::RemoteLoading(_)) {
            self.close_remote_session();
        }
    }

    fn push_session_toasts(&mut self, now: Instant) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        for toast in session.drain_toasts() {
            egui.toasts.push(ActiveToast {
                toast,
                created_at: now,
            });
        }
    }

    fn prune_toasts(&mut self, now: Instant) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        egui.toasts
            .retain(|toast| now.duration_since(toast.created_at) < TOAST_VISIBLE_DURATION);
    }

    fn sync_chat_message_times(&mut self, now: Instant) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        let AppScreen::InGame(session) = &self.app.screen else {
            egui.chat_message_times.clear();
            return;
        };
        let history_len = session.chat().history().len();
        egui.chat_message_times.truncate(history_len);
        if egui.chat_message_times.len() < history_len {
            egui.chat_message_times.resize(history_len, now);
        }
    }

    fn sync_ingame_state(&mut self) {
        if let AppScreen::Loading(LoadingSession::Terrain(loading)) = &mut self.app.screen {
            self.render_bridge.sync_world(loading.world.voxels_mut());
            return;
        }
        let Some(session) = self.app.screen.scene_mut() else {
            if self.scene_uploaded || self.render_bridge.uploaded_chunk_count() > 0 {
                self.reset_scene_upload();
            }
            return;
        };
        if !self.scene_uploaded {
            self.render_bridge.sync_session(session);
            if session.is_remote() {
                publish_remote(session, &mut self.camera);
            } else {
                let body = local_body(session, session.player_position());
                publish_body(session, &mut self.camera, &body);
            }
            self.scene_uploaded = true;
        }
    }

    fn capture_save_thumbnail(&self) -> Option<Vec<u8>> {
        let AppScreen::InGame(session) = &self.app.screen else {
            return None;
        };
        let gpu = self
            .gpu
            .as_ref()
            .expect("in-game thumbnail capture requires an initialized GPU");
        let camera = self
            .camera
            .unwrap_or_else(|| CameraState::from_spawn(session.player_position()));
        let mut presenter = cosmos_render::ComputePresenter::new(
            &gpu.device,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            320,
            180,
        );
        presenter.set_frame_index(self.frame_index);
        apply_camera(&mut presenter, camera).ok()?;
        self.weather
            .sync_thumbnail(session, &gpu.device, &gpu.queue, &mut presenter);
        presenter.set_time_s(self.render_time_s);
        let origin = [camera.position.x, camera.position.y, camera.position.z];
        let impostors = Self::build_planet_impostors(
            self.chunk_streamer.as_ref(),
            session,
            origin,
            camera.eye_offset,
        );
        presenter.upload_planet_impostors(&gpu.device, &gpu.queue, &impostors);
        presenter.upload_material_palette(
            &gpu.device,
            &gpu.queue,
            self.render_bridge.material_palette(),
        );
        presenter.set_camera_fov_degrees(self.app.settings.gameplay.camera_fov_degrees);
        presenter.upload_scene_words(&gpu.device, &gpu.queue, self.render_bridge.payload_words());
        let preset = u32::from(
            self.render_bridge.uploaded_chunk_count() > 0
                && self.render_bridge.uploaded_word_count() > 0,
        );
        let frame = presenter.render_to_rgb(&gpu.device, &gpu.queue, preset);
        let mut jpeg = Vec::new();
        let mut encoder = JpegEncoder::new(&mut jpeg);
        encoder
            .encode(
                &frame.rgb,
                frame.width,
                frame.height,
                image::ColorType::Rgb8.into(),
            )
            .expect("encode save thumbnail");
        Some(jpeg)
    }

    fn capture_and_notify_reference_screenshot(&mut self) {
        let result = self.capture_reference_screenshot_png();
        if let AppScreen::InGame(session) = &mut self.app.screen {
            match result {
                Ok(path) => {
                    session.push_system_message(self.app.localizer.format(
                        "system.reference_screenshot_saved",
                        &[("path", &path.display().to_string())],
                    ));
                }
                Err(error) => {
                    session.push_system_message(
                        self.app
                            .localizer
                            .format("system.reference_screenshot_failed", &[("error", &error)]),
                    );
                }
            }
        }
    }

    fn capture_reference_screenshot_png(&self) -> Result<std::path::PathBuf, String> {
        let Some(gpu) = &self.gpu else {
            return Err("GPU context unavailable".to_owned());
        };
        if self.camera.is_none() {
            return Err("camera unavailable".to_owned());
        }
        // The displayed frame already owns the camera, dynamic bodies and
        // resident terrain. A screenshot must not replace its scene buffer.
        let (width, height) = self.window.as_ref().map_or((640, 360), |window| {
            let size = window.inner_size();
            (size.width.max(1), size.height.max(1))
        });
        let config = cosmos_render::reference::ReferenceConfig::default()
            .with_resolution(width.min(1280), height.min(720));
        let capture = gpu
            .capture_reference_screenshot(&config)
            .map_err(|e| e.to_string())?;
        let dir = dirs::data_dir()
            .ok_or_else(|| "data directory unavailable".to_owned())?
            .join("cosmos")
            .join("screenshots");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let path = dir.join(format!("cosmos_ref_{ts}.png"));
        capture
            .image
            .write_agx_png(&path, capture.exposure)
            .map_err(|e| e.to_string())?;
        Ok(path)
    }

    fn sync_save_thumbnail_texture(&mut self, ctx: &egui::Context) {
        let selected_thumbnail_path = match &self.app.screen {
            AppScreen::StartMenu(menu) => menu
                .selected_save()
                .map(|save| save::save_thumbnail_path(&save.save_dir)),
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => None,
        };
        let Some(path) = selected_thumbnail_path else {
            self.save_thumbnail = None;
            return;
        };
        if self
            .save_thumbnail
            .as_ref()
            .is_some_and(|thumbnail| thumbnail.path == path)
        {
            return;
        }
        if !path.exists() {
            self.save_thumbnail = None;
            return;
        }
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("read save thumbnail {}: {error}", path.display()));
        let image = image::load_from_memory(&bytes)
            .unwrap_or_else(|error| panic!("decode save thumbnail {}: {error}", path.display()))
            .to_rgba8();
        let size = [image.width() as usize, image.height() as usize];
        let texture = ctx.load_texture(
            "save-thumbnail",
            egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw()),
            egui::TextureOptions::LINEAR,
        );
        self.save_thumbnail = Some(SaveThumbnailTexture { path, texture });
    }

    fn handle_key_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        event: &winit::event::KeyEvent,
        egui_response: bool,
    ) {
        // Movement is held-state, not an event stream, so releases
        // matter as much as presses. A release is always honoured even
        // when egui consumed the event, or a key held while a panel
        // opens would stay stuck down.
        let interface_owns_input = self.interface_owns_input();
        let pressed = event.state == ElementState::Pressed;
        let controls = &self.app.settings.controls;
        if controls
            .binding(BindingAction::PrimaryAction)
            .matches_key(&event.logical_key)
        {
            if !pressed {
                self.release_primary();
            } else if event.repeat {
                return;
            }
        } else if event.repeat
            && controls
                .binding(BindingAction::SecondaryAction)
                .matches_key(&event.logical_key)
        {
            return;
        }
        let piloting = matches!(
            &self.app.screen,
            AppScreen::InGame(session) if session.input_focus() == InputFocus::FlightControl
        );
        if piloting || !pressed {
            let _ = self.held_flight.update_key(
                &event.logical_key,
                event.physical_key,
                pressed && !interface_owns_input && piloting,
                event.repeat,
            );
        }
        if let Some(slot) = movement_slot(&self.app.settings.controls, &event.logical_key) {
            *self.held_movement.slot(slot) = pressed && !interface_owns_input && !piloting;
            // Fresh double-tap on Jump toggles free flight in Creative mode;
            // ignore OS key-repeat events so holding Space never toggles flight.
            if slot == MovementSlot::Jump
                && pressed
                && !event.repeat
                && !interface_owns_input
                && !piloting
                && self.is_local_creative_session()
                && self.jump_double_tap.record_press(Instant::now())
            {
                self.toggle_creative_flight();
            }
        }
        // Escape and the panel toggles still have to reach the game
        // while the interface has the keyboard, or there would be no
        // way to close the thing holding it.
        if event.state == ElementState::Pressed && !(egui_response && interface_owns_input) {
            self.handle_pressed_key(event_loop, &event.logical_key);
        }
    }

    fn handle_pressed_key(&mut self, event_loop: &ActiveEventLoop, key: &Key) {
        self.hud_overlay.gamepad_prompts = false;
        if self.handle_pending_key_rebind(key) {
            return;
        }
        if self.handle_in_game_overlay_key(key) {
            return;
        }

        let action = match &self.app.screen {
            AppScreen::StartMenu(_) => match key {
                Key::Named(NamedKey::ArrowDown) => InputAction::MenuNext,
                Key::Named(NamedKey::ArrowUp) => InputAction::MenuPrev,
                Key::Named(NamedKey::ArrowRight) => InputAction::MenuModeNext,
                Key::Named(NamedKey::ArrowLeft) => InputAction::MenuModePrev,
                Key::Named(NamedKey::Enter) => InputAction::Activate,
                Key::Named(NamedKey::Escape) => InputAction::Exit,
                _ => InputAction::None,
            },
            AppScreen::Loading(_) | AppScreen::RemoteLoading(_) => InputAction::None,
            AppScreen::InGame(session) => {
                let chat_open = session.chat().is_open();
                let piloting = session.input_focus() == InputFocus::FlightControl;
                let modal_open = self.in_game_inputs_locked()
                    || self.hud_overlay.show_build_tools
                    || self.hud_overlay.show_achievements;
                resolve_in_game_key_action_with_controls(
                    &self.app.settings.controls,
                    chat_open,
                    modal_open,
                    piloting,
                    key,
                )
            }
            AppScreen::Settings(_) => {
                if matches!(key, Key::Named(NamedKey::Enter | NamedKey::Escape)) {
                    self.app.return_from_settings();
                    self.update_window_title();
                }
                return;
            }
            AppScreen::Exiting => InputAction::Exit,
        };

        self.apply_input_action(event_loop, action);
    }

    fn handle_pending_key_rebind(&mut self, key: &Key) -> bool {
        let pending_binding = match &self.app.screen {
            AppScreen::Settings(state) => state.awaiting_binding,
            AppScreen::StartMenu(_)
            | AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Exiting => None,
        };
        if let Some(PendingBinding::Keyboard(action)) = pending_binding {
            match key {
                Key::Named(NamedKey::Escape) => {
                    if let AppScreen::Settings(state) = &mut self.app.screen {
                        state.awaiting_binding = None;
                    }
                }
                _ => {
                    if let Some(binding) = InputBinding::from_key(key) {
                        self.app.rebind_control(action, binding);
                        if let AppScreen::Settings(state) = &mut self.app.screen {
                            state.awaiting_binding = None;
                        }
                    }
                }
            }
            self.update_window_title();
            return true;
        }
        pending_binding.is_some()
    }

    #[allow(clippy::too_many_lines)]
    fn handle_in_game_overlay_key(&mut self, key: &Key) -> bool {
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return false;
        };
        let chat_or_editor_open = session.chat().is_open() || session.script_editor().is_some();
        let piloting = session.input_focus() == InputFocus::FlightControl;
        let controls = &self.app.settings.controls;
        let handled = if self.hud_overlay.show_inventory
            && matches!(key, Key::Named(NamedKey::Escape))
        {
            self.hud_overlay.show_inventory = false;
            session.inventory_close_cleanup();
            true
        } else if session.crafting_station().is_some()
            && matches!(key, Key::Named(NamedKey::Escape))
        {
            session.close_crafting_station();
            true
        } else if session.machine_panel().is_some() && matches!(key, Key::Named(NamedKey::Escape)) {
            session.close_machine_panel();
            true
        } else if self.hud_overlay.show_build_tools && matches!(key, Key::Named(NamedKey::Escape)) {
            self.hud_overlay.show_build_tools = false;
            true
        } else if self.hud_overlay.show_achievements && matches!(key, Key::Named(NamedKey::Escape))
        {
            self.hud_overlay.show_achievements = false;
            true
        } else if piloting
            && !chat_or_editor_open
            && !self.pause_menu_visible
            && !self.hud_overlay.show_inventory
            && session.crafting_station().is_none()
            && session.machine_panel().is_none()
            && !session.is_dead()
            && matches!(key, Key::Character(text) if text.eq_ignore_ascii_case("f"))
        {
            if let Some((exit_pos, exit_vel)) = session.unboard_ship(true) {
                #[allow(clippy::cast_possible_truncation)]
                let exit_voxel = WorldPos {
                    x: exit_pos.x.floor() as i64,
                    y: exit_pos.y.floor() as i64,
                    z: exit_pos.z.floor() as i64,
                };
                let mut body = local_body(session, exit_voxel);
                body.set_velocity(exit_vel.as_vec3());
                publish_body(session, &mut self.camera, &body);
                self.player_body = Some(body);
                self.held_flight = HeldFlightInput::default();
                self.render_bridge.sync_session(session);
            }
            true
        } else if !piloting
            && !chat_or_editor_open
            && !self.pause_menu_visible
            && !session.is_dead()
            && controls
                .binding(BindingAction::ToggleInventory)
                .matches_key(key)
        {
            self.hud_overlay.toggle_inventory();
            if !self.hud_overlay.show_inventory {
                session.inventory_close_cleanup();
            }
            true
        } else if !chat_or_editor_open
            && controls
                .binding(BindingAction::ToggleDebugOverlay)
                .matches_key(key)
        {
            self.debug_overlay_visible = !self.debug_overlay_visible;
            true
        } else if !chat_or_editor_open
            && controls
                .binding(BindingAction::ToggleFpsOverlay)
                .matches_key(key)
        {
            self.hud_overlay.toggle_fps_overlay();
            true
        } else if !chat_or_editor_open
            && controls
                .binding(BindingAction::ToggleMinimalHud)
                .matches_key(key)
        {
            self.hud_overlay.toggle_minimal_hud();
            true
        } else if !chat_or_editor_open
            && controls
                .binding(BindingAction::ToggleBuildTools)
                .matches_key(key)
        {
            self.hud_overlay.toggle_build_tools();
            true
        } else if !chat_or_editor_open
            && controls
                .binding(BindingAction::ToggleAchievements)
                .matches_key(key)
        {
            self.hud_overlay.toggle_achievements();
            true
        } else if !chat_or_editor_open
            && controls
                .binding(BindingAction::TogglePlayers)
                .matches_key(key)
        {
            self.hud_overlay.toggle_players();
            true
        } else {
            false
        };
        if handled && let Some(window) = &self.window {
            window.request_redraw();
        }
        handled
    }

    /// Hold the pointer inside the window while the player is looking around.
    ///
    /// Without this the OS cursor wanders off the window during mouse-look and
    /// can click straight through to whatever is behind the game.
    fn sync_cursor_grab(&mut self) {
        let want_grab = matches!(self.app.screen, AppScreen::InGame(_))
            && !self.pause_menu_visible
            && !self.in_game_inputs_locked();
        if want_grab == self.cursor_grabbed {
            return;
        }
        let Some(window) = &self.window else {
            return;
        };
        if want_grab {
            // Locked is the right mode and is what macOS supports; Confined is
            // the fallback on platforms that only offer that.
            if let Err(error) = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
            {
                tracing::warn!(%error, "cursor grab refused; the pointer will stay visible");
                return;
            }
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
        }
        window.set_cursor_visible(!want_grab);
        self.cursor_grabbed = want_grab;
        if !want_grab {
            self.clear_held_inputs();
        }
    }

    fn clear_held_inputs(&mut self) {
        self.held_movement = HeldMovement::default();
        self.remote_stride = RemoteStride::default();
        self.held_flight = HeldFlightInput::default();
        self.release_primary();
        self.jump_double_tap.reset();
    }

    const fn is_local_singleplayer_paused(&self) -> bool {
        self.pause_menu_visible
            && matches!(&self.app.screen, AppScreen::InGame(session) if !session.is_remote())
    }

    /// Integrate the player body and let gameplay follow it.
    #[allow(clippy::too_many_lines)]
    fn advance_player_body(&mut self, frame_seconds: f32) {
        // Read before taking the mutable borrow of the screen below.
        let inputs_locked = self.in_game_inputs_locked();
        if self.is_local_singleplayer_paused() {
            return;
        }
        let AppScreen::InGame(session) = &mut self.app.screen else {
            self.player_body = None;
            return;
        };
        session.advance_death_animation(frame_seconds);
        if apply_respawn(session, &mut self.camera, &mut self.player_body) {
            return;
        }
        if session.is_remote() {
            self.player_body = None;
            let intent = if inputs_locked
                || self.hud_overlay.show_build_tools
                || self.hud_overlay.show_achievements
                || session.chat().is_open()
                || session.input_focus() != InputFocus::PlayerMovement
            {
                MoveIntent::default()
            } else {
                self.held_movement.intent(0.0)
            };
            let previous = session.player_position();
            session.advance_remote_swim(intent, frame_seconds);
            if let Some(movement) = self.remote_stride.advance(intent, frame_seconds) {
                let direction = publish_remote(session, &mut self.camera).direction(movement);
                session.move_player(direction);
            }
            if previous != session.player_position() {
                publish_remote(session, &mut self.camera);
                self.render_bridge.sync_session(session);
            }
            return;
        }
        if session.input_focus() == InputFocus::FlightControl {
            let flight_input = if inputs_locked || session.chat().is_open() {
                FlightControlInput::default()
            } else {
                self.held_flight.take_control_input()
            };
            if let Some(attachment) =
                session.step_active_ships(&flight_input, f64::from(frame_seconds))
            {
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                let seat_voxel = WorldPos {
                    x: attachment.world_position.x.floor() as i64,
                    y: attachment.world_position.y.floor() as i64,
                    z: attachment.world_position.z.floor() as i64,
                };
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                let seat_offset = [
                    (attachment.world_position.x - seat_voxel.x as f64) as f32,
                    (attachment.world_position.y - seat_voxel.y as f64) as f32 + 0.65,
                    (attachment.world_position.z - seat_voxel.z as f64) as f32,
                ];
                let camera = self
                    .camera
                    .get_or_insert_with(|| CameraState::from_spawn(seat_voxel));
                camera.set_position(seat_voxel);
                camera.frame = glam::Quat::IDENTITY;
                camera.set_eye_offset(seat_offset[0], seat_offset[1], seat_offset[2]);
                self.player_body = Some(PlayerBody::spawn_at(seat_voxel));
            }
            return;
        }

        // Advance any unboarded live ships passively under gravity/aerodynamics.
        let _ = session.step_active_ships(&FlightControlInput::default(), f64::from(frame_seconds));

        let body = self
            .player_body
            .get_or_insert_with(|| local_body(session, session.player_position()));
        if session.game_mode() != GameMode::Creative && body.is_flying() {
            body.set_flying(false);
        }

        if let Some(death) = session.death_state() {
            let (voxel, eye) = body.eye();
            let t = (death.elapsed_seconds / 1.15).clamp(0.0, 1.0);
            let ease_out = 1.0 - (1.0 - t).powi(3);
            // Keep the collapse on the same radial as the standing eye.
            let collapsed = eye - body.local_up() * ((crate::player::EYE_HEIGHT - 0.32) * ease_out);
            let camera = self
                .camera
                .get_or_insert_with(|| CameraState::from_spawn(voxel));
            camera.set_position(voxel);
            camera.frame = body.frame();
            camera.set_eye_offset(collapsed.x, collapsed.y, collapsed.z);
            camera.pitch_radians = (frame_seconds * 0.42)
                .mul_add(1.0 - t, camera.pitch_radians)
                .clamp(-1.45, 0.55);
            camera.yaw_radians = (frame_seconds * 0.25).mul_add(1.0 - t, camera.yaw_radians);
            return;
        }

        let (yaw, pitch) = self.camera.map_or((0.0, 0.0), |camera| {
            (camera.yaw_radians, camera.pitch_radians)
        });
        let intent = if inputs_locked || session.chat().is_open() {
            MoveIntent {
                yaw,
                ..MoveIntent::default()
            }
        } else {
            self.held_movement.intent(yaw)
        };
        let gravity =
            GravityContext::from_planets(session.planets().iter(), body.world_position_dvec3());
        body.step_with_gravity_and_pitch(
            session.world().voxels(),
            session.materials(),
            intent,
            pitch,
            &gravity,
            frame_seconds,
        );
        publish_body(session, &mut self.camera, body);
        session.update_space_progression(body.world_position_dvec3());
    }

    /// Internal resolution for this frame.
    ///
    /// The player's render scale is the ceiling. With dynamic resolution on,
    /// the controller lowers the internal resolution when frames run long and
    /// hands it back when they do not — which is what lets a machine that
    /// cannot hold the target stay responsive instead of just running slow.
    fn update_render_scale(&mut self) {
        let ceiling = self.app.settings.render_scale;
        if !self.app.settings.dynamic_resolution {
            self.dynamic_resolution = None;
            if let Some(gpu) = &mut self.gpu {
                let _ = gpu.presenter.poll_gpu_frame_ms(&gpu.device, &gpu.queue);
                gpu.set_render_scale(ceiling);
            }
            return;
        }
        // Aim at the frame cap when there is one, otherwise at 60 Hz.
        let target_ms = self
            .frame_interval()
            .map_or(1000.0 / 60.0, |interval| interval.as_secs_f32() * 1000.0);
        let controller = match &mut self.dynamic_resolution {
            Some(controller) => {
                controller.retarget(target_ms, ceiling);
                controller
            }
            slot => {
                let initial = self.gpu.as_ref().map_or(ceiling, |gpu| {
                    let surface = &gpu.surface_config;
                    initial_render_scale(
                        surface.width,
                        surface.height,
                        ceiling,
                        gpu.presenter.upscaler_backend(),
                    )
                });
                slot.insert(DynamicResolutionController::with_initial_scale(
                    target_ms, ceiling, initial,
                ))
            }
        };
        if self.last_frame_seconds > 0.0 {
            let cpu_ms = self.last_frame_seconds * 1000.0;
            if let Some(gpu) = &mut self.gpu {
                let _ = gpu.update_drs(controller, cpu_ms);
            } else {
                controller.update_from_frame_time(cpu_ms);
            }
        } else if let Some(gpu) = &mut self.gpu {
            gpu.set_render_scale(controller.render_scale());
        }
    }

    /// Keep terrain generated around the player.
    ///
    /// Without this the world was whatever the loading screen produced and
    /// never changed: walk past its edge and there was nothing under you.
    fn stream_chunks_around_player(&mut self) {
        let render_distance = self.app.settings.render_distance;
        let AppScreen::InGame(session) = &mut self.app.screen else {
            self.chunk_streamer = None;
            return;
        };
        if session.is_remote() {
            self.chunk_streamer = None;
            return;
        }
        let (centre, _) = session.player_position().to_chunk_and_local();
        let streamer = match &mut self.chunk_streamer {
            Some(streamer) => streamer,
            slot => {
                let all_planets = session.all_planets();
                let world = session.world();
                slot.insert(ChunkStreamer::new_solar_system(
                    all_planets,
                    world.biomes().clone(),
                    world.vegetation().clone(),
                    world.pois().clone(),
                    render_distance.spawn_area(),
                ))
            }
        };
        streamer.set_area(render_distance.spawn_area());
        if streamer.update(session.world_mut(), centre) {
            // Newly resident or evicted chunks are dirty, so the incremental
            // sync picks up exactly what changed.
            self.render_bridge.sync_session(session);
        }
    }

    /// Advance the world on its own fixed clock.
    ///
    /// This used to tick exactly once per rendered frame, so the simulation ran
    /// at whatever rate the GPU happened to deliver: day length, crop growth,
    /// machine throughput and creature behaviour all sped up on a fast machine
    /// and crawled on a slow one. Ticks are now metered against wall time.
    fn advance_world_simulation(&mut self, now: Instant) {
        if !matches!(self.app.screen, AppScreen::InGame(_)) {
            self.world_tick_clock = None;
            self.world_tick_remainder = Duration::ZERO;
            return;
        }
        if self.is_local_singleplayer_paused() {
            self.world_tick_clock = None;
            return;
        }
        // Keep the sub-tick phase through pause/resume, but never repay
        // the part of a long stall beyond the catch-up interval.
        let last = self.world_tick_clock.replace(now).unwrap_or(now);
        let elapsed = self.world_tick_remainder
            + now
                .saturating_duration_since(last)
                .min(MAX_WORLD_TICK_CATCH_UP);
        if matches!(&self.app.screen, AppScreen::InGame(session) if session.is_remote()) {
            // No second local timeline: interpolate once between server poses
            // and hold at the endpoint until a new authoritative tick arrives.
            self.world_tick_remainder = elapsed.min(WORLD_TICK_INTERVAL);
            return;
        }
        let ticks = u32::try_from(elapsed.as_nanos() / WORLD_TICK_INTERVAL.as_nanos())
            .expect("world tick backlog is bounded by MAX_WORLD_TICK_CATCH_UP");
        self.world_tick_remainder = elapsed.checked_sub(WORLD_TICK_INTERVAL * ticks).unwrap();
        if ticks == 0 {
            return;
        }

        let AppScreen::InGame(session) = &mut self.app.screen else {
            unreachable!("screen checked above");
        };
        for _ in 0..ticks {
            session.tick_world();
        }
        apply_respawn(session, &mut self.camera, &mut self.player_body);
        session.discard_packets();
        // Unconditional: the world's dirty set decides whether there is any
        // work, and it catches voxel edits from agriculture, machines and
        // scripts that `tick_world`'s return value never reported.
        self.render_bridge.sync_session(session);
    }

    fn render_frame(&mut self, event_loop: &ActiveEventLoop) {
        let frame_started_at = self.advance_frame_clock();
        self.poll_gamepad(event_loop);

        self.poll_remote_session();
        self.poll_local_engine_host_upgrade();
        if self
            .engine_mode
            .as_ref()
            .is_some_and(|mode| matches!(mode, ServerMode::Host { .. }))
        {
            self.drain_local_engine_snapshots();
        }

        if matches!(
            self.app.screen,
            AppScreen::Loading(_) | AppScreen::RemoteLoading(_)
        ) {
            if let AppScreen::Loading(LoadingSession::Terrain(loading)) = &self.app.screen {
                self.weather.prepare_surface(
                    loading.active_planet(),
                    &self.app.biomes,
                    &self.app.vegetation,
                    &self.app.materials,
                    loading.observer(),
                );
            }
            self.app.advance_loading();
            self.sync_ingame_state();
            self.update_window_title();
        }

        self.push_session_toasts(frame_started_at);
        self.prune_toasts(frame_started_at);
        self.sync_chat_message_times(frame_started_at);
        // Simulate before drawing so the frame shows the state it just computed.
        let frame_seconds = self
            .last_frame_seconds
            .clamp(0.0, MAX_WORLD_TICK_CATCH_UP.as_secs_f32());
        self.sync_cursor_grab();
        self.advance_player_body(frame_seconds);
        self.advance_mining(frame_seconds);
        self.stream_chunks_around_player();
        self.advance_world_simulation(frame_started_at);
        if let Some(thumbnail_ctx) = self
            .egui
            .as_ref()
            .map(|egui_runtime| egui_runtime.ctx.clone())
        {
            self.sync_save_thumbnail_texture(&thumbnail_ctx);
        }

        let preset = self.prepare_compute_scene(event_loop);
        let Some(frame) = self
            .gpu
            .as_mut()
            .and_then(GpuContext::acquire_surface_frame)
        else {
            return;
        };
        let gpu = self.gpu.as_mut().expect("gpu checked above");
        let probe = gpu.render_compute_to_surface(&frame, preset);
        if let Some(session) = self.app.screen.scene_mut() {
            self.render_bridge.apply_probe(session, probe);
        }
        if let AppScreen::Loading(loading) = &mut self.app.screen
            && let Some(ready) = loading.submitted_view(
                gpu.presenter.render_extent(),
                (frame.texture.width(), frame.texture.height()),
                self.dynamic_resolution
                    .map_or(1.0, DynamicResolutionController::sampling_budget_scale),
            )
        {
            gpu.queue.on_submitted_work_done(ready);
        }

        let pause_action = self.render_egui_overlay(&frame.texture, frame_started_at);
        frame.present();
        self.apply_pause_menu_action(event_loop, pause_action);
        if self.app.take_reference_screenshot_requested() {
            self.capture_and_notify_reference_screenshot();
        }
        self.update_window_title();
    }

    fn advance_frame_clock(&mut self) -> Instant {
        let frame_started_at = Instant::now();
        if let Some(last_frame_started_at) = self.last_frame_started_at {
            let frame_time = frame_started_at
                .duration_since(last_frame_started_at)
                .as_secs_f32();
            self.last_frame_seconds = frame_time;
            if frame_time > 0.0 {
                let instantaneous_fps = 1.0 / frame_time;
                self.smoothed_fps = if self.smoothed_fps == 0.0 {
                    instantaneous_fps
                } else {
                    self.smoothed_fps.mul_add(0.9, instantaneous_fps * 0.1)
                };
            }
        }
        self.last_frame_started_at = Some(frame_started_at);
        self.frame_index = self.frame_index.wrapping_add(1);
        if !self.is_local_singleplayer_paused() && self.last_frame_seconds > 0.0 {
            self.render_time_s += self.last_frame_seconds.clamp(1.0 / 240.0, 0.1);
        }
        frame_started_at
    }

    fn prepare_compute_scene(&mut self, event_loop: &ActiveEventLoop) -> u32 {
        let preset = match &mut self.app.screen {
            AppScreen::StartMenu(_) => 3,
            AppScreen::Loading(LoadingSession::View { .. }) => 1,
            AppScreen::Loading(LoadingSession::Terrain(_)) | AppScreen::RemoteLoading(_) => 4,
            AppScreen::InGame(_)
                if self.render_bridge.uploaded_chunk_count() > 0
                    && self.render_bridge.uploaded_word_count() > 0 =>
            {
                1
            }
            AppScreen::InGame(_) => 0,
            AppScreen::Settings(_) => 5,
            AppScreen::Exiting => {
                event_loop.exit();
                0
            }
        };

        self.update_render_scale();
        let paused = self.is_local_singleplayer_paused();
        let Some(gpu) = &mut self.gpu else {
            return preset;
        };
        gpu.set_vsync_enabled(self.app.settings.vsync_enabled)
            .expect("reconfigure present mode from app settings");
        gpu.set_quality(self.app.settings.graphics_quality.tier());
        gpu.presenter.set_hdr_output(self.app.settings.hdr_enabled);
        gpu.presenter.set_frame_index(self.frame_index);
        let frame_dt = if paused {
            0.0
        } else if self.last_frame_seconds > 0.0 {
            self.last_frame_seconds.clamp(1.0 / 240.0, 0.1)
        } else {
            1.0 / 60.0
        };
        gpu.presenter.set_delta_time_s(frame_dt);
        gpu.presenter.set_time_s(self.render_time_s);
        if let AppScreen::InGame(session) = &self.app.screen
            && session.is_remote()
        {
            publish_remote(session, &mut self.camera);
        }
        if let Some(camera) = self.camera {
            apply_camera(&mut gpu.presenter, camera)
                .expect("camera coordinates exceed the GPU address space");
        }
        gpu.presenter
            .set_camera_fov_degrees(self.app.settings.gameplay.camera_fov_degrees);
        if let Some(session) = self.app.screen.scene_mut() {
            self.weather
                .sync(session, &gpu.device, &gpu.queue, &mut gpu.presenter);
            let (origin, offset) = self.camera.map_or(([0; 3], [0.5, 1.62, 0.5]), |c| {
                ([c.position.x, c.position.y, c.position.z], c.eye_offset)
            });
            let impostors =
                Self::build_planet_impostors(self.chunk_streamer.as_ref(), session, origin, offset);
            gpu.presenter
                .upload_planet_impostors(&gpu.device, &gpu.queue, &impostors);
            let target_voxel = if !paused && session.script_editor().is_none() {
                session.target().map(|target| {
                    [
                        i32::try_from(target.hit.x).expect("target voxel x overflowed i32"),
                        i32::try_from(target.hit.y).expect("target voxel y overflowed i32"),
                        i32::try_from(target.hit.z).expect("target voxel z overflowed i32"),
                    ]
                })
            } else {
                None
            };
            gpu.presenter.set_target_voxel(target_voxel);
        } else {
            gpu.presenter
                .upload_planet_impostors(&gpu.device, &gpu.queue, &[]);
            gpu.presenter.set_target_voxel(None);
        }
        self.sync_creatures_and_scene_arena(frame_dt);
        preset
    }

    fn build_planet_impostors(
        chunk_streamer: Option<&ChunkStreamer>,
        session: &crate::ingame::InGameSession,
        cam_origin: [i64; 3],
        cam_offset: [f32; 3],
    ) -> Vec<PlanetImpostorGpu> {
        let mut impostors = Vec::new();
        for planet in session.planets().iter() {
            impostors.extend(crate::world_time::satellite_impostors(
                planet,
                session.materials(),
                session.world_tick(),
                cam_origin,
                cam_offset,
            ));
        }
        if let Some(streamer) = chunk_streamer {
            #[allow(clippy::cast_precision_loss)]
            let viewer_pos = DVec3::new(
                cam_origin[0] as f64 + f64::from(cam_offset[0]),
                cam_origin[1] as f64 + f64::from(cam_offset[1]),
                cam_origin[2] as f64 + f64::from(cam_offset[2]),
            );
            for imp in streamer.distant_planet_impostors(viewer_pos) {
                #[allow(clippy::cast_possible_truncation)]
                let desc = PlanetImpostorDesc {
                    center_m: [
                        imp.center_world.x.round() as i64,
                        imp.center_world.y.round() as i64,
                        imp.center_world.z.round() as i64,
                    ],
                    radius_m: imp.radius_m as f32,
                    albedo: imp.surface_color,
                    atmosphere_height_m: if imp.has_atmosphere {
                        (imp.atmosphere_radius_m - imp.radius_m).max(0.0) as f32
                    } else {
                        0.0
                    },
                    atmosphere_tint: imp.atmosphere_color,
                    atmosphere_intensity: if imp.has_atmosphere { 1.0 } else { 0.0 },
                };
                impostors.push(PlanetImpostorGpu::from_desc(&desc, cam_origin, cam_offset));
            }
        }
        impostors
    }

    fn advance_mining(&mut self, frame_seconds: f32) {
        if self.is_local_singleplayer_paused() {
            return;
        }
        let inputs_locked = self.interface_owns_input();
        let AppScreen::InGame(session) = &mut self.app.screen else {
            self.primary_held = false;
            return;
        };
        if session.is_remote() {
            return;
        }
        if self.primary_held
            && !inputs_locked
            && session.input_focus() == InputFocus::PlayerMovement
            && session.game_mode() == GameMode::Survival
        {
            if matches!(
                session.step_mining_target(frame_seconds),
                MineOutcome::Harvested { .. }
            ) {
                self.render_bridge.sync_session(session);
            }
        } else if self.primary_held {
            self.primary_held = false;
            session.reset_mining();
        }
    }

    fn sync_creatures_and_scene_arena(&mut self, frame_dt: f32) {
        let Some(gpu) = &mut self.gpu else {
            return;
        };
        if let Some(session) = self.app.screen.scene_mut() {
            for burst in session.take_break_effects() {
                gpu.presenter.queue_particle_emitter(burst);
            }
            // Stage all instances before the presenter builds the camera-relative
            // BVH once for the view, including its interaction probe.
            self.render_bridge
                .sync_creatures(&mut gpu.presenter, frame_dt);
            self.render_bridge.sync_falling_blocks(
                &mut gpu.presenter,
                session.falling_blocks(),
                self.world_tick_remainder
                    .div_duration_f64(WORLD_TICK_INTERVAL),
            );
            let ship_bodies = session.live_ship_bodies();
            self.ship_render_bridge
                .sync_ships_to_sink(&mut gpu.presenter, &ship_bodies);
        } else {
            self.render_bridge.clear_creatures(&mut gpu.presenter);
            self.render_bridge.clear_falling_blocks(&mut gpu.presenter);
            self.ship_render_bridge.clear_from_sink(&mut gpu.presenter);
        }
        // The scene buffer is megabytes; re-sending it every frame was pure
        // bus traffic. The bridge stamps a generation on each change and
        // streams only dirty chunk ranges into the persistent GPU scene arena.
        // Build the same arena under the loading screen so entering the
        // world only has to upload the final batch and the actor masks.
        if !matches!(
            self.app.screen,
            AppScreen::Loading(_) | AppScreen::InGame(_)
        ) {
            self.clear_presenter_scene();
        } else if self.uploaded_scene_generation != Some(self.render_bridge.generation()) {
            let _ =
                self.render_bridge
                    .flush_to_presenter(&mut gpu.presenter, &gpu.device, &gpu.queue);
            self.uploaded_scene_generation = Some(self.render_bridge.generation());
        }
    }

    fn planet_atmosphere_config(planet: &cosmos_planet::PlanetDef) -> PlanetAtmosphereConfig {
        let composition = if planet.has_atmosphere {
            match planet.planet_kind {
                cosmos_planet::PlanetKind::Starter | cosmos_planet::PlanetKind::GasGiant => {
                    AtmosphereComposition::EarthLike
                }
                cosmos_planet::PlanetKind::Desert => AtmosphereComposition::Desert,
                cosmos_planet::PlanetKind::Frozen => AtmosphereComposition::Frozen,
                cosmos_planet::PlanetKind::Volcanic => AtmosphereComposition::Volcanic,
                cosmos_planet::PlanetKind::Radiation => AtmosphereComposition::Radiation,
                cosmos_planet::PlanetKind::AsteroidBelt => AtmosphereComposition::Airless,
            }
        } else {
            AtmosphereComposition::Airless
        };
        #[allow(
            clippy::cast_precision_loss,
            reason = "planet radius and atmosphere height fit within f32 visual precision"
        )]
        let mut config = PlanetAtmosphereConfig::from_planet_params(
            [planet.center.x, planet.center.y, planet.center.z],
            planet.radius as f32,
            planet.has_atmosphere,
            planet.atmosphere_height as f32,
            planet.surface_pressure_pa,
            composition,
        );
        config.spin_axis = DVec3::from_array(planet.spin_axis()).as_vec3().to_array();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "GPU particle integration uses f32 m/s²"
        )]
        let gravity = planet.surface_gravity_m_s2() as f32;
        config.surface_gravity_m_s2 = gravity;
        config
    }

    fn render_egui_overlay(
        &mut self,
        surface_texture: &wgpu::Texture,
        frame_started_at: Instant,
    ) -> PauseMenuAction {
        let mut pause_action = PauseMenuAction::None;
        let (Some(gpu), Some(window), Some(egui_runtime)) =
            (&self.gpu, &self.window, &mut self.egui)
        else {
            return pause_action;
        };

        let raw_input = egui_runtime.state.take_egui_input(window);
        let visible_toasts = egui_runtime
            .toasts
            .iter()
            .map(|toast| VisibleToast {
                toast: toast.toast.clone(),
                alpha: toast_alpha(frame_started_at.duration_since(toast.created_at)),
            })
            .collect::<Vec<_>>();
        let chat_message_ages = egui_runtime
            .chat_message_times
            .iter()
            .map(|created_at| frame_started_at.duration_since(*created_at))
            .collect::<Vec<_>>();
        let full_output = {
            let app = &mut self.app;
            let hud_overlay = &mut self.hud_overlay;
            let camera = self.camera;
            let pause_menu_visible = self.pause_menu_visible;
            let frame_index = self.frame_index;
            let debug_overlay_visible = self.debug_overlay_visible;
            let smoothed_fps = self.smoothed_fps;
            let save_thumbnail = self
                .save_thumbnail
                .as_ref()
                .map(|thumbnail| thumbnail.texture.clone());
            let pause_action_slot = &mut pause_action;
            egui_runtime.ctx.run(raw_input, |ctx| {
                let outcome = draw_screen_ui(
                    ctx,
                    app,
                    camera,
                    debug_overlay_visible,
                    hud_overlay,
                    pause_menu_visible,
                    smoothed_fps,
                    &visible_toasts,
                    &chat_message_ages,
                    frame_index,
                    save_thumbnail.as_ref(),
                );
                *pause_action_slot = outcome.pause_action;
            })
        };
        let clipped_primitives = egui_runtime
            .ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, image_delta) in &full_output.textures_delta.set {
            egui_runtime
                .renderer
                .update_texture(&gpu.device, &gpu.queue, *id, image_delta);
        }
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [gpu.surface_config.width, gpu.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        submit_egui_primitives(
            &gpu.device,
            &gpu.queue,
            &mut egui_runtime.renderer,
            surface_texture,
            &clipped_primitives,
            &screen_descriptor,
        );
        for id in &full_output.textures_delta.free {
            egui_runtime.renderer.free_texture(id);
        }
        egui_runtime
            .state
            .handle_platform_output(window, full_output.platform_output);
        pause_action
    }
}

const fn apply_start_menu_action(menu: &mut crate::menu::StartMenuState, action: InputAction) {
    match action {
        InputAction::MenuNext => menu.move_next(),
        InputAction::MenuPrev => menu.move_prev(),
        InputAction::MenuModeNext => menu.cycle_mode_next(),
        InputAction::MenuModePrev => menu.cycle_mode_prev(),
        _ => {}
    }
}

fn resolve_in_game_key_action_with_controls(
    controls: &InputBindings,
    chat_open: bool,
    modal_open: bool,
    piloting: bool,
    key: &Key,
) -> InputAction {
    if matches!(key, Key::Named(NamedKey::Escape)) && chat_open {
        return InputAction::Activate;
    }
    if controls.binding(BindingAction::PauseMenu).matches_key(key) {
        return InputAction::TogglePauseMenu;
    }
    if chat_open || modal_open || piloting {
        return InputAction::None;
    }
    if controls
        .binding(BindingAction::PrimaryAction)
        .matches_key(key)
    {
        return InputAction::BreakTarget;
    }
    if controls
        .binding(BindingAction::SecondaryAction)
        .matches_key(key)
    {
        return InputAction::InteractTarget;
    }
    if controls.binding(BindingAction::OpenChat).matches_key(key) {
        return InputAction::OpenChat;
    }
    if controls
        .binding(BindingAction::ToggleScriptEditor)
        .matches_key(key)
    {
        return InputAction::ToggleScriptEditor;
    }
    if let Key::Character(text) = key
        && text.len() == 1
        && let Some(slot) = text
            .as_bytes()
            .first()
            .and_then(|byte| byte.checked_sub(b'1'))
            .filter(|&slot| slot < 9)
    {
        return InputAction::SelectQuickbar(usize::from(slot));
    }
    InputAction::None
}

fn submit_egui_primitives(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    surface_texture: &wgpu::Texture,
    clipped_primitives: &[egui::ClippedPrimitive],
    screen_descriptor: &ScreenDescriptor,
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("egui encoder"),
    });
    let extra = renderer.update_buffers(
        device,
        queue,
        &mut encoder,
        clipped_primitives,
        screen_descriptor,
    );
    {
        let view = surface_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut render_pass = encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            })
            .forget_lifetime();
        renderer.render(&mut render_pass, clipped_primitives, screen_descriptor);
    }
    queue.submit(extra.into_iter().chain(std::iter::once(encoder.finish())));
}
impl ApplicationHandler for ClientRuntime {
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        let DeviceEvent::MouseMotion { delta } = event else {
            return;
        };
        if self.in_game_inputs_locked() {
            return;
        }
        let (Some(camera), AppScreen::InGame(session)) = (&mut self.camera, &mut self.app.screen)
        else {
            return;
        };
        if session.chat().is_open() {
            return;
        }
        camera.turn_with_profile(
            delta.0,
            delta.1,
            self.app.settings.look.mouse_sensitivity,
            self.app.settings.look.invert_y,
        );
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        // Preserve persisted language from settings.toml across restarts.
        let attrs = WindowAttributes::default()
            .with_title(self.app.localizer.get("menu.title").to_owned())
            .with_inner_size(winit::dpi::LogicalSize::new(
                DEFAULT_WINDOW_WIDTH,
                DEFAULT_WINDOW_HEIGHT,
            ));
        let window = event_loop
            .create_window(attrs)
            .expect("failed to create window");
        let window_id = window.id();

        let mut gpu = self
            .runtime
            .block_on(GpuContext::new(window))
            .expect("failed to initialize gpu context");

        // Geometry and its per-session palette share the same liquid layer indices.
        gpu.presenter.upload_material_palette(
            &gpu.device,
            &gpu.queue,
            self.render_bridge.material_palette(),
        );

        let egui_ctx = egui::Context::default();
        configure_egui_fonts(&egui_ctx);
        crate::ui::visuals::apply_game_theme(&egui_ctx);
        #[allow(clippy::cast_possible_truncation)]
        let scale_factor = Some(gpu.surface_window.scale_factor() as f32);
        let egui_state = EguiState::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            gpu.surface_window.as_ref(),
            scale_factor,
            gpu.surface_window.theme(),
            None,
        );
        let egui_renderer = Renderer::new(
            &gpu.device,
            gpu.surface_config.format,
            RendererOptions::default(),
        );

        let window = gpu.surface_window.clone();
        self.window_id = Some(window_id);
        self.gpu = Some(gpu);
        self.egui = Some(EguiRuntime {
            ctx: egui_ctx,
            state: egui_state,
            renderer: egui_renderer,
            toasts: Vec::new(),
            chat_message_times: Vec::new(),
        });
        self.window = Some(window);
        self.update_window_title();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if Some(window_id) != self.window_id {
            return;
        }

        // While the cursor is locked for mouse-look the game owns the pointer.
        //
        // A locked cursor stops moving, so egui goes on reporting a hover over
        // whatever HUD panel happened to be under it and claims every click as
        // consumed — which is why breaking and placing blocks did nothing. Its
        // hover state must not be updated from a pointer that is not really
        // there, so those events are withheld from it entirely rather than
        // just having their verdict ignored. This keys off the game's own
        // state rather than whether the platform honoured the grab request,
        // so a refused grab degrades to a visible cursor rather than to
        // unusable controls.
        let pointer_event = matches!(
            event,
            WindowEvent::MouseInput { .. }
                | WindowEvent::CursorMoved { .. }
                | WindowEvent::MouseWheel { .. }
                | WindowEvent::CursorLeft { .. }
                | WindowEvent::CursorEntered { .. }
        );
        let egui_response = if !self.interface_state().egui_should_see(pointer_event) {
            false
        } else if let (Some(window), Some(egui_runtime)) = (&self.window, &mut self.egui) {
            let response = egui_runtime.state.on_window_event(window, &event);
            // A capped frame is already scheduled. Input repeats must not
            // interleave extra frames with it.
            if response.repaint && self.next_redraw_at.is_none() {
                window.request_redraw();
            }
            response.consumed
        } else {
            false
        };

        match event {
            WindowEvent::CloseRequested => {
                let thumbnail = self.capture_save_thumbnail();
                self.app.prepare_exit_with_thumbnail(thumbnail.as_deref());
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                    if !matches!(self.app.screen, AppScreen::InGame(_)) {
                        self.dynamic_resolution = None;
                        if let AppScreen::Loading(loading) = &mut self.app.screen {
                            loading.reset_view();
                        }
                    }
                }
            }
            WindowEvent::Focused(false) => {
                // Keys released while the window is not focused never arrive,
                // so the player would keep walking after alt-tabbing back.
                self.clear_held_inputs();
            }
            WindowEvent::MouseWheel { delta, .. } if !egui_response => {
                self.handle_mouse_wheel(delta);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                self.handle_key_event(event_loop, &event, egui_response);
            }
            WindowEvent::MouseInput { state, button, .. } => match state {
                ElementState::Pressed => {
                    self.hud_overlay.gamepad_prompts = false;
                    self.handle_mouse_press(button, egui_response);
                }
                ElementState::Released => {
                    if self
                        .app
                        .settings
                        .controls
                        .binding(BindingAction::PrimaryAction)
                        .matches_mouse(button)
                    {
                        self.release_primary();
                    }
                }
            },
            WindowEvent::RedrawRequested => {
                self.render_frame(event_loop);
                self.schedule_next_redraw(event_loop);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        let Some(next_redraw_at) = self.next_redraw_at else {
            return;
        };
        if Instant::now() < next_redraw_at {
            return;
        }
        // Retain the intended start until the redraw is delivered. Scheduling
        // the following frame from the actual wake-up would accumulate jitter.
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

impl ClientRuntime {
    fn handle_mouse_wheel(&mut self, delta: MouseScrollDelta) {
        if self.in_game_inputs_locked() {
            return;
        }
        if let AppScreen::InGame(session) = &mut self.app.screen {
            if session.chat().is_open() {
                return;
            }
            let direction = match delta {
                MouseScrollDelta::LineDelta(_, y) if y > 0.0 => -1,
                MouseScrollDelta::LineDelta(_, y) if y < 0.0 => 1,
                MouseScrollDelta::PixelDelta(delta) if delta.y > 0.0 => -1,
                MouseScrollDelta::PixelDelta(delta) if delta.y < 0.0 => 1,
                _ => 0,
            };
            if direction != 0 {
                session.cycle_slot(direction);
            }
        }
    }

    fn handle_mouse_press(&mut self, button: winit::event::MouseButton, egui_response: bool) {
        if let AppScreen::Settings(state) = &mut self.app.screen
            && let Some(PendingBinding::Keyboard(action)) = state.awaiting_binding
        {
            if let Some(binding) = InputBinding::from_mouse_button(button) {
                self.app.rebind_control(action, binding);
                if let AppScreen::Settings(settings_state) = &mut self.app.screen {
                    settings_state.awaiting_binding = None;
                }
            }
            return;
        }
        if egui_response || self.in_game_inputs_locked() {
            return;
        }
        let primary = self
            .app
            .settings
            .controls
            .binding(BindingAction::PrimaryAction)
            .matches_mouse(button);
        let secondary = self
            .app
            .settings
            .controls
            .binding(BindingAction::SecondaryAction)
            .matches_mouse(button);
        if primary {
            self.press_primary();
        } else if secondary {
            self.press_secondary();
        }
    }

    fn press_primary(&mut self) {
        if self.interface_owns_input() {
            return;
        }
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        if session.input_focus() != InputFocus::PlayerMovement {
            return;
        }
        if !session.is_remote() && session.game_mode() == GameMode::Survival {
            // Accumulate time once in the frame loop. A press may arrive
            // before the first frame's asynchronous probe is available.
            self.primary_held = true;
        } else if session.break_target() {
            self.render_bridge.sync_session(session);
        }
    }

    const fn release_primary(&mut self) {
        self.primary_held = false;
        if let AppScreen::InGame(session) = &mut self.app.screen {
            session.reset_mining();
        }
    }

    fn press_secondary(&mut self) {
        if !self.interface_owns_input()
            && let AppScreen::InGame(session) = &mut self.app.screen
            && session.input_focus() == InputFocus::PlayerMovement
            && session.interact_target()
        {
            self.render_bridge.sync_session(session);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DOUBLE_TAP_FLIGHT_WINDOW, DoubleTapDetector, HeldFlightInput, HeldMovement, InputAction,
        InterfaceState, MovementSlot, fps_cap_interval, movement_slot,
        resolve_in_game_key_action_with_controls,
    };
    use crate::settings::InputBindings;
    use std::time::Instant;
    use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};

    #[test]
    fn initial_trace_budget_tracks_surface_pixels_and_respects_the_ceiling() {
        use super::{RenderScale, initial_render_scale};
        use cosmos_render::UpscalerBackend::{ComputeTAAU, MetalFx};
        let full = RenderScale::full();
        let half = RenderScale::new(RenderScale::MIN);
        let three_quarters = RenderScale::new(0.75);
        assert_eq!(initial_render_scale(1280, 720, full, ComputeTAAU), full);
        assert_eq!(
            initial_render_scale(1280, 720, full, MetalFx),
            three_quarters
        );
        assert_eq!(initial_render_scale(1280, 720, half, MetalFx), half);
        assert_eq!(initial_render_scale(1920, 1080, full, MetalFx), half);
        for backend in [ComputeTAAU, MetalFx] {
            assert_eq!(initial_render_scale(2560, 1440, full, backend), half);
            assert_eq!(initial_render_scale(3840, 2160, full, backend), half);
        }
    }

    fn load_terrain(
        mut app: crate::app::CosmosApp,
        area: cosmos_planet::SpawnArea,
        resume: Option<crate::save::ResumeSnapshot>,
    ) -> super::ClientRuntime {
        use crate::app::{AppScreen, LoadingSession};
        use std::time::Duration;

        let start = app.planets.get_by_name("start").unwrap().clone();
        let observer = resume
            .as_ref()
            .map_or(start.spawn_point, |save| Some(save.player.position));
        app.screen = AppScreen::Loading(LoadingSession::new(
            &app.planets,
            &app.biomes,
            &app.vegetation,
            &app.pois,
            &app.creatures,
            &app.behaviors,
            start,
            crate::game_mode::GameMode::Survival,
            area,
            resume,
        ));
        let mut client = super::ClientRuntime::new(app);
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut completed = 0;
        loop {
            client.app.advance_loading();
            client.sync_ingame_state();
            let AppScreen::Loading(loading) = &mut client.app.screen else {
                return client;
            };
            let n = loading.state().completed_steps();
            let LoadingSession::Terrain(loading) = loading else {
                assert!(client.camera.is_some());
                assert_eq!(n, client.render_bridge.uploaded_chunk_count());
                // At half resolution it takes four frames to accumulate
                // one input sample per output pixel.
                let submit =
                    |load: &mut LoadingSession| load.submitted_view((1280, 720), (2560, 1440), 1.0);
                for _ in 0..3 {
                    assert!(submit(loading).is_none());
                }
                let stale = submit(loading).unwrap();
                loading.reset_view();
                stale();
                for _ in 0..3 {
                    assert!(submit(loading).is_none());
                }
                let ready = submit(loading).unwrap();
                assert!(submit(loading).is_none());
                client.app.advance_loading();
                assert!(matches!(client.app.screen, AppScreen::Loading(_)));
                client.advance_world_simulation(Instant::now());
                assert!(client.world_tick_clock.is_none());
                ready();
                continue;
            };
            assert_eq!(loading.observer(), observer);
            assert_eq!(n, loading.world.len());
            assert_eq!(n, client.render_bridge.uploaded_chunk_count());
            assert!((completed..=completed + rayon::current_num_threads()).contains(&n));
            assert!(client.camera.is_none());
            assert!(Instant::now() < deadline, "spawn stalled at {n} chunks");
            if n == completed {
                std::thread::sleep(Duration::from_millis(1));
            }
            completed = n;
        }
    }

    #[test]
    fn streamed_spawn_matches_a_fresh_world_and_masks_creature_markers() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use cosmos_render::SceneView;

        let tmp = tempfile::tempdir().unwrap();
        let app = test_app(tmp.path());
        let expected = test_session(&app);
        let mut client = load_terrain(app, cosmos_planet::SpawnArea::new(1, 1), None);
        let AppScreen::InGame(session) = &client.app.screen else {
            panic!("new game did not start");
        };
        assert_eq!(session.player_position(), expected.player_position());
        assert_eq!(session.world().len(), expected.world().len());
        assert_eq!(
            session.world().len(),
            client.render_bridge.uploaded_chunk_count()
        );
        for (coord, chunk) in expected.world().voxels().iter_chunks() {
            let loaded = session.world().voxels().get_chunk(*coord).unwrap();
            assert_eq!(loaded.material[..], chunk.material[..], "{coord:?}");
        }
        let scene = SceneView::new(client.render_bridge.payload_words());
        let actors = session.creature_render_snapshots();
        assert_ne!(actors, [] as [cosmos::ingame::CreatureRenderSnapshot; 0]);
        for actor in actors.iter().filter(|actor| actor.cover_albedo.is_none()) {
            let p = actor.position;
            let marker = session.world().voxels().get_voxel(p).material;
            assert_ne!(scene.sample([p.x, p.y, p.z]).material, marker);
        }
        let generation = client.render_bridge.generation();
        client.sync_ingame_state();
        assert_eq!(client.render_bridge.generation(), generation);
    }

    #[test]
    fn resumed_scene_retains_liquid_and_light_across_the_spawn_boundary() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use crate::save::{load_singleplayer_snapshot, save_singleplayer_session};
        use cosmos_core::coord::{ChunkCoord, LocalPos};
        use cosmos_core::voxel::Voxel;
        use cosmos_planet::SpawnArea;
        use cosmos_render::SceneView;

        let tmp = tempfile::tempdir().unwrap();
        let app = test_app(tmp.path());
        let mut original = test_session(&app);
        let (center, _) = original.player_position().to_chunk_and_local();
        let outside = ChunkCoord {
            x: center.x + 1,
            ..center
        };
        let local = LocalPos::new(9, 13, 4);
        let pool = center.to_world_pos(local);
        let fire = outside.to_world_pos(local);
        let water = app.materials.id_of("water").unwrap();
        let campfire = app.materials.id_of("campfire").unwrap();
        let partial = Voxel::VACUUM.with_fluid(water, 99);
        original.world_mut().set_voxel_lazy(pool, partial);
        original
            .world_mut()
            .set_voxel_lazy(fire, Voxel::solid(campfire));
        original.teleport_player_to(outside.to_world_pos(LocalPos::new(12, 20, 9)));
        original.set_world_tick(420);
        save_singleplayer_session(tmp.path(), &original, std::time::Duration::ZERO).unwrap();
        let mut snapshot = load_singleplayer_snapshot(tmp.path()).unwrap().unwrap();
        let count = snapshot.chunks.len();
        let client = load_terrain(app, SpawnArea::new(0, 0), Some(snapshot.clone()));
        let AppScreen::InGame(session) = &client.app.screen else {
            panic!("save did not load");
        };
        assert_eq!(session.world_tick(), original.world_tick());
        assert_eq!(session.player_position(), original.player_position());
        assert_eq!(session.world().len(), count);
        assert_eq!(client.render_bridge.uploaded_chunk_count(), count);
        let voxels = session.world().voxels();
        assert_eq!(voxels.get_voxel(pool), partial);
        assert!(voxels.is_storage_dirty(center));
        assert!(voxels.is_storage_dirty(outside));
        let scene = SceneView::new(client.render_bridge.payload_words());
        assert_eq!(scene.sample([fire.x, fire.y, fire.z]).material, campfire);
        let id = scene.sample([pool.x, pool.y, pool.z]).material;
        let layer = client.render_bridge.material_palette()[usize::from(id)].subsurface_color_pad;
        let fill = cosmos_core::voxel::decode_liquid_fraction(partial.fluid_level);
        assert_eq!(layer[0], f32::from(water));
        assert!((fill + f64::from(layer[3])).abs() < f64::from(f32::EPSILON));

        // A bad record outside spawn must abort the load, even after other
        // chunks have already been prepared for the presenter.
        snapshot
            .chunks
            .iter_mut()
            .find(|r| r.coord == outside)
            .unwrap()
            .compressed_chunk
            .clear();
        let failed = load_terrain(test_app(tmp.path()), SpawnArea::new(0, 0), Some(snapshot));
        assert!(matches!(failed.app.screen, AppScreen::StartMenu(_)));
        assert_eq!(failed.render_bridge.uploaded_chunk_count(), 0);
        assert!(failed.camera.is_none());
        assert_eq!(
            load_singleplayer_snapshot(tmp.path())
                .unwrap()
                .unwrap()
                .chunks
                .len(),
            count
        );
    }

    #[test]
    fn an_overdue_frame_does_not_leave_a_backlog_on_the_following_walk_frames() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let session = test_session(&app);
        let start = session.world_tick();
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        let now = Instant::now();
        client.advance_world_simulation(now);
        let half = super::WORLD_TICK_INTERVAL / 2;
        client.advance_world_simulation(now + half);
        let late = now + half + 4 * super::MAX_WORLD_TICK_CATCH_UP;
        client.advance_world_simulation(late);
        let tick = |client: &super::ClientRuntime| {
            let AppScreen::InGame(session) = &client.app.screen else {
                panic!()
            };
            session.world_tick()
        };
        let cap = super::MAX_WORLD_TICK_CATCH_UP.as_nanos() / super::WORLD_TICK_INTERVAL.as_nanos();
        let caught_up = start + u64::try_from(cap).unwrap();
        assert_eq!(tick(&client), caught_up);
        assert_eq!(client.world_tick_remainder, half);
        client.advance_world_simulation(late + half / 2);
        assert_eq!(tick(&client), caught_up);
        client.pause_menu_visible = true;
        client.advance_world_simulation(late + half);
        let resume = late + super::MAX_WORLD_TICK_CATCH_UP;
        client.pause_menu_visible = false;
        client.advance_world_simulation(resume);
        assert_eq!(tick(&client), caught_up);
        client.advance_world_simulation(resume + half / 2);
        assert_eq!(tick(&client), caught_up + 1);
        assert_eq!(client.world_tick_remainder, std::time::Duration::ZERO);
    }

    #[test]
    fn walking_and_jumping_publish_one_eye_across_world_ticks() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use glam::Vec3;

        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let session = test_session(&app);
        let spawn = session.player_position();
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        client.sync_ingame_state();
        let mut clock = Instant::now();
        let mut last: Option<(glam::DVec3, super::PlayerBody)> = None;
        let mut jumped = false;
        let mut landed = false;
        let mut crossed = false;
        for frame in 0..150 {
            let dt = [1.0 / 120.0, 1.0 / 40.0][frame % 2];
            client.held_movement.forward = frame >= 10;
            client.held_movement.jump = frame >= 20;
            // Strafe past the trunk beyond the spawn clearing during ascent.
            // Keep forward and jump held through the seam and the landing.
            client.held_movement.left = (28..=56).contains(&frame);
            client.advance_player_body(dt);
            clock += Duration::from_secs_f32(dt);
            client.advance_world_simulation(clock);
            let body = client.player_body.unwrap();
            let camera = client.camera.unwrap();
            let (voxel, offset) = body.eye();
            let AppScreen::InGame(session) = &client.app.screen else {
                panic!()
            };
            assert_eq!(voxel, session.player_position());
            assert_eq!(camera.position, voxel);
            assert_eq!(camera.frame, body.frame());
            assert!((camera.frame * Vec3::Y - body.local_up()).length() < 1e-5);
            assert!(Vec3::from_array(camera.eye_offset).abs_diff_eq(offset, f32::EPSILON));
            assert!(session.eye_offset().abs_diff_eq(offset, f32::EPSILON));
            crossed |= voxel.to_chunk_and_local().0 != spawn.to_chunk_and_local().0;
            jumped |= frame >= 20 && body.velocity().dot(body.local_up()) > 4.0;
            landed |= jumped && body.is_on_ground();
            let eye = cosmos_engine::player_sim::relative_position_m(voxel, offset, spawn);
            if let Some((prev, before)) = last {
                let t = f64::from(dt);
                let delta = eye - prev;
                if before.is_on_ground() {
                    // Walking, steps and takeoff stay within the original stride bound.
                    assert!(
                        delta.length() < 10.0 * t,
                        "frame {frame}: {prev:?} -> {eye:?}"
                    );
                } else {
                    // A lower landing can make the fall faster than the launch.
                    // Check the arc in the local gravity frame to within a
                    // millimetre, including the change in eye orientation.
                    let up = before.local_up().as_dvec3();
                    let start = before.world_position_dvec3();
                    let gravity =
                        super::GravityContext::from_planets(session.planets().iter(), start);
                    let v = before.velocity().as_dvec3();
                    let expected = (v + gravity.acceleration_at(start) * (0.5 * t)).dot(up) * t;
                    let rise = delta.dot(up);
                    let tolerance = 0.001;
                    if body.is_on_ground() {
                        // Support can only shorten the last downward step.
                        assert!((expected - tolerance..=tolerance).contains(&rise));
                    } else {
                        assert!(
                            (rise - expected).abs() < tolerance,
                            "frame {frame}: rose {rise} m, expected {expected} m"
                        );
                    }
                    let tangent_length = |vector: glam::DVec3| vector.reject_from(up).length();
                    let speed = tangent_length(v).max(tangent_length(body.velocity().as_dvec3()));
                    assert!(
                        tangent_length(delta) <= f64::mul_add(speed, t, tolerance),
                        "frame {frame}: {prev:?} -> {eye:?}"
                    );
                }
            }
            last = Some((eye, body));
        }
        assert!(
            jumped && landed && crossed,
            "jump={jumped}, landing={landed}, crossed={crossed}"
        );
    }

    #[test]
    fn held_jump_swims_to_breathable_air_and_crouch_dives() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use cosmos_core::{coord::WorldPos, voxel::Voxel};

        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let mut session = test_session(&app);
        let mut feet = session.player_position();
        feet.y += 4;
        let water = session.materials().id_of("water").unwrap();
        let air = session.materials().id_of("air").unwrap();
        for y in -2..=7 {
            let cell = WorldPos {
                y: feet.y + y,
                ..feet
            };
            let fluid = if y < 4 { water } else { air };
            session
                .world_mut()
                .set_voxel_lazy(cell, Voxel::new(0, fluid, 255, 293.0, 101_325.0));
        }
        let body = super::PlayerBody::spawn_at(feet);
        session.sync_player_body(&body);
        assert!(session.survival_environment().head_submerged);
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        client.player_body = Some(body);
        for (rising, frames) in [(true, 180), (false, 60)] {
            client.held_movement.jump = rising;
            client.held_movement.crouch = !rising;
            for _ in 0..frames {
                client.advance_player_body(1.0 / 60.0);
            }
            let AppScreen::InGame(session) = &mut client.app.screen else {
                panic!()
            };
            let environment = session.survival_environment();
            assert_eq!(environment.breathable_gas, rising);
            assert_ne!(environment.head_submerged, rising);
            assert!(!client.player_body.unwrap().is_flying());
        }
    }

    #[test]
    fn wade_onto_the_starter_planets_sand_bank() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use cosmos_core::coord::WorldPos;

        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let mut session = test_session(&app);
        // Approach the west bank obliquely from two water cells out.
        let start = WorldPos {
            x: 102,
            y: 4990,
            z: -31,
        };
        let bank = WorldPos {
            x: start.x - 2,
            ..start
        };
        let water = session.materials().id_of("water").unwrap();
        let sand = session.materials().id_of("sand").unwrap();
        assert_eq!(session.world_mut().get_voxel_lazy(start).fluid_type, water);
        assert_eq!(session.world_mut().get_voxel_lazy(bank).material, sand);
        session.world_mut().get_voxel_lazy(WorldPos {
            y: bank.y + 2,
            ..bank
        });
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        for jump in [false, true] {
            let AppScreen::InGame(session) = &mut client.app.screen else {
                panic!()
            };
            session.teleport_player_to(start);
            let mut camera = super::CameraState::from_spawn(start);
            camera.yaw_radians = 280.0_f32.to_radians();
            client.camera = Some(camera);
            client.player_body = None;
            client.held_movement.forward = true;
            client.held_movement.jump = jump;
            let mut previous = None;
            let mut landing = None;
            let mut lifted = false;
            for _ in 0..180 {
                client.advance_player_body(1.0 / 60.0);
                let body = client.player_body.unwrap();
                let camera = client.camera.unwrap();
                assert_eq!(camera.position, body.voxel());
                assert_eq!(camera.eye_offset, body.eye().1.to_array());
                let pos = body.world_position_dvec3();
                if let Some(last) = previous {
                    // 4.8 m/s at 60 Hz, with 1 mm for the radial slope.
                    assert!(
                        pos.distance(last) <= 0.081,
                        "jump={jump}: {last:?} -> {pos:?}"
                    );
                }
                previous = Some(pos);
                if let Some(floor) = landing {
                    // Let go halfway up the next riser. Keeping the swim
                    // key held cannot start another jump or arrest the fall.
                    if pos.y > floor + 0.4 {
                        lifted = true;
                        client.held_movement.forward = false;
                    }
                } else if body.is_on_ground() && body.voxel().x <= bank.x {
                    assert_eq!(body.voxel().y, bank.y + 1);
                    landing = Some(pos.y);
                }
            }
            let body = client.player_body.unwrap();
            let floor = landing.expect("walked out onto the sand");
            assert!(lifted && body.is_on_ground(), "jump={jump}: {body:?}");
            assert!(
                (body.world_position_dvec3().y - floor).abs() < 0.001,
                "{body:?}"
            );
        }
    }

    #[test]
    fn held_forward_and_swim_up_walk_onto_a_sand_bank_without_a_second_jump() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use cosmos_core::{coord::WorldPos, voxel::Voxel};

        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let mut session = test_session(&app);
        let mut start = session.player_position();
        start.y += 6;
        let sand = session.materials().id_of("sand").unwrap();
        let water = session.materials().id_of("water").unwrap();
        let air = session.materials().id_of("air").unwrap();
        for z in -14..=1 {
            for y in -1..=7 {
                let cell = WorldPos {
                    y: start.y + y,
                    z: start.z + z,
                    ..start
                };
                let voxel = if z <= -2 && y <= 3 {
                    Voxel::solid(sand)
                } else {
                    let fluid = if y < 3 { water } else { air };
                    Voxel::new(0, fluid, 255, 293.0, 101_325.0)
                };
                session.world_mut().set_voxel_lazy(cell, voxel);
            }
        }
        let body = super::PlayerBody::spawn_at(start);
        session.sync_player_body(&body);
        assert!(session.survival_environment().head_submerged);
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        client.player_body = Some(body);
        client.held_movement.forward = true;
        client.held_movement.jump = true;
        let mut landed = false;
        let mut last = body.world_position_dvec3();
        for _ in 0..210 {
            client.advance_player_body(1.0 / 60.0);
            let body = client.player_body.unwrap();
            let camera = client.camera.unwrap();
            let AppScreen::InGame(session) = &client.app.screen else {
                panic!()
            };
            assert_eq!(session.player_position(), body.voxel());
            assert_eq!(camera.position, body.voxel());
            assert_eq!(camera.eye_offset, body.eye().1.to_array());
            let pos = body.world_position_dvec3();
            // 4.8 m/s at 60 Hz, with 1 mm for the radial slope.
            assert!(pos.distance(last) <= 0.081, "{last:?} -> {pos:?}");
            assert!(!landed || body.is_on_ground());
            landed |= body.is_on_ground();
            last = pos;
        }
        let body = client.player_body.unwrap();
        let AppScreen::InGame(session) = &mut client.app.screen else {
            panic!()
        };
        assert!(
            landed && body.is_on_ground() && !body.is_flying(),
            "{body:?}"
        );
        assert!(session.survival_environment().breathable_gas);
        assert_eq!(body.voxel().y, start.y + 4);
        assert!(body.voxel().z < start.z - 4);
    }

    #[test]
    fn remote_bank_exit_keeps_held_input_and_the_view_in_the_surface_frame() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use cosmos_core::{direction::Direction, identity::IdentityCode, voxel::Voxel};
        use cosmos_net::ClientPacket;

        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let mut session = test_session(&app);
        session.configure_as_remote_client(IdentityCode::from_bytes([3; 8]));
        let planet = session.active_planet().clone();
        let water = session.materials().id_of("water").unwrap();
        let stone = Voxel::solid(session.materials().id_of("stone").unwrap());
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        for (up, rate) in Direction::all()
            .into_iter()
            .zip([30_u16, 60, 120, 30, 60, 120])
        {
            let AppScreen::InGame(session) = &mut client.app.screen else {
                panic!()
            };
            let start = up.surface_offset(planet.center, 0, planet.radius, 0);
            session.teleport_player_to(start);
            let camera = super::publish_remote(session, &mut client.camera);
            let direction = camera.direction(super::CameraMove::Forward);
            let (x, y, z) = direction.offset();
            let forward = glam::IVec3::new(x, y, z).as_vec3();
            assert!(camera.view_axes().2.dot(forward) > 0.9);
            assert_ne!(direction, up);
            assert_ne!(direction, up.opposite());
            let at = |d, h| up.surface_offset(direction.surface_offset(start, 0, d, 0), 0, h, 0);
            for d in 0..=3 {
                for h in -1..=4 {
                    let voxel = if d == 0 && h <= 1 {
                        Voxel::VACUUM.with_fluid(water, if h == 1 { 64 } else { u8::MAX })
                    } else if d == 3 || (d != 0 && h <= 1) {
                        stone
                    } else {
                        Voxel::VACUUM
                    };
                    session.world_mut().set_voxel_lazy(at(d, h), voxel);
                }
            }
            client.held_movement.forward = true;
            client.held_movement.jump = true;
            for _ in 0..3 * rate {
                client.advance_player_body(1.0 / f32::from(rate));
            }
            client.clear_held_inputs();
            client.advance_player_body(1.0 / 60.0);
            let AppScreen::InGame(session) = &mut client.app.screen else {
                panic!()
            };
            assert_eq!(session.player_position(), at(2, 2), "{up:?}");
            let camera = client.camera.unwrap();
            assert_eq!(camera.position, session.player_position());
            assert_eq!(camera.eye_offset, session.eye_offset().to_array());
            let packets = session.drain_client_packets();
            // One upward stroke plus 13.5 m of walking effort. The first
            // step is immediate, even when the bank initially blocks it.
            assert_eq!(packets.len(), 15, "{up:?}");
            let moves = packets
                .iter()
                .map(|packet| {
                    let ClientPacket::Input { direction, .. } = packet else {
                        panic!()
                    };
                    *direction
                })
                .collect::<Vec<_>>();
            assert_eq!(moves.iter().filter(|&&dir| dir == up).count(), 1);
            assert_eq!(moves.iter().filter(|&&dir| dir == direction).count(), 14);
        }
    }

    #[test]
    fn remote_swimming_sends_only_submerged_steps_with_headroom() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use cosmos_core::{
            coord::WorldPos, direction::Direction, identity::IdentityCode, voxel::Voxel,
        };
        use cosmos_net::ClientPacket;
        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let mut session = test_session(&app);
        session.configure_as_remote_client(IdentityCode::from_bytes([2; 8]));
        let feet = session.player_position();
        let at = |dy| WorldPos {
            y: feet.y + dy,
            ..feet
        };
        let water = session.materials().id_of("water").unwrap();
        let air = session.materials().id_of("air").unwrap();
        let stone = session.materials().id_of("stone").unwrap();
        let liquid = Voxel::new(0, water, 255, 293.0, 101_325.0);
        for dy in 0..=3 {
            session.world_mut().set_voxel_lazy(at(dy), liquid);
        }
        session
            .world_mut()
            .set_voxel_lazy(at(2), Voxel::solid(stone));
        session
            .world_mut()
            .set_voxel_lazy(at(4), Voxel::new(0, air, 255, 293.0, 101_325.0));
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        client.held_movement.jump = true;
        for _ in 0..90 {
            client.advance_player_body(1.0 / 60.0);
        }
        let AppScreen::InGame(session) = &mut client.app.screen else {
            panic!()
        };
        assert_eq!(session.player_position(), feet);
        assert_eq!(
            session.drain_client_packets(),
            [] as [cosmos_net::ClientPacket; 0]
        );
        session.world_mut().set_voxel_lazy(at(2), liquid);
        for _ in 0..240 {
            client.advance_player_body(1.0 / 60.0);
        }
        let AppScreen::InGame(session) = &mut client.app.screen else {
            panic!()
        };
        assert_eq!(session.player_position(), at(3));
        assert!(session.survival_environment().breathable_gas);
        let packets = session.drain_client_packets();
        assert_eq!(packets.len(), 3);
        assert!(packets.iter().all(|p| matches!(
            p,
            ClientPacket::Input {
                direction: Direction::PosY,
                ..
            }
        )));
        client.held_movement.jump = false;
        client.held_movement.crouch = true;
        for _ in 0..60 {
            client.advance_player_body(1.0 / 60.0);
        }
        let AppScreen::InGame(session) = &mut client.app.screen else {
            panic!()
        };
        assert!(session.survival_environment().head_submerged);
        assert!(matches!(
            session.drain_client_packets().first(),
            Some(ClientPacket::Input {
                direction: Direction::NegY,
                ..
            })
        ));
    }

    #[test]
    fn rebound_mining_and_placement_keys_respect_ui_focus() {
        use crate::settings::InputBinding;
        let controls = InputBindings {
            primary_action: InputBinding::character('j'),
            secondary_action: InputBinding::character('k'),
            ..InputBindings::default()
        };
        for (key, action) in [
            ("j", InputAction::BreakTarget),
            ("k", InputAction::InteractTarget),
        ] {
            let key = Key::Character(key.into());
            let resolve = |chat, modal, piloting| {
                resolve_in_game_key_action_with_controls(&controls, chat, modal, piloting, &key)
            };
            assert_eq!(resolve(false, false, false), action);
            assert_eq!(resolve(true, false, false), InputAction::None);
            assert_eq!(resolve(false, true, false), InputAction::None);
            assert_eq!(resolve(false, false, true), InputAction::None);
        }
    }

    #[test]
    fn pressed_primary_mines_a_visible_block_above_a_sill_and_stops_on_release() {
        use crate::app::{
            AppScreen,
            tests::{test_app, test_session},
        };
        use crate::ingame::{InteractionProbeResult, InteractionTarget};
        use cosmos_core::{coord::WorldPos, direction::Direction, voxel::Voxel};
        use winit::event::MouseButton;

        let tmp = tempfile::tempdir().unwrap();
        let mut app = test_app(tmp.path());
        let mut session = test_session(&app);
        let mut feet = session.player_position();
        feet.y += 3;
        let cell = |height: i64, dz: i64| WorldPos {
            z: feet.z + dz,
            y: feet.y + height,
            ..feet
        };
        let wood = session.materials().id_of("wood").unwrap();
        for height in 0..=2 {
            for dz in -3..=0 {
                session
                    .world_mut()
                    .set_voxel_lazy(cell(height, dz), Voxel::VACUUM);
            }
        }
        let hit = cell(1, -3);
        let place = cell(1, -2);
        let sill = cell(0, -1);
        let wall = cell(1, -1);
        for pos in [hit, sill, wall] {
            session.world_mut().set_voxel_lazy(pos, Voxel::solid(wood));
        }
        let body = super::PlayerBody::spawn_at(feet);
        session.sync_player_body(&body);
        let probe = || InteractionProbeResult {
            hit: Some(InteractionTarget {
                hit,
                place,
                face: Direction::PosZ,
                material: wood,
            }),
        };
        session.apply_probe(probe());
        assert!(
            session.target().is_none(),
            "an eye-high wall occludes the block"
        );
        session.world_mut().set_voxel_lazy(wall, Voxel::VACUUM);
        session.apply_probe(probe());
        assert_eq!(session.target().unwrap().hit, hit);
        app.screen = AppScreen::InGame(session);
        let mut client = super::ClientRuntime::new(app);
        client.handle_mouse_press(MouseButton::Left, false);
        client.advance_mining(1.0 / 60.0);
        let AppScreen::InGame(session) = &client.app.screen else {
            panic!()
        };
        let timer = session.mining_session();
        let before = session.inventory().count_material(session.items(), wood);
        assert!(timer.progress_fraction() > 0.0);
        client.release_primary();
        client.advance_mining(timer.required_seconds);
        let AppScreen::InGame(session) = &client.app.screen else {
            panic!()
        };
        assert!(session.mining_session().target.is_none());
        assert_eq!(session.world().voxels().get_voxel(hit).material, wood);
        client.handle_mouse_press(MouseButton::Left, false);
        let duration = std::time::Duration::from_secs_f32(timer.required_seconds);
        let frame = std::time::Duration::from_secs_f32(1.0 / 60.0);
        for _ in 0..=duration.as_nanos().div_ceil(frame.as_nanos()) {
            let AppScreen::InGame(session) = &mut client.app.screen else {
                panic!()
            };
            session.apply_probe(probe());
            client.advance_mining(frame.as_secs_f32());
        }
        let AppScreen::InGame(session) = &mut client.app.screen else {
            panic!()
        };
        assert_eq!(session.world().voxels().get_voxel(hit).material, 0);
        assert_eq!(session.world().voxels().get_voxel(sill).material, wood);
        assert_eq!(
            session.inventory().count_material(session.items(), wood),
            before + 1
        );
        assert_eq!(session.take_break_effects().len(), 1);
        session.apply_probe(probe());
        assert!(session.target().is_none());
    }

    /// Playing: the game gets everything. This is the case both faults broke
    /// -- egui claimed the keyboard from a focused widget and the pointer from
    /// a hover that a locked cursor could never leave.
    #[test]
    fn during_play_the_game_owns_input_and_egui_never_sees_the_pointer() {
        let playing = InterfaceState {
            in_session: true,
            pause_menu_visible: false,
            chat_open: false,
            script_editor_open: false,
            machine_panel_open: false,
            crafting_station_open: false,
            inventory_open: false,
            death_screen_open: false,
        };
        assert!(!playing.owns_input());
        assert!(
            !playing.egui_should_see(true),
            "a locked cursor's events must be withheld from egui, not merely overruled"
        );
        assert!(
            playing.egui_should_see(false),
            "keyboard events still reach egui so panel toggles keep working"
        );
    }

    #[test]
    fn every_interface_surface_takes_input_back() {
        let playing = InterfaceState {
            in_session: true,
            pause_menu_visible: false,
            chat_open: false,
            script_editor_open: false,
            machine_panel_open: false,
            crafting_station_open: false,
            inventory_open: false,
            death_screen_open: false,
        };
        for (name, state) in [
            (
                "pause menu",
                InterfaceState {
                    pause_menu_visible: true,
                    ..playing
                },
            ),
            (
                "chat",
                InterfaceState {
                    chat_open: true,
                    ..playing
                },
            ),
            (
                "script editor",
                InterfaceState {
                    script_editor_open: true,
                    ..playing
                },
            ),
            (
                "machine panel",
                InterfaceState {
                    machine_panel_open: true,
                    ..playing
                },
            ),
            (
                "crafting station",
                InterfaceState {
                    crafting_station_open: true,
                    ..playing
                },
            ),
            (
                "inventory",
                InterfaceState {
                    inventory_open: true,
                    ..playing
                },
            ),
            (
                "death screen",
                InterfaceState {
                    death_screen_open: true,
                    ..playing
                },
            ),
            (
                "no session",
                InterfaceState {
                    in_session: false,
                    ..playing
                },
            ),
        ] {
            assert!(state.owns_input(), "{name} must take input back");
            assert!(
                state.egui_should_see(true),
                "{name} must be clickable, so egui has to see the pointer"
            );
        }
    }

    /// The whole reason movement exists as held state: the default bindings
    /// have to resolve to slots, or nothing downstream ever runs.
    #[test]
    fn the_default_bindings_map_to_movement_slots() {
        let bindings = InputBindings::default();
        for (character, expected) in [
            ('w', MovementSlot::Forward),
            ('s', MovementSlot::Backward),
            ('a', MovementSlot::Left),
            ('d', MovementSlot::Right),
        ] {
            let key = Key::Character(character.to_string().into());
            assert_eq!(
                movement_slot(&bindings, &key),
                Some(expected),
                "'{character}' did not map to {expected:?}"
            );
        }
        assert_eq!(
            movement_slot(&bindings, &Key::Named(NamedKey::Space)),
            Some(MovementSlot::Jump)
        );
        assert_eq!(
            movement_slot(&bindings, &Key::Named(NamedKey::Control)),
            Some(MovementSlot::Crouch)
        );
        assert_eq!(
            movement_slot(&bindings, &Key::Named(NamedKey::Shift)),
            Some(MovementSlot::Sprint)
        );
        assert_eq!(
            movement_slot(&bindings, &Key::Named(NamedKey::Escape)),
            None,
            "escape must stay available to the pause menu"
        );
    }

    #[test]
    fn double_tap_detector_triggers_within_window_and_resets_after_toggle() {
        let mut detector = DoubleTapDetector::default();
        let t0 = Instant::now();
        assert!(!detector.record_press(t0));
        assert!(detector.record_press(t0 + Duration::from_millis(180)));
        // Third tap right after a trigger must start a new pair rather than re-toggling.
        assert!(!detector.record_press(t0 + Duration::from_millis(260)));
        // A press outside the double-tap window must not trigger.
        assert!(!detector.record_press(
            t0 + Duration::from_millis(260) + DOUBLE_TAP_FLIGHT_WINDOW + Duration::from_millis(50)
        ));
    }

    #[test]
    fn stick_motion_remains_continuous_and_releasing_it_preserves_held_keys() {
        let mut held = HeldMovement::default();
        held.set_stick(0.0, 0.1);
        assert_eq!(held.intent(0.0), super::MoveIntent::default());
        held.set_stick(0.3, 0.4);
        let motion = held.intent(0.0);
        assert!(motion.right > 0.0 && motion.right < motion.forward && motion.forward < 1.0);
        *held.slot(MovementSlot::Forward) = true;
        held.set_stick(0.0, 0.0);
        let keys = held.intent(0.0);
        assert_eq!(keys.right, 0.0);
        assert_eq!(keys.forward, 1.0);
    }

    #[test]
    fn opposing_keys_cancel_and_a_single_key_drives_one_axis() {
        let mut held = HeldMovement::default();
        assert_eq!(held.intent(0.0).forward, 0.0);

        *held.slot(MovementSlot::Forward) = true;
        assert_eq!(held.intent(0.0).forward, 1.0);

        *held.slot(MovementSlot::Backward) = true;
        assert_eq!(
            held.intent(0.0).forward,
            0.0,
            "holding both directions must cancel, not pick one"
        );

        *held.slot(MovementSlot::Right) = true;
        let intent = held.intent(0.0);
        assert_eq!(intent.right, 1.0);
        assert_eq!(intent.forward, 0.0);
    }

    use std::time::Duration;

    #[test]
    fn capped_redraws_absorb_wakeup_latency_and_skip_missed_intervals() {
        use std::time::{Duration, Instant};
        let interval = fps_cap_interval(Some(60)).unwrap();
        let start = Instant::now();
        let mut due = super::frame_deadline(None, start, interval);
        for frame in 1..=120 {
            // Vary wake-up latency over a two-second 60 Hz sequence.
            let actual = due + Duration::from_micros(100 * u64::from(frame % 7));
            due = super::frame_deadline(Some(due), actual, interval);
            assert_eq!(due, start + interval * (frame + 1));
        }
        let delayed = due + interval * 3;
        assert_eq!(
            super::frame_deadline(Some(due), delayed, interval),
            delayed + interval
        );
        let early = due.checked_sub(Duration::from_millis(1)).unwrap();
        assert_eq!(
            super::frame_deadline(Some(due), early, interval),
            early + interval
        );
    }

    #[test]
    fn fps_cap_interval_is_none_when_uncapped() {
        assert_eq!(fps_cap_interval(None), None);
    }

    #[test]
    fn fps_cap_interval_matches_requested_rate() {
        assert_eq!(
            fps_cap_interval(Some(60)),
            Some(Duration::from_secs_f64(1.0 / 60.0))
        );
        assert_eq!(
            fps_cap_interval(Some(120)),
            Some(Duration::from_secs_f64(1.0 / 120.0))
        );
    }

    #[test]
    fn chat_and_gameplay_hotkeys_suppressed_when_modal_open_or_piloting() {
        let controls = InputBindings::default();
        let chat_key = Key::Character("t".into());
        let move_key = Key::Character("w".into());
        let slot_key = Key::Character("1".into());
        let esc_key = Key::Named(NamedKey::Escape);

        // Normal play opens chat on T.
        assert_eq!(
            resolve_in_game_key_action_with_controls(&controls, false, false, false, &chat_key),
            InputAction::OpenChat
        );
        // Any open modal suppresses chat, movement, and quickbar hotkeys.
        for key in [&chat_key, &move_key, &slot_key] {
            assert_eq!(
                resolve_in_game_key_action_with_controls(&controls, false, true, false, key),
                InputAction::None,
                "modal open must suppress {key:?}"
            );
        }
        // Piloting suppresses chat (T toggles SAS) and movement/quickbar hotkeys, while Escape still pauses.
        assert_eq!(
            resolve_in_game_key_action_with_controls(&controls, false, false, true, &chat_key),
            InputAction::None
        );
        assert_eq!(
            resolve_in_game_key_action_with_controls(&controls, false, false, true, &esc_key),
            InputAction::TogglePauseMenu
        );
    }

    #[test]
    fn held_flight_input_handles_physical_and_logical_shift_ctrl_space() {
        let mut flight = HeldFlightInput::default();
        assert!(flight.update_key(
            &Key::Unidentified(winit::keyboard::NativeKey::Unidentified),
            PhysicalKey::Code(KeyCode::ShiftLeft),
            true,
            false,
        ));
        let shift_cmd = flight.take_control_input();
        assert!(shift_cmd.throttle_delta > 0.5);

        assert!(flight.update_key(
            &Key::Named(NamedKey::Shift),
            PhysicalKey::Code(KeyCode::ShiftLeft),
            false,
            false,
        ));
        assert!(flight.update_key(
            &Key::Named(NamedKey::Space),
            PhysicalKey::Code(KeyCode::Space),
            true,
            false,
        ));
        let space_cmd = flight.take_control_input();
        assert!(space_cmd.boost);
        assert!(space_cmd.heave > 0.5);
        assert!(space_cmd.throttle_delta > 0.5);

        assert!(flight.update_key(
            &Key::Named(NamedKey::Control),
            PhysicalKey::Code(KeyCode::ControlLeft),
            true,
            false,
        ));
        let ctrl_cmd = flight.take_control_input();
        assert!(ctrl_cmd.throttle_delta < 0.0);
    }
}
