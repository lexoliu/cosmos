//! Server-validated two-phase atomic face-to-face trade, territory- and power-scoped
//! [`MarketTerminal`] order matching, and radio [`TradeBeacon`] relays (`specs/02`).
//!
//! Zero item duplication or loss is enforced by staging every multi-party swap against cloned
//! inventories before committing atomically, rolling back cleanly on disconnect, tamper, range
//! breach, or insufficient inventory space. Every completed trade emits a deterministic
//! `blake3`-checksummed [`TradeLogEntry`] suitable for `EVENT_TABLE` auditing.

#![allow(clippy::cast_precision_loss)]

use cosmos_core::coord::WorldPos;
use cosmos_core::item::{Inventory, ItemId, ItemRegistry, ItemStack};
use cosmos_industry::PowerNetwork;
use cosmos_net::PlayerId;
use glam::DVec3;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

/// Maximum player-to-player interaction distance for face-to-face trade in SI metres (`specs/02`).
pub const FACE_TO_FACE_TRADE_RANGE_M: f64 = 3.0;

/// Minimum [`PowerNetwork::satisfaction`] required for a [`MarketTerminal`] or [`TradeBeacon`]
/// to stay online.
pub const MIN_TERMINAL_POWER_SATISFACTION: f32 = 0.5;

/// Reason an atomic trade was rolled back without mutating either inventory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TradeRollbackReason {
    /// Players moved further apart than [`FACE_TO_FACE_TRADE_RANGE_M`].
    OutOfRange,
    /// One of the participating players disconnected before atomic commit.
    PlayerDisconnected,
    /// One party's inventory no longer contained the offered items at commit time (tamper).
    InventoryTampered,
    /// At least one party lacked free inventory slots to receive the incoming items.
    InsufficientInventorySpace,
    /// Attempted to modify an offer after both parties locked confirmation.
    OfferLockedAfterConfirm,
    /// Explicitly cancelled by a participating player.
    CancelledByParty,
}

/// Errors returned by face-to-face, terminal, and trade-beacon operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TradeError {
    /// A player attempted to trade with themselves.
    CannotTradeWithSelf,
    /// One of the players is already in another active trade session.
    PlayerAlreadyTrading,
    /// Requested session ID does not exist.
    SessionNotFound,
    /// Caller is not a participant of the referenced trade session.
    NotAParticipant,
    /// Trade session is not in the required lifecycle state for this action.
    InvalidSessionState,
    /// Players are outside [`FACE_TO_FACE_TRADE_RANGE_M`].
    OutOfRange,
    /// Offered item stack does not exist in sufficient quantity in the caller's inventory.
    InsufficientItems,
    /// Atomic Phase-2 commit failed and rolled back cleanly with zero inventory mutation.
    RolledBack(TradeRollbackReason),
    /// Market terminal or trade beacon lacks sufficient electrical power.
    TerminalUnpowered,
    /// Player is denied access by the terminal's [`TerritoryScope`].
    TerritoryAccessDenied,
    /// Referenced terminal, beacon, or order does not exist.
    NotFound,
    /// Target trade beacon is outside radio signal range.
    OutOfRadioRange,
    /// Caller lacks inventory space for the order fulfillment or payout.
    InsufficientInventorySpace,
    /// Order price or item quantity must be strictly positive.
    InvalidOrder,
}

/// Category of audited trade recorded in [`TradeLogEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TradeAuditKind {
    /// Direct face-to-face atomic player swap.
    FaceToFace,
    /// Local market terminal order execution or automatic match.
    MarketTerminal {
        /// Terminal identifier where the trade executed.
        terminal_id: u64,
    },
    /// Long-range trade relayed across powered radio [`TradeBeacon`]s.
    RadioBeaconRelay {
        /// Buyer's local beacon ID.
        local_beacon_id: u64,
        /// Remote seller's beacon ID.
        remote_beacon_id: u64,
        /// Remote terminal ID.
        remote_terminal_id: u64,
    },
}

/// Deterministic audit record persisted to `EVENT_TABLE` on completed trades (`specs/02`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TradeLogEntry {
    /// Authoritative world tick of atomic commit.
    pub tick: u64,
    /// Trade channel kind.
    pub kind: TradeAuditKind,
    /// First party (initiator or seller).
    pub party_a: PlayerId,
    /// Second party (responder or buyer).
    pub party_b: PlayerId,
    /// Items transferred from `party_a` to `party_b`.
    pub a_to_b: Vec<ItemStack>,
    /// Items transferred from `party_b` to `party_a`.
    pub b_to_a: Vec<ItemStack>,
    /// Deterministic `blake3` digest over the trade payload.
    pub checksum: [u8; 32],
}

impl TradeLogEntry {
    fn new(
        tick: u64,
        kind: TradeAuditKind,
        party_a: PlayerId,
        party_b: PlayerId,
        a_to_b: Vec<ItemStack>,
        b_to_a: Vec<ItemStack>,
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&tick.to_le_bytes());
        hasher.update(&party_a.0.to_le_bytes());
        hasher.update(&party_b.0.to_le_bytes());
        for stack in &a_to_b {
            hasher.update(&stack.item.to_le_bytes());
            hasher.update(&stack.count.to_le_bytes());
        }
        hasher.update(&[0xFF]);
        for stack in &b_to_a {
            hasher.update(&stack.item.to_le_bytes());
            hasher.update(&stack.count.to_le_bytes());
        }
        Self {
            tick,
            kind,
            party_a,
            party_b,
            a_to_b,
            b_to_a,
            checksum: *hasher.finalize().as_bytes(),
        }
    }
}

/// Lifecycle state of a [`FaceToFaceTradeSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TradeSessionState {
    /// Waiting for `party_b` to accept `party_a`'s trade request.
    Requested,
    /// Both parties may edit offers and lock confirmation.
    Open,
    /// Phase-2 atomic swap succeeded.
    Completed,
    /// Explicitly cancelled before commit.
    Cancelled,
    /// Rolled back cleanly with zero inventory mutation.
    RolledBack(TradeRollbackReason),
}

/// Result returned when a party confirms a face-to-face trade.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TradeConfirmResult {
    /// Caller confirmed; waiting on the counterparty to confirm.
    AwaitingCounterparty,
    /// Both parties confirmed and the atomic swap committed cleanly.
    Completed(TradeLogEntry),
}

/// Authoritative server-side face-to-face trade session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaceToFaceTradeSession {
    /// Unique session identifier.
    pub id: u64,
    /// Initiating player (`party_a`).
    pub party_a: PlayerId,
    /// Responding player (`party_b`).
    pub party_b: PlayerId,
    /// Current session lifecycle state.
    pub state: TradeSessionState,
    /// Offer proposed by `party_a`.
    pub offer_a: Vec<ItemStack>,
    /// Offer proposed by `party_b`.
    pub offer_b: Vec<ItemStack>,
    /// Whether `party_a` has locked confirmation.
    pub confirmed_a: bool,
    /// Whether `party_b` has locked confirmation.
    pub confirmed_b: bool,
    /// Authoritative tick when the request was created.
    pub created_tick: u64,
}

/// Server-authoritative manager enforcing two-phase atomic face-to-face trade.
#[derive(Debug, Default)]
pub struct FaceToFaceTradeManager {
    sessions: FxHashMap<u64, FaceToFaceTradeSession>,
    active_by_player: FxHashMap<PlayerId, u64>,
    disconnected_players: FxHashSet<PlayerId>,
    audit_log: Vec<TradeLogEntry>,
    next_session_id: u64,
}

impl FaceToFaceTradeManager {
    /// Returns the immutable audit log of all completed face-to-face trades.
    #[must_use]
    pub fn audit_log(&self) -> &[TradeLogEntry] {
        &self.audit_log
    }

    /// Borrows a session by ID.
    #[must_use]
    pub fn session(&self, id: u64) -> Option<&FaceToFaceTradeSession> {
        self.sessions.get(&id)
    }

    /// Initiates a trade request from `party_a` to `party_b` within 3 m range.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] on self-trade, range violation, or concurrent active trade.
    pub fn request_trade(
        &mut self,
        party_a: PlayerId,
        party_b: PlayerId,
        pos_a: DVec3,
        pos_b: DVec3,
        current_tick: u64,
    ) -> Result<u64, TradeError> {
        if party_a == party_b {
            return Err(TradeError::CannotTradeWithSelf);
        }
        if pos_a.distance(pos_b) > FACE_TO_FACE_TRADE_RANGE_M {
            return Err(TradeError::OutOfRange);
        }
        if self.active_by_player.contains_key(&party_a)
            || self.active_by_player.contains_key(&party_b)
        {
            return Err(TradeError::PlayerAlreadyTrading);
        }

        self.disconnected_players.remove(&party_a);
        self.disconnected_players.remove(&party_b);
        self.next_session_id = self.next_session_id.saturating_add(1);
        let id = self.next_session_id;
        self.sessions.insert(
            id,
            FaceToFaceTradeSession {
                id,
                party_a,
                party_b,
                state: TradeSessionState::Requested,
                offer_a: Vec::new(),
                offer_b: Vec::new(),
                confirmed_a: false,
                confirmed_b: false,
                created_tick: current_tick,
            },
        );
        self.active_by_player.insert(party_a, id);
        self.active_by_player.insert(party_b, id);
        Ok(id)
    }

    /// Accepts a pending trade request as `responder`, transitioning `Requested -> Open`.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if the session is missing, responder mismatches, or out of range.
    pub fn accept_request(
        &mut self,
        session_id: u64,
        responder: PlayerId,
        pos_a: DVec3,
        pos_b: DVec3,
    ) -> Result<(), TradeError> {
        let session = self
            .sessions
            .get_mut(&session_id)
            .ok_or(TradeError::SessionNotFound)?;
        if session.party_b != responder {
            return Err(TradeError::NotAParticipant);
        }
        if session.state != TradeSessionState::Requested {
            return Err(TradeError::InvalidSessionState);
        }
        if pos_a.distance(pos_b) > FACE_TO_FACE_TRADE_RANGE_M {
            return Err(TradeError::OutOfRange);
        }
        session.state = TradeSessionState::Open;
        Ok(())
    }

    /// Updates `player`'s offered stacks while the session is `Open`.
    ///
    /// Anti-fraud rule: editing an offer resets any prior single-sided confirmation so the
    /// counterparty must explicitly review and confirm the revised offer.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if the caller lacks the offered items or the session is locked.
    pub fn set_offer(
        &mut self,
        session_id: u64,
        player: PlayerId,
        offer: Vec<ItemStack>,
        player_inventory: &Inventory,
    ) -> Result<(), TradeError> {
        let session = self
            .sessions
            .get_mut(&session_id)
            .ok_or(TradeError::SessionNotFound)?;
        if session.state != TradeSessionState::Open {
            return Err(TradeError::InvalidSessionState);
        }
        if session.confirmed_a && session.confirmed_b {
            return Err(TradeError::RolledBack(
                TradeRollbackReason::OfferLockedAfterConfirm,
            ));
        }
        if player != session.party_a && player != session.party_b {
            return Err(TradeError::NotAParticipant);
        }
        if !inventory_has_stacks(player_inventory, &offer) {
            return Err(TradeError::InsufficientItems);
        }

        if player == session.party_a {
            session.offer_a = offer;
        } else {
            session.offer_b = offer;
        }
        // Any offer modification unlocks prior single-party confirmation.
        session.confirmed_a = false;
        session.confirmed_b = false;
        Ok(())
    }

    /// Locks confirmation for `player` and, once both parties confirm, executes Phase-2 atomic
    /// validation and swap.
    ///
    /// On any failure (disconnect, out-of-range, inventory tamper, or insufficient capacity),
    /// neither `inv_a` nor `inv_b` is modified and the session transitions cleanly to
    /// [`TradeSessionState::RolledBack`].
    ///
    /// # Errors
    ///
    /// Returns [`TradeError::RolledBack`] or state validation errors without mutating inventories.
    #[allow(clippy::too_many_arguments)]
    pub fn confirm(
        &mut self,
        session_id: u64,
        player: PlayerId,
        pos_a: DVec3,
        pos_b: DVec3,
        inv_a: &mut Inventory,
        inv_b: &mut Inventory,
        items: &ItemRegistry,
        current_tick: u64,
    ) -> Result<TradeConfirmResult, TradeError> {
        let (party_a, party_b) = {
            let session = self
                .sessions
                .get(&session_id)
                .ok_or(TradeError::SessionNotFound)?;
            if session.state != TradeSessionState::Open {
                return Err(TradeError::InvalidSessionState);
            }
            if player != session.party_a && player != session.party_b {
                return Err(TradeError::NotAParticipant);
            }
            (session.party_a, session.party_b)
        };

        if self.disconnected_players.contains(&party_a)
            || self.disconnected_players.contains(&party_b)
        {
            self.rollback_session(session_id, TradeRollbackReason::PlayerDisconnected);
            return Err(TradeError::RolledBack(
                TradeRollbackReason::PlayerDisconnected,
            ));
        }

        let both_confirmed = {
            let session = self
                .sessions
                .get_mut(&session_id)
                .ok_or(TradeError::SessionNotFound)?;
            if player == party_a {
                session.confirmed_a = true;
            } else {
                session.confirmed_b = true;
            }
            session.confirmed_a && session.confirmed_b
        };

        if !both_confirmed {
            return Ok(TradeConfirmResult::AwaitingCounterparty);
        }

        // Phase 2: Atomic validation and swap against staged clones.
        if pos_a.distance(pos_b) > FACE_TO_FACE_TRADE_RANGE_M {
            self.rollback_session(session_id, TradeRollbackReason::OutOfRange);
            return Err(TradeError::RolledBack(TradeRollbackReason::OutOfRange));
        }

        let (offer_a, offer_b) = {
            let session = self
                .sessions
                .get(&session_id)
                .ok_or(TradeError::SessionNotFound)?;
            (session.offer_a.clone(), session.offer_b.clone())
        };

        let mut staged_a = inv_a.clone();
        let mut staged_b = inv_b.clone();

        // Extract offered stacks from each party; any missing unit indicates post-offer tampering.
        if !extract_exact_stacks(&mut staged_a, &offer_a)
            || !extract_exact_stacks(&mut staged_b, &offer_b)
        {
            self.rollback_session(session_id, TradeRollbackReason::InventoryTampered);
            return Err(TradeError::RolledBack(
                TradeRollbackReason::InventoryTampered,
            ));
        }

        // Insert received stacks into each party; any overflow rolls back both sides.
        if !insert_all_stacks(&mut staged_a, items, &offer_b)
            || !insert_all_stacks(&mut staged_b, items, &offer_a)
        {
            self.rollback_session(session_id, TradeRollbackReason::InsufficientInventorySpace);
            return Err(TradeError::RolledBack(
                TradeRollbackReason::InsufficientInventorySpace,
            ));
        }

        // Single atomic commit: both inventories replace cleanly together.
        *inv_a = staged_a;
        *inv_b = staged_b;

        if let Some(session) = self.sessions.get_mut(&session_id) {
            session.state = TradeSessionState::Completed;
        }
        self.active_by_player.remove(&party_a);
        self.active_by_player.remove(&party_b);

        let log_entry = TradeLogEntry::new(
            current_tick,
            TradeAuditKind::FaceToFace,
            party_a,
            party_b,
            offer_a,
            offer_b,
        );
        self.audit_log.push(log_entry.clone());
        Ok(TradeConfirmResult::Completed(log_entry))
    }

    /// Cancels an active trade session cleanly on behalf of a participant.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if the session does not exist or caller is not a participant.
    pub fn cancel(&mut self, session_id: u64, player: PlayerId) -> Result<(), TradeError> {
        let (party_a, party_b) = {
            let session = self
                .sessions
                .get(&session_id)
                .ok_or(TradeError::SessionNotFound)?;
            if player != session.party_a && player != session.party_b {
                return Err(TradeError::NotAParticipant);
            }
            if !matches!(
                session.state,
                TradeSessionState::Requested | TradeSessionState::Open
            ) {
                return Err(TradeError::InvalidSessionState);
            }
            (session.party_a, session.party_b)
        };

        if let Some(session) = self.sessions.get_mut(&session_id) {
            session.state = TradeSessionState::Cancelled;
            session.confirmed_a = false;
            session.confirmed_b = false;
        }
        self.active_by_player.remove(&party_a);
        self.active_by_player.remove(&party_b);
        Ok(())
    }

    /// Marks `player` disconnected and rolls back any active trade session they participate in.
    pub fn on_player_disconnect(&mut self, player: PlayerId) -> Option<u64> {
        self.disconnected_players.insert(player);
        let session_id = self.active_by_player.get(&player).copied()?;
        self.rollback_session(session_id, TradeRollbackReason::PlayerDisconnected);
        Some(session_id)
    }

    fn rollback_session(&mut self, session_id: u64, reason: TradeRollbackReason) {
        if let Some(session) = self.sessions.get_mut(&session_id) {
            let party_a = session.party_a;
            let party_b = session.party_b;
            session.state = TradeSessionState::RolledBack(reason);
            session.confirmed_a = false;
            session.confirmed_b = false;
            self.active_by_player.remove(&party_a);
            self.active_by_player.remove(&party_b);
        }
    }
}

/// Territory access control level for a [`MarketTerminal`] (`specs/02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerritoryAccess {
    /// Any player may access terminals in this territory.
    Public,
    /// Only the owner and explicitly listed friends may access.
    FriendsOnly,
    /// Only the owner and members of `guild_id` may access.
    GuildOnly,
    /// Only the territory owner may access.
    Private,
}

/// Territory ownership and permission scope containing a [`MarketTerminal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerritoryScope {
    /// Unique claimed territory identifier.
    pub territory_id: u64,
    /// Territory owner.
    pub owner: PlayerId,
    /// Optional owning guild identifier.
    pub guild_id: Option<u64>,
    /// Friends granted access under [`TerritoryAccess::FriendsOnly`].
    pub friends: FxHashSet<PlayerId>,
    /// Active access policy.
    pub access: TerritoryAccess,
}

impl TerritoryScope {
    /// Creates a public territory owned by `owner`.
    #[must_use]
    pub fn public(territory_id: u64, owner: PlayerId) -> Self {
        Self {
            territory_id,
            owner,
            guild_id: None,
            friends: FxHashSet::default(),
            access: TerritoryAccess::Public,
        }
    }

    /// Creates a guild-private territory owned by `owner` and scoped to `guild_id`.
    #[must_use]
    pub fn guild_only(territory_id: u64, owner: PlayerId, guild_id: u64) -> Self {
        Self {
            territory_id,
            owner,
            guild_id: Some(guild_id),
            friends: FxHashSet::default(),
            access: TerritoryAccess::GuildOnly,
        }
    }

    /// Returns `true` if `player` (with optional `player_guild`) is allowed to trade in this
    /// territory.
    #[must_use]
    pub fn can_access(&self, player: PlayerId, player_guild: Option<u64>) -> bool {
        if player == self.owner {
            return true;
        }
        match self.access {
            TerritoryAccess::Public => true,
            TerritoryAccess::FriendsOnly => self.friends.contains(&player),
            TerritoryAccess::GuildOnly => self.guild_id.is_some() && self.guild_id == player_guild,
            TerritoryAccess::Private => false,
        }
    }
}

/// Escrowed sell order posted on a [`MarketTerminal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SellOrder {
    /// Unique order identifier within the terminal.
    pub order_id: u64,
    /// Player who deposited the escrowed items.
    pub seller: PlayerId,
    /// Escrowed item stack for sale.
    pub item_stack: ItemStack,
    /// Ask price in units of the terminal's `currency_item`.
    pub ask_price: u16,
    /// Authoritative tick when posted.
    pub posted_tick: u64,
}

/// Escrowed buy order posted on a [`MarketTerminal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuyOrder {
    /// Unique order identifier within the terminal.
    pub order_id: u64,
    /// Player who deposited the escrowed currency.
    pub buyer: PlayerId,
    /// Desired item ID.
    pub desired_item: ItemId,
    /// Desired quantity.
    pub desired_count: u16,
    /// Escrowed bid price in units of the terminal's `currency_item`.
    pub bid_price: u16,
    /// Authoritative tick when posted.
    pub posted_tick: u64,
}

/// Result of posting a sell or buy order on a [`MarketTerminal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderPostResult {
    /// Order rested on the book with escrowed assets.
    Posted {
        /// Assigned order identifier.
        order_id: u64,
    },
    /// Order immediately matched an existing standing counterparty order atomically!
    Matched {
        /// Counterparty order ID that was filled.
        matched_order_id: u64,
        /// Audit log entry for the executed trade.
        log: TradeLogEntry,
    },
}

/// Territory- and power-scoped player-to-player market terminal (`specs/02`).
#[derive(Debug, Clone)]
pub struct MarketTerminal {
    /// Unique terminal identifier.
    pub id: u64,
    /// World voxel coordinate of the terminal block.
    pub position: WorldPos,
    /// Claimed territory governing access permissions.
    pub territory: TerritoryScope,
    /// Electrical power network ID supplying this terminal.
    pub power_network_id: u64,
    /// Latest power satisfaction (`0.0..=1.0`) synced from [`PowerNetwork`].
    pub power_satisfaction: f32,
    /// Item-backed currency used for order pricing (zero NPC currency creation).
    pub currency_item: ItemId,
    sell_orders: Vec<SellOrder>,
    buy_orders: Vec<BuyOrder>,
    pending_payouts: FxHashMap<PlayerId, Vec<ItemStack>>,
    audit_log: Vec<TradeLogEntry>,
    next_order_id: u64,
}

impl MarketTerminal {
    /// Creates a new market terminal bound to `territory`, `power_network_id`, and `currency_item`.
    #[must_use]
    pub fn new(
        id: u64,
        position: WorldPos,
        territory: TerritoryScope,
        power_network_id: u64,
        currency_item: ItemId,
    ) -> Self {
        Self {
            id,
            position,
            territory,
            power_network_id,
            power_satisfaction: 0.0,
            currency_item,
            sell_orders: Vec::new(),
            buy_orders: Vec::new(),
            pending_payouts: FxHashMap::default(),
            audit_log: Vec::new(),
            next_order_id: 1,
        }
    }

    /// Synchronizes electrical power satisfaction from a [`PowerNetwork`].
    pub const fn sync_power(&mut self, network: &PowerNetwork) {
        if network.id == self.power_network_id {
            self.power_satisfaction = network.satisfaction;
        }
    }

    /// Returns `true` when electrical supply meets [`MIN_TERMINAL_POWER_SATISFACTION`].
    #[must_use]
    pub fn is_powered(&self) -> bool {
        self.power_satisfaction >= MIN_TERMINAL_POWER_SATISFACTION
    }

    /// Returns active sell orders on this terminal.
    #[must_use]
    pub fn sell_orders(&self) -> &[SellOrder] {
        &self.sell_orders
    }

    /// Returns active buy orders on this terminal.
    #[must_use]
    pub fn buy_orders(&self) -> &[BuyOrder] {
        &self.buy_orders
    }

    /// Returns completed trade logs recorded by this terminal.
    #[must_use]
    pub fn audit_log(&self) -> &[TradeLogEntry] {
        &self.audit_log
    }

    /// Returns pending escrowed payouts awaiting collection by `player`.
    #[must_use]
    pub fn pending_payouts(&self, player: PlayerId) -> &[ItemStack] {
        self.pending_payouts.get(&player).map_or(&[], Vec::as_slice)
    }

    fn validate_access(
        &self,
        player: PlayerId,
        player_guild: Option<u64>,
    ) -> Result<(), TradeError> {
        if !self.is_powered() {
            return Err(TradeError::TerminalUnpowered);
        }
        if !self.territory.can_access(player, player_guild) {
            return Err(TradeError::TerritoryAccessDenied);
        }
        Ok(())
    }

    /// Posts a sell order, escrowing `item_stack` from `seller_inv`. Automatically matches
    /// against the highest-bidding compatible [`BuyOrder`] (`bid_price >= ask_price`) if present.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if unpowered, territory access denied, invalid order, or items missing.
    #[allow(clippy::too_many_arguments)]
    pub fn post_sell_order(
        &mut self,
        seller: PlayerId,
        seller_guild: Option<u64>,
        item_stack: ItemStack,
        ask_price: u16,
        seller_inv: &mut Inventory,
        current_tick: u64,
    ) -> Result<OrderPostResult, TradeError> {
        self.validate_access(seller, seller_guild)?;
        if item_stack.count == 0 || ask_price == 0 {
            return Err(TradeError::InvalidOrder);
        }

        // Escrow seller's items atomically via staged clone.
        let mut staged = seller_inv.clone();
        if !extract_exact_stacks(&mut staged, &[item_stack]) {
            return Err(TradeError::InsufficientItems);
        }
        *seller_inv = staged;

        // Check for best compatible standing buy order (highest bid_price >= ask_price).
        let best_match_idx = self
            .buy_orders
            .iter()
            .enumerate()
            .filter(|(_, buy)| {
                buy.buyer != seller
                    && buy.desired_item == item_stack.item
                    && buy.desired_count == item_stack.count
                    && buy.bid_price >= ask_price
            })
            .max_by(|(_, a), (_, b)| {
                a.bid_price
                    .cmp(&b.bid_price)
                    .then_with(|| b.order_id.cmp(&a.order_id))
            })
            .map(|(idx, _)| idx);

        if let Some(idx) = best_match_idx {
            let buy = self.buy_orders.remove(idx);
            let trade_price = ask_price;
            let buyer_refund = buy.bid_price.saturating_sub(trade_price);

            // Credit seller with payment, buyer with goods (and any price-improvement refund).
            let payment = ItemStack {
                item: self.currency_item,
                count: trade_price,
                durability: None,
            };
            self.credit_payout(seller, payment);
            self.credit_payout(buy.buyer, item_stack);
            if buyer_refund > 0 {
                self.credit_payout(
                    buy.buyer,
                    ItemStack {
                        item: self.currency_item,
                        count: buyer_refund,
                        durability: None,
                    },
                );
            }

            let log = TradeLogEntry::new(
                current_tick,
                TradeAuditKind::MarketTerminal {
                    terminal_id: self.id,
                },
                seller,
                buy.buyer,
                vec![item_stack],
                vec![payment],
            );
            self.audit_log.push(log.clone());
            return Ok(OrderPostResult::Matched {
                matched_order_id: buy.order_id,
                log,
            });
        }

        let order_id = self.next_order_id;
        self.next_order_id = self.next_order_id.saturating_add(1);
        self.sell_orders.push(SellOrder {
            order_id,
            seller,
            item_stack,
            ask_price,
            posted_tick: current_tick,
        });
        Ok(OrderPostResult::Posted { order_id })
    }

    /// Posts a buy order, escrowing `bid_price` units of `currency_item` from `buyer_inv`.
    /// Automatically matches against the lowest-asking compatible [`SellOrder`]
    /// (`ask_price <= bid_price`) if present.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if unpowered, territory access denied, invalid order, or funds missing.
    #[allow(clippy::too_many_arguments)]
    pub fn post_buy_order(
        &mut self,
        buyer: PlayerId,
        buyer_guild: Option<u64>,
        desired_item: ItemId,
        desired_count: u16,
        bid_price: u16,
        buyer_inv: &mut Inventory,
        current_tick: u64,
    ) -> Result<OrderPostResult, TradeError> {
        self.validate_access(buyer, buyer_guild)?;
        if desired_count == 0 || bid_price == 0 {
            return Err(TradeError::InvalidOrder);
        }

        let escrow_currency = ItemStack {
            item: self.currency_item,
            count: bid_price,
            durability: None,
        };
        let mut staged = buyer_inv.clone();
        if !extract_exact_stacks(&mut staged, &[escrow_currency]) {
            return Err(TradeError::InsufficientItems);
        }
        *buyer_inv = staged;

        // Match against lowest-asking compatible sell order (ask_price <= bid_price).
        let best_match_idx = self
            .sell_orders
            .iter()
            .enumerate()
            .filter(|(_, sell)| {
                sell.seller != buyer
                    && sell.item_stack.item == desired_item
                    && sell.item_stack.count == desired_count
                    && sell.ask_price <= bid_price
            })
            .min_by(|(_, a), (_, b)| {
                a.ask_price
                    .cmp(&b.ask_price)
                    .then_with(|| a.order_id.cmp(&b.order_id))
            })
            .map(|(idx, _)| idx);

        if let Some(idx) = best_match_idx {
            let matched_sell = self.sell_orders.remove(idx);
            let trade_price = matched_sell.ask_price;
            let price_refund = bid_price.saturating_sub(trade_price);

            let payment = ItemStack {
                item: self.currency_item,
                count: trade_price,
                durability: None,
            };
            self.credit_payout(matched_sell.seller, payment);
            self.credit_payout(buyer, matched_sell.item_stack);
            if price_refund > 0 {
                self.credit_payout(
                    buyer,
                    ItemStack {
                        item: self.currency_item,
                        count: price_refund,
                        durability: None,
                    },
                );
            }

            let log = TradeLogEntry::new(
                current_tick,
                TradeAuditKind::MarketTerminal {
                    terminal_id: self.id,
                },
                matched_sell.seller,
                buyer,
                vec![matched_sell.item_stack],
                vec![payment],
            );
            self.audit_log.push(log.clone());
            return Ok(OrderPostResult::Matched {
                matched_order_id: matched_sell.order_id,
                log,
            });
        }

        let order_id = self.next_order_id;
        self.next_order_id = self.next_order_id.saturating_add(1);
        self.buy_orders.push(BuyOrder {
            order_id,
            buyer,
            desired_item,
            desired_count,
            bid_price,
            posted_tick: current_tick,
        });
        Ok(OrderPostResult::Posted { order_id })
    }

    /// Atomically fulfills a standing [`SellOrder`] directly from `buyer_inv`, crediting the
    /// seller's payout escrow with `ask_price` currency units.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if unpowered, territory denied, order missing, or buyer lacks funds
    /// or inventory space (rolling back cleanly).
    #[allow(clippy::too_many_arguments)]
    pub fn fulfill_sell_order(
        &mut self,
        order_id: u64,
        buyer: PlayerId,
        buyer_guild: Option<u64>,
        buyer_inv: &mut Inventory,
        items: &ItemRegistry,
        audit_kind: Option<TradeAuditKind>,
        current_tick: u64,
    ) -> Result<TradeLogEntry, TradeError> {
        self.validate_access(buyer, buyer_guild)?;
        let idx = self
            .sell_orders
            .iter()
            .position(|o| o.order_id == order_id)
            .ok_or(TradeError::NotFound)?;
        let order = self.sell_orders[idx];
        if order.seller == buyer {
            return Err(TradeError::CannotTradeWithSelf);
        }

        let payment = ItemStack {
            item: self.currency_item,
            count: order.ask_price,
            durability: None,
        };
        let mut staged_buyer = buyer_inv.clone();
        if !extract_exact_stacks(&mut staged_buyer, &[payment]) {
            return Err(TradeError::InsufficientItems);
        }
        if !insert_all_stacks(&mut staged_buyer, items, &[order.item_stack]) {
            return Err(TradeError::InsufficientInventorySpace);
        }

        // Atomic commit: remove order, apply buyer inventory, credit seller payout.
        self.sell_orders.remove(idx);
        *buyer_inv = staged_buyer;
        self.credit_payout(order.seller, payment);

        let kind = audit_kind.unwrap_or(TradeAuditKind::MarketTerminal {
            terminal_id: self.id,
        });
        let log = TradeLogEntry::new(
            current_tick,
            kind,
            order.seller,
            buyer,
            vec![order.item_stack],
            vec![payment],
        );
        self.audit_log.push(log.clone());
        Ok(log)
    }

    /// Cancels a standing sell order owned by `seller` and returns escrowed items to `seller_inv`.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if unpowered, not found, caller is not the seller, or inventory full.
    pub fn cancel_sell_order(
        &mut self,
        order_id: u64,
        seller: PlayerId,
        seller_inv: &mut Inventory,
        items: &ItemRegistry,
    ) -> Result<ItemStack, TradeError> {
        if !self.is_powered() {
            return Err(TradeError::TerminalUnpowered);
        }
        let idx = self
            .sell_orders
            .iter()
            .position(|o| o.order_id == order_id)
            .ok_or(TradeError::NotFound)?;
        let order = self.sell_orders[idx];
        if order.seller != seller {
            return Err(TradeError::NotAParticipant);
        }
        let mut staged = seller_inv.clone();
        if !insert_all_stacks(&mut staged, items, &[order.item_stack]) {
            return Err(TradeError::InsufficientInventorySpace);
        }
        self.sell_orders.remove(idx);
        *seller_inv = staged;
        Ok(order.item_stack)
    }

    /// Transfers all pending payouts for `player` into `player_inv`, retaining any overflow in
    /// escrow so zero items are ever lost.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError::TerminalUnpowered`] if the terminal is offline.
    pub fn claim_payouts(
        &mut self,
        player: PlayerId,
        player_inv: &mut Inventory,
        items: &ItemRegistry,
    ) -> Result<Vec<ItemStack>, TradeError> {
        if !self.is_powered() {
            return Err(TradeError::TerminalUnpowered);
        }
        let Some(payouts) = self.pending_payouts.remove(&player) else {
            return Ok(Vec::new());
        };
        let mut claimed = Vec::new();
        let mut leftover_queue = Vec::new();
        for stack in payouts {
            if let Some(leftover) = player_inv.insert_stack(items, stack) {
                let moved = stack.count.saturating_sub(leftover.count);
                if moved > 0 {
                    claimed.push(ItemStack {
                        item: stack.item,
                        count: moved,
                        durability: stack.durability,
                    });
                }
                leftover_queue.push(leftover);
            } else {
                claimed.push(stack);
            }
        }
        if !leftover_queue.is_empty() {
            self.pending_payouts.insert(player, leftover_queue);
        }
        Ok(claimed)
    }

    fn credit_payout(&mut self, player: PlayerId, stack: ItemStack) {
        self.pending_payouts.entry(player).or_default().push(stack);
    }
}

/// Radio trade beacon block relaying orders between powered [`MarketTerminal`]s within signal
/// range (`specs/02`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TradeBeacon {
    /// Unique trade beacon identifier.
    pub id: u64,
    /// Linked [`MarketTerminal`] identifier.
    pub terminal_id: u64,
    /// World voxel coordinate of the beacon antenna.
    pub position: WorldPos,
    /// Radio transmission/reception range in SI metres.
    pub signal_range_m: f64,
    /// Electrical power network ID powering this beacon.
    pub power_network_id: u64,
    /// Latest electrical power satisfaction (`0.0..=1.0`).
    pub power_satisfaction: f32,
}

impl TradeBeacon {
    /// Synchronizes electrical power satisfaction from a [`PowerNetwork`].
    pub const fn sync_power(&mut self, network: &PowerNetwork) {
        if network.id == self.power_network_id {
            self.power_satisfaction = network.satisfaction;
        }
    }

    /// Returns `true` when this beacon has sufficient power to transmit/receive.
    #[must_use]
    pub fn is_powered(&self) -> bool {
        self.power_satisfaction >= MIN_TERMINAL_POWER_SATISFACTION
    }

    /// Euclidean distance in SI metres to another beacon.
    #[must_use]
    pub fn distance_to(&self, other: &Self) -> f64 {
        let a = DVec3::new(
            self.position.x as f64,
            self.position.y as f64,
            self.position.z as f64,
        );
        let b = DVec3::new(
            other.position.x as f64,
            other.position.y as f64,
            other.position.z as f64,
        );
        a.distance(b)
    }
}

/// Remote sell listing discovered over a powered radio [`TradeBeacon`] link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelayedListing {
    /// Remote transmitting beacon ID.
    pub source_beacon_id: u64,
    /// Remote [`MarketTerminal`] ID hosting the order.
    pub source_terminal_id: u64,
    /// Signal path distance in SI metres.
    pub distance_m: f64,
    /// Available sell order.
    pub order: SellOrder,
}

/// Network of radio [`TradeBeacon`]s bridging regional [`MarketTerminal`]s within signal range.
#[derive(Debug, Default)]
pub struct TradeBeaconNetwork {
    beacons: FxHashMap<u64, TradeBeacon>,
}

impl TradeBeaconNetwork {
    /// Registers or replaces a [`TradeBeacon`].
    pub fn register(&mut self, beacon: TradeBeacon) -> Option<TradeBeacon> {
        self.beacons.insert(beacon.id, beacon)
    }

    /// Borrows a registered beacon by ID.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<&TradeBeacon> {
        self.beacons.get(&id)
    }

    /// Mutably borrows a registered beacon by ID.
    pub fn get_mut(&mut self, id: u64) -> Option<&mut TradeBeacon> {
        self.beacons.get_mut(&id)
    }

    /// Synchronizes power satisfaction across all beacons on `network.id`.
    pub fn sync_power(&mut self, network: &PowerNetwork) {
        for beacon in self.beacons.values_mut() {
            beacon.sync_power(network);
        }
    }

    /// Discovers all remote sell orders relayed to `local_beacon_id` from other powered beacons
    /// within signal range whose linked terminal is powered and accessible to `viewer`.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError::NotFound`] or [`TradeError::TerminalUnpowered`] if the local beacon
    /// is missing or unpowered.
    pub fn discover_remote_listings(
        &self,
        local_beacon_id: u64,
        terminals: &FxHashMap<u64, MarketTerminal>,
        viewer: PlayerId,
        viewer_guild: Option<u64>,
    ) -> Result<Vec<RelayedListing>, TradeError> {
        let local = self
            .beacons
            .get(&local_beacon_id)
            .ok_or(TradeError::NotFound)?;
        if !local.is_powered() {
            return Err(TradeError::TerminalUnpowered);
        }

        let mut listings = Vec::new();
        let mut remote_ids: Vec<u64> = self.beacons.keys().copied().collect();
        remote_ids.sort_unstable();

        for remote_id in remote_ids {
            if remote_id == local_beacon_id {
                continue;
            }
            let remote = self.beacons[&remote_id];
            if !remote.is_powered() {
                continue;
            }
            let dist = local.distance_to(&remote);
            if dist > remote.signal_range_m || dist > local.signal_range_m {
                continue;
            }
            let Some(terminal) = terminals.get(&remote.terminal_id) else {
                continue;
            };
            if !terminal.is_powered() || !terminal.territory.can_access(viewer, viewer_guild) {
                continue;
            }
            for &order in terminal.sell_orders() {
                listings.push(RelayedListing {
                    source_beacon_id: remote.id,
                    source_terminal_id: terminal.id,
                    distance_m: dist,
                    order,
                });
            }
        }
        Ok(listings)
    }

    /// Atomically fulfills a remote sell order relayed across two powered, mutually in-range
    /// radio trade beacons.
    ///
    /// # Errors
    ///
    /// Returns [`TradeError`] if either beacon is unpowered, out of radio range, territory access
    /// is denied, or atomic payment/inventory transfer fails.
    #[allow(clippy::too_many_arguments)]
    pub fn fulfill_relayed_sell_order(
        &self,
        local_beacon_id: u64,
        remote_beacon_id: u64,
        order_id: u64,
        buyer: PlayerId,
        buyer_guild: Option<u64>,
        buyer_inv: &mut Inventory,
        terminals: &mut FxHashMap<u64, MarketTerminal>,
        items: &ItemRegistry,
        current_tick: u64,
    ) -> Result<TradeLogEntry, TradeError> {
        let local = self
            .beacons
            .get(&local_beacon_id)
            .ok_or(TradeError::NotFound)?;
        let remote = self
            .beacons
            .get(&remote_beacon_id)
            .ok_or(TradeError::NotFound)?;
        if !local.is_powered() || !remote.is_powered() {
            return Err(TradeError::TerminalUnpowered);
        }
        let dist = local.distance_to(remote);
        if dist > local.signal_range_m || dist > remote.signal_range_m {
            return Err(TradeError::OutOfRadioRange);
        }

        let terminal = terminals
            .get_mut(&remote.terminal_id)
            .ok_or(TradeError::NotFound)?;
        terminal.fulfill_sell_order(
            order_id,
            buyer,
            buyer_guild,
            buyer_inv,
            items,
            Some(TradeAuditKind::RadioBeaconRelay {
                local_beacon_id,
                remote_beacon_id,
                remote_terminal_id: terminal.id,
            }),
            current_tick,
        )
    }
}

/// Checks whether `inventory` currently contains at least the aggregated counts of `stacks`.
fn inventory_has_stacks(inventory: &Inventory, stacks: &[ItemStack]) -> bool {
    let mut required = FxHashMap::<ItemId, u32>::default();
    for stack in stacks {
        *required.entry(stack.item).or_insert(0) += u32::from(stack.count);
    }
    required
        .into_iter()
        .all(|(item, need)| u32::from(inventory.count_item(item)) >= need)
}

/// Extracts every stack in `stacks` from `inventory`, returning `false` if any unit was missing.
fn extract_exact_stacks(inventory: &mut Inventory, stacks: &[ItemStack]) -> bool {
    for stack in stacks {
        let extracted = inventory.extract_item(stack.item, stack.count);
        if extracted != stack.count {
            return false;
        }
    }
    true
}

/// Inserts every stack in `stacks` into `inventory`, returning `false` if any item overflowed.
fn insert_all_stacks(
    inventory: &mut Inventory,
    items: &ItemRegistry,
    stacks: &[ItemStack],
) -> bool {
    for &stack in stacks {
        if inventory.insert_stack(items, stack).is_some() {
            return false;
        }
    }
    true
}
