use std::time::Duration;

pub const CHAT_HISTORY_VISIBLE_DURATION: Duration = Duration::from_secs(5);
pub const CHAT_HISTORY_FADE_DURATION: Duration = Duration::from_secs(1);
pub const CHAT_HISTORY_CLOSED_LIMIT: usize = 4;
pub const TOAST_VISIBLE_DURATION: Duration = Duration::from_secs(5);
pub const TOAST_FADE_DURATION: Duration = Duration::from_secs(1);

pub fn fade_window_alpha(
    elapsed: Duration,
    fade_duration: Duration,
    visible_duration: Duration,
) -> u8 {
    assert!(
        fade_duration <= visible_duration,
        "fade duration cannot exceed visible duration"
    );
    if elapsed >= visible_duration {
        return 0;
    }
    let fade_start = visible_duration
        .checked_sub(fade_duration)
        .expect("fade duration cannot exceed visible duration");
    if elapsed <= fade_start {
        return u8::MAX;
    }
    let remaining = visible_duration
        .checked_sub(elapsed)
        .expect("elapsed is less than visible duration");
    let alpha = (remaining.as_secs_f32() / fade_duration.as_secs_f32() * 255.0)
        .round()
        .clamp(0.0, 255.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        alpha as u8
    }
}

pub fn chat_message_alpha(elapsed: Duration, chat_open: bool) -> u8 {
    if chat_open {
        return u8::MAX;
    }
    fade_window_alpha(
        elapsed,
        CHAT_HISTORY_FADE_DURATION,
        CHAT_HISTORY_VISIBLE_DURATION,
    )
}

pub fn toast_alpha(elapsed: Duration) -> u8 {
    fade_window_alpha(elapsed, TOAST_FADE_DURATION, TOAST_VISIBLE_DURATION)
}

pub fn visible_chat_history_start(chat_message_ages: &[Duration], chat_open: bool) -> usize {
    if chat_open {
        return 0;
    }
    let recent_start = chat_message_ages
        .iter()
        .position(|elapsed| *elapsed < CHAT_HISTORY_VISIBLE_DURATION)
        .unwrap_or(chat_message_ages.len());
    recent_start.max(
        chat_message_ages
            .len()
            .saturating_sub(CHAT_HISTORY_CLOSED_LIMIT),
    )
}

#[cfg(test)]
mod tests {
    use super::{chat_message_alpha, fade_window_alpha, visible_chat_history_start};
    use std::time::Duration;

    #[test]
    fn closed_chat_history_fades_out_after_visibility_window() {
        assert_eq!(chat_message_alpha(Duration::from_secs(1), false), u8::MAX);
        assert!(chat_message_alpha(Duration::from_millis(4_500), false) < u8::MAX);
        assert_eq!(chat_message_alpha(Duration::from_secs(5), false), 0);
        assert_eq!(chat_message_alpha(Duration::from_secs(5), true), u8::MAX);
    }

    #[test]
    fn closed_chat_history_skips_expired_messages() {
        let ages = [
            Duration::from_secs(8),
            Duration::from_secs(7),
            Duration::from_secs(6),
            Duration::from_secs(2),
            Duration::from_secs(1),
        ];
        assert_eq!(visible_chat_history_start(&ages, false), 3);
    }

    #[test]
    fn open_chat_history_keeps_full_history_for_scrolling() {
        let ages = [Duration::from_secs(10); 12];
        assert_eq!(visible_chat_history_start(&ages, true), 0);
    }

    #[test]
    fn fade_window_alpha_drops_to_zero_after_window() {
        assert_eq!(
            fade_window_alpha(
                Duration::from_secs(1),
                Duration::from_secs(1),
                Duration::from_secs(5)
            ),
            u8::MAX
        );
        assert!(
            fade_window_alpha(
                Duration::from_millis(4_500),
                Duration::from_secs(1),
                Duration::from_secs(5)
            ) < u8::MAX
        );
        assert_eq!(
            fade_window_alpha(
                Duration::from_secs(5),
                Duration::from_secs(1),
                Duration::from_secs(5)
            ),
            0
        );
    }
}
