//! Compile-time soundtrack score bundler.
//!
//! Parses all 12 built-in `assets/audio/scores/*.toml` compositions at build
//! time and emits pure `const` Rust `StaticScore` structs into
//! `$OUT_DIR/compiled_scores.rs` so the game binary ships pre-parsed structs
//! with zero runtime TOML parsing.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

const SCORE_MATRIX: [[&str; 2]; 6] = [
    ["peaceful_01.toml", "peaceful_02.toml"],
    ["underground_01.toml", "underground_02.toml"],
    ["space_01.toml", "space_02.toml"],
    ["combat_01.toml", "combat_02.toml"],
    ["industrial_01.toml", "industrial_02.toml"],
    ["discovery_01.toml", "discovery_02.toml"],
];

fn main() {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"));
    let scores_dir = manifest_dir.join("../assets/audio/scores");
    println!("cargo:rerun-if-changed=build.rs");

    let mut out = String::from(
        "const COMPILED_SCORES: [[crate::midi::StaticScore; VARIANTS_PER_CONTEXT]; 6] = [\n",
    );
    for pair in SCORE_MATRIX {
        out.push_str("    [\n");
        for file_name in pair {
            let path = scores_dir.join(file_name);
            println!("cargo:rerun-if-changed={}", path.display());
            let source = fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
            let value: toml::Value = toml::from_str(&source)
                .unwrap_or_else(|err| panic!("failed to parse {}: {err}", path.display()));
            let table = value
                .as_table()
                .unwrap_or_else(|| panic!("{} root must be a TOML table", path.display()));
            emit_score(&mut out, file_name, table);
        }
        out.push_str("    ],\n");
    }
    out.push_str("];\n");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    fs::write(out_dir.join("compiled_scores.rs"), out).expect("write compiled_scores.rs");
}

fn emit_score(out: &mut String, file_name: &str, table: &toml::map::Map<String, toml::Value>) {
    let id = req_str(table, "id", file_name);
    let title = req_str(table, "title", file_name);
    let context = context_variant(req_str(table, "context", file_name), file_name);
    let variant = opt_u64(table, "variant", 0);
    let bpm = req_f32(table, "bpm", file_name);
    let (ts_num, ts_den) = match table.get("time_signature") {
        Some(toml::Value::Array(arr)) if arr.len() == 2 => (
            val_u8(&arr[0], "time_signature[0]", file_name),
            val_u8(&arr[1], "time_signature[1]", file_name),
        ),
        None => (4, 4),
        _ => panic!("{file_name}: time_signature must be [numerator, denominator]"),
    };
    let key = table
        .get("key")
        .and_then(toml::Value::as_str)
        .unwrap_or("D Lydian");
    let bars = u16::try_from(req_u64(table, "bars", file_name))
        .unwrap_or_else(|_| panic!("{file_name}: bars out of u16 range"));

    let reverb_mix = opt_f32(table, "reverb_mix", 0.34);
    let reverb_decay = opt_f32(table, "reverb_decay", 0.82);
    let reverb_damping = opt_f32(table, "reverb_damping", 0.35);
    let delay_mix = opt_f32(table, "delay_mix", 0.16);
    let delay_beats = opt_f32(table, "delay_beats", 0.75);
    let delay_feedback = opt_f32(table, "delay_feedback", 0.36);
    let master_gain = opt_f32(table, "master_gain", 0.92);

    let tracks = table
        .get("tracks")
        .and_then(toml::Value::as_array)
        .unwrap_or_else(|| panic!("{file_name}: missing [[tracks]] array"));

    let _ = writeln!(out, "        crate::midi::StaticScore {{");
    let _ = writeln!(out, "            id: {id:?},");
    let _ = writeln!(out, "            title: {title:?},");
    let _ = writeln!(
        out,
        "            context: crate::music::MusicContext::{context},"
    );
    let _ = writeln!(out, "            variant: {variant}_usize,");
    let _ = writeln!(out, "            bpm: {},", fmt_f32(bpm));
    let _ = writeln!(
        out,
        "            time_signature: crate::midi::TimeSignature {{ numerator: {ts_num}, denominator: {ts_den} }},"
    );
    let _ = writeln!(out, "            key: {key:?},");
    let _ = writeln!(out, "            bars: {bars},");
    let _ = writeln!(
        out,
        "            mix: crate::midi::ScoreMixConfig {{ reverb_mix: {}, reverb_decay: {}, reverb_damping: {}, delay_mix: {}, delay_beats: {}, delay_feedback: {}, master_gain: {} }},",
        fmt_f32(reverb_mix),
        fmt_f32(reverb_decay),
        fmt_f32(reverb_damping),
        fmt_f32(delay_mix),
        fmt_f32(delay_beats),
        fmt_f32(delay_feedback),
        fmt_f32(master_gain),
    );
    out.push_str("            tracks: &[\n");

    let mut next_auto_channel: u8 = 0;
    for (track_idx, entry) in tracks.iter().enumerate() {
        let track = entry
            .as_table()
            .unwrap_or_else(|| panic!("{file_name}: tracks[{track_idx}] must be a table"));
        emit_track(out, file_name, track, &mut next_auto_channel);
    }

    out.push_str("            ],\n");
    out.push_str("        },\n");
}

fn emit_track(
    out: &mut String,
    file_name: &str,
    track: &toml::map::Map<String, toml::Value>,
    next_auto_channel: &mut u8,
) {
    if *next_auto_channel == 9 {
        *next_auto_channel = 10;
    }
    let name = req_str(track, "name", file_name);
    let inst_name = req_str(track, "instrument", file_name);
    let (inst_variant, default_program, is_percussion) = patch_info(inst_name, file_name);
    let channel = track.get("channel").map_or_else(
        || {
            if is_percussion {
                9
            } else {
                (*next_auto_channel).min(15)
            }
        },
        |v| val_u8(v, "tracks.channel", file_name),
    );
    if channel != 9 {
        *next_auto_channel = next_auto_channel.saturating_add(1);
    }
    let program = track
        .get("program")
        .map_or(default_program, |v| val_u8(v, "tracks.program", file_name));
    let volume = opt_f32(track, "volume", 0.85);
    let pan = opt_f32(track, "pan", 0.0);
    let reverb_send = opt_f32(track, "reverb_send", 0.35);
    let delay_send = opt_f32(track, "delay_send", 0.15);
    let humanize_ms = opt_f32(track, "humanize_ms", 0.0);

    let _ = writeln!(out, "                crate::midi::StaticScoreTrack {{");
    let _ = writeln!(out, "                    name: {name:?},");
    let _ = writeln!(
        out,
        "                    instrument: crate::midi::InstrumentPatch::{inst_variant},"
    );
    let _ = writeln!(out, "                    channel: {channel},");
    let _ = writeln!(out, "                    program: {program},");
    let _ = writeln!(out, "                    volume: {},", fmt_f32(volume));
    let _ = writeln!(out, "                    pan: {},", fmt_f32(pan));
    let _ = writeln!(
        out,
        "                    reverb_send: {},",
        fmt_f32(reverb_send)
    );
    let _ = writeln!(
        out,
        "                    delay_send: {},",
        fmt_f32(delay_send)
    );
    let _ = writeln!(
        out,
        "                    humanize_ms: {},",
        fmt_f32(humanize_ms)
    );

    emit_curve(out, "expression", track.get("expression"), file_name);
    emit_curve(out, "filter_swell", track.get("filter_swell"), file_name);
    emit_notes(out, track.get("notes"), file_name);
    out.push_str("                },\n");
}

fn emit_curve(out: &mut String, field: &str, value: Option<&toml::Value>, file_name: &str) {
    let _ = write!(out, "                    {field}: &[");
    if let Some(arr) = value.and_then(toml::Value::as_array) {
        for point in arr {
            let pair = point
                .as_array()
                .unwrap_or_else(|| panic!("{file_name}: {field} entry must be [beat, value]"));
            assert_eq!(
                pair.len(),
                2,
                "{file_name}: {field} entry must have 2 elements"
            );
            let beat = val_f32(&pair[0], field, file_name);
            let val = val_f32(&pair[1], field, file_name);
            let _ = write!(
                out,
                "crate::midi::ControlPoint {{ beat: {}, value: {} }}, ",
                fmt_f32(beat),
                fmt_f32(val)
            );
        }
    }
    out.push_str("],\n");
}

fn emit_notes(out: &mut String, value: Option<&toml::Value>, file_name: &str) {
    out.push_str("                    notes: &[\n");
    let mut notes = Vec::new();
    if let Some(arr) = value.and_then(toml::Value::as_array) {
        for note in arr {
            let tuple = note
                .as_array()
                .unwrap_or_else(|| panic!("{file_name}: note must be an array"));
            assert!(
                tuple.len() == 4 || tuple.len() == 5,
                "{file_name}: note tuple must have 4 or 5 elements"
            );
            let pitch = match &tuple[0] {
                toml::Value::String(s) => parse_pitch(s, file_name),
                toml::Value::Integer(n) => u8::try_from(*n)
                    .ok()
                    .filter(|&p| p <= 127)
                    .unwrap_or_else(|| panic!("{file_name}: invalid MIDI pitch {n}")),
                _ => panic!("{file_name}: note pitch must be string or int"),
            };
            let start_beat = val_f32(&tuple[1], "notes.start_beat", file_name);
            let duration_beats = val_f32(&tuple[2], "notes.duration_beats", file_name);
            let velocity = val_u8(&tuple[3], "notes.velocity", file_name);
            let micro_offset_ms = if tuple.len() == 5 {
                val_f32(&tuple[4], "notes.micro_offset_ms", file_name)
            } else {
                0.0
            };
            notes.push((pitch, start_beat, duration_beats, velocity, micro_offset_ms));
        }
    }
    notes.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    for (pitch, start_beat, duration_beats, velocity, micro_offset_ms) in notes {
        let _ = writeln!(
            out,
            "                        crate::midi::NoteEvent {{ pitch: {pitch}, start_beat: {}, duration_beats: {}, velocity: {velocity}, micro_offset_ms: {} }},",
            fmt_f32(start_beat),
            fmt_f32(duration_beats),
            fmt_f32(micro_offset_ms),
        );
    }
    out.push_str("                    ],\n");
}

fn context_variant(name: &str, file_name: &str) -> &'static str {
    match name {
        "peaceful" => "Peaceful",
        "underground" => "Underground",
        "space" => "Space",
        "combat" => "Combat",
        "industrial" => "Industrial",
        "discovery" => "Discovery",
        other => panic!("{file_name}: unknown context '{other}'"),
    }
}

fn patch_info(name: &str, file_name: &str) -> (&'static str, u8, bool) {
    match name {
        "felt_piano" => ("FeltPiano", 0, false),
        "electric_piano" => ("ElectricPiano", 4, false),
        "analog_pad" => ("AnalogPad", 89, false),
        "crystalline_bell" => ("CrystallineBell", 10, false),
        "celesta" => ("Celesta", 8, false),
        "plucked_harp" => ("PluckedHarp", 46, false),
        "deep_sub_bass" => ("DeepSubBass", 39, false),
        "synth_bass" => ("SynthBass", 38, false),
        "cinematic_brass" => ("CinematicBrass", 61, false),
        "percussion" => ("Percussion", 0, true),
        other => panic!("{file_name}: unknown instrument patch '{other}'"),
    }
}

fn parse_pitch(token: &str, file_name: &str) -> u8 {
    let trimmed = token.trim();
    if let Ok(num) = trimmed.parse::<u8>() {
        assert!(num <= 127, "{file_name}: pitch {num} > 127");
        return num;
    }
    let drum_pitch = match trimmed.to_ascii_lowercase().as_str() {
        "kick" | "bd" => Some(36),
        "rim" | "sidestick" => Some(37),
        "snare" | "sd" => Some(38),
        "clap" => Some(39),
        "tom_low" | "taiko" => Some(41),
        "hat_closed" | "ch" => Some(42),
        "tom_mid" => Some(45),
        "hat_open" | "oh" => Some(46),
        "tom_high" => Some(48),
        "crash" => Some(49),
        "ride" => Some(51),
        "shaker" => Some(70),
        _ => None,
    };
    if let Some(p) = drum_pitch {
        return p;
    }
    let bytes = trimmed.as_bytes();
    assert!(bytes.len() >= 2, "{file_name}: invalid note '{trimmed}'");
    let base: i16 = match bytes[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => panic!("{file_name}: invalid note letter '{trimmed}'"),
    };
    let (accidental, oct_start): (i16, usize) = match bytes[1] {
        b'#' => (1, 2),
        b'b' => (-1, 2),
        _ => (0, 1),
    };
    let octave: i16 = trimmed[oct_start..]
        .parse()
        .unwrap_or_else(|_| panic!("{file_name}: invalid octave in '{trimmed}'"));
    let midi = (octave + 1) * 12 + base + accidental;
    u8::try_from(midi)
        .ok()
        .filter(|&p| p <= 127)
        .unwrap_or_else(|| panic!("{file_name}: note '{trimmed}' -> MIDI {midi} out of range"))
}

fn req_str<'a>(
    table: &'a toml::map::Map<String, toml::Value>,
    key: &str,
    file_name: &str,
) -> &'a str {
    table
        .get(key)
        .and_then(toml::Value::as_str)
        .unwrap_or_else(|| panic!("{file_name}: missing string field '{key}'"))
}

fn req_u64(table: &toml::map::Map<String, toml::Value>, key: &str, file_name: &str) -> u64 {
    table
        .get(key)
        .and_then(toml::Value::as_integer)
        .and_then(|v| u64::try_from(v).ok())
        .unwrap_or_else(|| panic!("{file_name}: missing integer field '{key}'"))
}

fn opt_u64(table: &toml::map::Map<String, toml::Value>, key: &str, default: u64) -> u64 {
    table
        .get(key)
        .and_then(toml::Value::as_integer)
        .and_then(|v| u64::try_from(v).ok())
        .unwrap_or(default)
}

fn req_f32(table: &toml::map::Map<String, toml::Value>, key: &str, file_name: &str) -> f32 {
    let val = table
        .get(key)
        .unwrap_or_else(|| panic!("{file_name}: missing numeric field '{key}'"));
    val_f32(val, key, file_name)
}

fn opt_f32(table: &toml::map::Map<String, toml::Value>, key: &str, default: f32) -> f32 {
    table.get(key).map_or(default, |val| val_f32(val, key, key))
}

#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn val_f32(val: &toml::Value, field: &str, file_name: &str) -> f32 {
    match val {
        toml::Value::Float(f) => *f as f32,
        toml::Value::Integer(i) => *i as f32,
        _ => panic!("{file_name}: field '{field}' must be numeric"),
    }
}

fn val_u8(val: &toml::Value, field: &str, file_name: &str) -> u8 {
    val.as_integer()
        .and_then(|v| u8::try_from(v).ok())
        .unwrap_or_else(|| panic!("{file_name}: field '{field}' must be u8"))
}

fn fmt_f32(value: f32) -> String {
    let s = format!("{value:?}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}_f32")
    } else {
        format!("{s}.0_f32")
    }
}
