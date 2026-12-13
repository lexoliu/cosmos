//! Renders all 12 Cosmos original soundtrack pieces to Standard MIDI (`.mid`) and 48 kHz
//! stereo `.wav` files for multimodal auditioning and verification.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use cosmos_audio::midi::{decode_smf, encode_smf};
use cosmos_audio::music::all_soundtrack_scores;
use cosmos_audio::synth::{RenderConfig, encode_wav_i16, render_score};

fn main() -> ExitCode {
    let out_dir = env::args()
        .nth(1)
        .map_or_else(|| PathBuf::from("soundtrack_out"), PathBuf::from);
    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!(
            "failed to create output directory {}: {err}",
            out_dir.display()
        );
        return ExitCode::FAILURE;
    }

    let scores = match all_soundtrack_scores() {
        Ok(s) => s,
        Err(err) => {
            eprintln!("failed to load soundtrack scores: {err}");
            return ExitCode::FAILURE;
        }
    };

    let config = RenderConfig::default();
    println!(
        "{:<15} {:<20} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>8}",
        "ID", "TITLE", "BPM", "DUR(s)", "NOTES", "PEAK", "RMS", "SEAM", "TIME(ms)"
    );
    println!("{}", "-".repeat(92));

    for score in &scores {
        let t0 = Instant::now();
        let midi_bytes = match encode_smf(score) {
            Ok(bytes) => bytes,
            Err(err) => {
                eprintln!("failed to encode SMF for {}: {err}", score.id);
                return ExitCode::FAILURE;
            }
        };
        if let Err(err) = decode_smf(&midi_bytes) {
            eprintln!("SMF round-trip decode failed for {}: {err}", score.id);
            return ExitCode::FAILURE;
        }

        let rendered = render_score(score, config);
        let wav_bytes = encode_wav_i16(&rendered.frames, rendered.sample_rate);

        let mid_path = out_dir.join(format!("{}.mid", score.id));
        let wav_path = out_dir.join(format!("{}.wav", score.id));
        if let Err(err) = fs::write(&mid_path, &midi_bytes) {
            eprintln!("failed to write {}: {err}", mid_path.display());
            return ExitCode::FAILURE;
        }
        if let Err(err) = fs::write(&wav_path, &wav_bytes) {
            eprintln!("failed to write {}: {err}", wav_path.display());
            return ExitCode::FAILURE;
        }

        let elapsed_ms = t0.elapsed().as_millis();
        println!(
            "{:<15} {:<20} {:>6.1} {:>6.1} {:>6} {:>6.3} {:>6.3} {:>7.4} {:>8}",
            score.id,
            score.title,
            score.bpm,
            score.duration_seconds(),
            score.total_notes(),
            rendered.peak,
            rendered.rms,
            rendered.seam_delta,
            elapsed_ms
        );
    }

    println!(
        "\nExported {} scores (.mid + 48kHz .wav) to {}",
        scores.len(),
        out_dir.display()
    );
    ExitCode::SUCCESS
}
