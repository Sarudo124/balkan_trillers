mod synth;

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use synth::{Note, Rng, Sound, SR};

const HELP: &str = "Usage: generate_data.sh -training_data N -test_data M\n\nBoth counts are required nonnegative integers. Writes new data/training and\ndata/test datasets; refuses either existing split. No existing data is replaced.";
const ORNAMENTS: [&str; 4] = ["PRALL", "MORDENT", "TRILL", "TRILL_UD"];
/// Number of classes: 13 ornament variants + plain note.
const N_CLASSES: usize = 14;
/// (ornament index, semitones up, semitones down)
const VARIANTS: [(Option<usize>, u8, u8); N_CLASSES] = [
    (Some(0), 1, 0),
    (Some(0), 2, 0),
    (Some(0), 3, 0),
    (Some(1), 0, 1),
    (Some(1), 0, 2),
    (Some(2), 1, 0),
    (Some(2), 2, 0),
    (Some(3), 1, 1),
    (Some(3), 1, 2),
    (Some(3), 2, 1),
    (Some(3), 2, 2),
    (Some(3), 3, 1),
    (Some(3), 3, 2),
    (None, 0, 0),
];
/// Index of the plain (unornamented) variant.
const PLAIN: usize = N_CLASSES - 1;
/// Treble range of a 120-bass accordion: F3..A6.
const KEYBOARD: (usize, usize) = (53, 93);
/// Silence before the first note (s).
const START: f64 = 0.2;
/// AT_x tokens: event starts x ms after the clip start, 50 ms grid.
const AT_STEP_MS: u32 = 50;
const AT_MAX_MS: u32 = 5000;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn parse_args(args: &[String]) -> io::Result<Option<(usize, usize)>> {
    if args == ["--help"] {
        return Ok(None);
    }
    let mut training = None;
    let mut test = None;
    let mut i = 0;
    while i < args.len() {
        let slot = match args[i].as_str() {
            "-training_data" => &mut training,
            "-test_data" => &mut test,
            other => return Err(invalid(format!("unknown argument: {other}"))),
        };
        if slot.is_some() {
            return Err(invalid(format!("repeated flag: {}", args[i])));
        }
        let text = args.get(i + 1).ok_or_else(|| invalid("missing count"))?;
        if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid(format!("invalid nonnegative count: {text}")));
        }
        *slot = Some(
            text.parse::<usize>()
                .map_err(|_| invalid("count exceeds platform limit"))?,
        );
        i += 2;
    }
    Ok(Some((
        training.ok_or_else(|| invalid("missing -training_data"))?,
        test.ok_or_else(|| invalid("missing -test_data"))?,
    )))
}

fn pitch(midi: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    format!("{}{}", NAMES[midi as usize % 12], midi as i32 / 12 - 1)
}

fn vocab() -> Vec<String> {
    let mut result: Vec<String> = ["<pad>", "<bos>", "<eos>", "REST"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    result.extend(ORNAMENTS.iter().map(|s| format!("ORN_{s}")));
    result.extend((48..=96).map(|m| format!("NOTE_{}", pitch(m))));
    result.extend((1..=3).map(|i| format!("UP_{i}")));
    result.extend((1..=2).map(|i| format!("DOWN_{i}")));
    result.extend((0..=AT_MAX_MS / AT_STEP_MS).map(|i| format!("AT_{}", i * AT_STEP_MS)));
    result
}

fn at_ms(seconds: f64) -> u32 {
    // Match Python round(seconds * 1000 / 50), including exact ties to even.
    let value = seconds * 1000.0 / AT_STEP_MS as f64;
    let lower = value.floor();
    let fraction = value - lower;
    let rounded = if fraction > 0.5 || (fraction == 0.5 && lower as u32 % 2 != 0) {
        lower + 1.0
    } else {
        lower
    };
    assert!(
        seconds.is_finite() && (0.0..=(AT_MAX_MS / AT_STEP_MS) as f64).contains(&rounded),
        "onset outside vocabulary"
    );
    rounded as u32 * AT_STEP_MS
}

fn at_token(seconds: f64) -> String {
    format!("AT_{}", at_ms(seconds))
}

#[derive(Debug)]
struct Event {
    midi: Option<u8>,
    duration: f64,
    variant: usize,
    fast: Vec<f64>,
}

fn pattern(variant: usize) -> &'static [i8] {
    match VARIANTS[variant].0 {
        Some(0) => &[0, 1, 0],
        Some(1) => &[0, -1, 0],
        Some(2) => &[0, 1, 0, 1, 0],
        Some(3) => &[0, 1, 0, -1, 0],
        None => &[0],
        _ => unreachable!(),
    }
}

fn expand(score: &[Event]) -> Vec<Note> {
    let mut notes = Vec::with_capacity(7);
    let mut onset = START;
    for event in score {
        if let Some(midi) = event.midi {
            let (_, up, down) = VARIANTS[event.variant];
            let symbols = pattern(event.variant);
            assert_eq!(event.fast.len(), symbols.len() - 1);
            let sustain = event.duration - event.fast.iter().sum::<f64>();
            assert!(sustain > 0.0);
            let mut t = onset;
            for (i, &symbol) in symbols.iter().enumerate() {
                let duration = if i == symbols.len() - 1 {
                    sustain
                } else {
                    event.fast[i]
                };
                assert!(duration > 0.0);
                let offset = match symbol {
                    1 => up as i16,
                    -1 => -(down as i16),
                    _ => 0,
                };
                notes.push(Note {
                    midi: (midi as i16 + offset) as u8,
                    onset: t,
                    duration,
                });
                t += duration;
            }
        }
        onset += event.duration;
    }
    notes
}

/// Format B: `AT_x` (absolute start in ms) before every event, a final `AT_x`
/// marks the end of the last event, e.g.
/// `<bos> AT_200 NOTE_G5 AT_600 ORN_TRILL NOTE_A5 UP_2 AT_1200 <eos>`.
fn tokens(score: &[Event]) -> String {
    let mut result = vec!["<bos>".to_string()];
    let mut onset = START;
    let mut last: Option<u32> = None;
    let mut push_at = |result: &mut Vec<String>, seconds: f64| {
        let ms = at_ms(seconds);
        assert!(last.map_or(true, |l| ms > l), "two events share one AT_ slot");
        last = Some(ms);
        result.push(format!("AT_{ms}"));
    };
    for event in score {
        push_at(&mut result, onset);
        if let Some(midi) = event.midi {
            let (ornament, up, down) = VARIANTS[event.variant];
            if let Some(index) = ornament {
                result.push(format!("ORN_{}", ORNAMENTS[index]));
            }
            result.push(format!("NOTE_{}", pitch(midi)));
            if up != 0 {
                result.push(format!("UP_{up}"));
            }
            if down != 0 {
                result.push(format!("DOWN_{down}"));
            }
        } else {
            result.push("REST".to_string());
        }
        onset += event.duration;
    }
    push_at(&mut result, onset);
    result.push("<eos>".to_string());
    result.join(" ")
}

fn schedule(rng: &mut Rng) -> [usize; N_CLASSES] {
    let mut classes = std::array::from_fn(|i| i);
    for i in (1..classes.len()).rev() {
        let j = rng.int(0, i + 1);
        classes.swap(i, j);
    }
    classes
}

fn make_score(variant: usize, rng: &mut Rng) -> (Vec<Event>, usize, Sound) {
    let bpm = rng.int(70, 160);
    let sixteenth = 15.0 / bpm as f64;
    // Context notes (±4) and auxiliaries (≤3) stay on the keyboard.
    let midi = rng.int(KEYBOARD.0 + 4, KEYBOARD.1 - 4 + 1) as u8;
    let mut duration = [4.0, 6.0, 8.0][rng.int(0, 3)] * sixteenth;
    let base = rng.uniform(0.04, 0.09);
    let fast: Vec<f64> = (0..pattern(variant).len() - 1)
        .map(|_| base * rng.uniform(0.6, 1.4))
        .collect();
    let needed = fast.iter().sum::<f64>() / 0.8;
    if needed > duration {
        duration = (needed / sixteenth).ceil() * sixteenth;
    }
    let mut score = Vec::with_capacity(5);
    // Nonzero offsets keep contiguous context notes acoustically distinguishable.
    let offsets = [-4i16, -3, -2, -1, 1, 2, 3, 4];
    score.push(Event {
        midi: Some((midi as i16 + offsets[rng.int(0, 8)]) as u8),
        duration: [2.0, 4.0][rng.int(0, 2)] * sixteenth,
        variant: PLAIN,
        fast: Vec::new(),
    });
    if rng.uniform(0.0, 1.0) < 0.3 {
        score.push(Event {
            midi: None,
            duration: rng.uniform(0.05, 0.4),
            variant: PLAIN,
            fast: Vec::new(),
        });
    }
    score.push(Event {
        midi: Some(midi),
        duration,
        variant,
        fast,
    });
    if rng.uniform(0.0, 1.0) < 0.3 {
        score.push(Event {
            midi: None,
            duration: rng.uniform(0.05, 0.4),
            variant: PLAIN,
            fast: Vec::new(),
        });
    }
    score.push(Event {
        midi: Some((midi as i16 + offsets[rng.int(0, 8)]) as u8),
        duration: [2.0, 4.0][rng.int(0, 2)] * sixteenth,
        variant: PLAIN,
        fast: Vec::new(),
    });
    let reeds_cents = if rng.uniform(0.0, 1.0) < 0.3 {
        vec![0.0]
    } else {
        vec![0.0, -rng.uniform(5.0, 20.0), rng.uniform(5.0, 20.0)]
    };
    let sound = Sound {
        reeds_cents,
        brightness: rng.uniform(0.8, 1.5),
        tuning_cents: rng.uniform(-20.0, 20.0),
    };
    (score, bpm, sound)
}

fn write_wav(path: &Path, samples: &[f32]) -> io::Result<()> {
    let bytes = samples
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n <= u32::MAX - 36)
        .ok_or_else(|| invalid("WAV exceeds RIFF limit"))?;
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + bytes).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&16u32.to_le_bytes())?;
    out.write_all(&1u16.to_le_bytes())?;
    out.write_all(&1u16.to_le_bytes())?;
    out.write_all(&SR.to_le_bytes())?;
    out.write_all(&(SR * 2).to_le_bytes())?;
    out.write_all(&2u16.to_le_bytes())?;
    out.write_all(&16u16.to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&bytes.to_le_bytes())?;
    for &sample in samples {
        if !sample.is_finite() {
            return Err(invalid("nonfinite audio sample"));
        }
        let pcm = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.write_all(&pcm.to_le_bytes())?;
    }
    out.flush()
}

fn write_label(
    out: &mut impl Write,
    id: usize,
    score: &[Event],
    bpm: usize,
    notes: &[Note],
    sound: &Sound,
) -> io::Result<()> {
    // All strings originate from fixed tokens, MIDI names, and integer IDs, never user input.
    write!(out, "{{\"id\":\"{id:05}\",\"wav\":\"wav/{id:05}.wav\",\"tokens\":\"{}\",\"bpm\":{bpm},\"played_notes\":[", tokens(score))?;
    for (i, note) in notes.iter().enumerate() {
        if i != 0 {
            write!(out, ",")?;
        }
        write!(
            out,
            "{{\"pitch\":\"{}\",\"midi\":{},\"onset\":{},\"duration\":{}}}",
            pitch(note.midi),
            note.midi,
            note.onset,
            note.duration
        )?;
    }
    write!(out, "],\"sound\":{{\"reeds_cents\":[")?;
    for (i, cents) in sound.reeds_cents.iter().enumerate() {
        if i != 0 {
            write!(out, ",")?;
        }
        write!(out, "{cents}")?;
    }
    writeln!(
        out,
        "],\"brightness\":{},\"tuning_cents\":{}}},\"augmented\":true}}",
        sound.brightness, sound.tuning_cents
    )
}

fn generate_split(path: &Path, name: &str, count: usize, seed: u64) -> io::Result<()> {
    fs::create_dir(path.join("wav"))?;
    let mut vocabulary = BufWriter::new(File::create_new(path.join("vocab.txt"))?);
    for token in vocab() {
        writeln!(vocabulary, "{token}")?;
    }
    vocabulary.flush()?;
    let mut labels = BufWriter::new(File::create_new(path.join("labels.jsonl"))?);
    let mut rng = Rng::new(seed);
    let classes = schedule(&mut rng);
    for id in 0..count {
        let (score, bpm, sound) = make_score(classes[id % N_CLASSES], &mut rng);
        let notes = expand(&score);
        let mut audio = synth::render(&notes, &sound, &mut rng);
        synth::augment(&mut audio, &mut rng);
        write_wav(&path.join("wav").join(format!("{id:05}.wav")), &audio)?;
        write_label(&mut labels, id, &score, bpm, &notes, &sound)?;
        if (id + 1) % 100 == 0 {
            println!("{name}: {}/{count} written (staged)", id + 1);
        }
    }
    labels.flush()?;
    println!("{name}: {count}/{count} written (staged)");
    Ok(())
}

fn require_absent(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("refusing existing output: {}", path.display()),
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn create_stage(data: &Path, split: &str) -> io::Result<PathBuf> {
    for suffix in 0..1000 {
        let path = data.join(format!(".{split}.staging-{}-{suffix}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "cannot allocate staging directory",
    ))
}

// std::fs::rename can replace a concurrently created empty directory.
fn publish(source: &Path, destination: &Path) -> io::Result<()> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let source = CString::new(source.as_os_str().as_bytes())
            .map_err(|_| invalid("NUL in source path"))?;
        let destination = CString::new(destination.as_os_str().as_bytes())
            .map_err(|_| invalid("NUL in destination path"))?;
        #[cfg(target_os = "macos")]
        unsafe extern "C" {
            fn renamex_np(
                from: *const std::ffi::c_char,
                to: *const std::ffi::c_char,
                flags: u32,
            ) -> i32;
        }
        #[cfg(target_os = "linux")]
        unsafe extern "C" {
            fn renameat2(
                from_fd: i32,
                from: *const std::ffi::c_char,
                to_fd: i32,
                to: *const std::ffi::c_char,
                flags: u32,
            ) -> i32;
        }
        // Both calls atomically rename only if the destination is absent.
        #[cfg(target_os = "macos")]
        let status = unsafe { renamex_np(source.as_ptr(), destination.as_ptr(), 4) };
        #[cfg(target_os = "linux")]
        let status = unsafe { renameat2(-100, source.as_ptr(), -100, destination.as_ptr(), 1) };
        if status == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (source, destination);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "atomic no-overwrite publication requires macOS or Linux",
        ))
    }
}

fn run_at(root: &Path, training_count: usize, test_count: usize) -> io::Result<()> {
    let data = root.join("data");
    let training = data.join("training");
    let test = data.join("test");
    require_absent(&training)?;
    require_absent(&test)?;
    let created_data = match fs::symlink_metadata(&data) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => false,
        Ok(_) => {
            return Err(invalid(
                "data must be a real directory, not a symlink or file",
            ))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            fs::create_dir(&data)?;
            true
        }
        Err(error) => return Err(error),
    };
    let mut owned: Vec<PathBuf> = Vec::with_capacity(2);
    let result = (|| {
        let training_stage = create_stage(&data, "training")?;
        owned.push(training_stage.clone());
        let test_stage = create_stage(&data, "test")?;
        owned.push(test_stage.clone());
        generate_split(&training_stage, "training", training_count, 42)?;
        generate_split(&test_stage, "test", test_count, 43)?;
        require_absent(&training)?;
        require_absent(&test)?;
        publish(&training_stage, &training)?;
        owned[0] = training.clone();
        require_absent(&test)?;
        publish(&test_stage, &test)?;
        owned[1] = test.clone();
        Ok(())
    })();
    if result.is_err() {
        for path in owned {
            if let Err(error) = fs::remove_dir_all(&path) {
                eprintln!("cleanup failed for {}: {error}", path.display());
            }
        }
        if created_data {
            if let Err(error) = fs::remove_dir(&data) {
                eprintln!("could not remove newly created data directory: {error}");
            }
        }
    } else {
        println!("Published training: {training_count}; test: {test_count}");
    }
    result
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match parse_args(&args) {
        Ok(None) => {
            println!("{HELP}");
            return;
        }
        Ok(Some((training, test))) => run_at(Path::new("."), training, test),
        Err(error) => Err(error),
    };
    if let Err(error) = result {
        eprintln!("Generation failed: {error}\n{HELP}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn flags_are_strict_and_help_is_standard() {
        assert_eq!(
            parse_args(&args(&["-test_data", "0", "-training_data", "11"])).unwrap(),
            Some((11, 0))
        );
        assert_eq!(parse_args(&args(&["--help"])).unwrap(), None);
        for values in [
            vec![],
            vec!["-training_data", "1"],
            vec!["-training_data", "-1", "-test_data", "2"],
            vec![
                "-training_data",
                "1",
                "-training_data",
                "2",
                "-test_data",
                "2",
            ],
            vec!["-training_data", "1.5", "-test_data", "2"],
            vec!["-test_data"],
            vec!["--help", "-test_data", "2"],
            vec!["-training_data", "1", "-test_data", "2", "extra"],
        ] {
            assert!(parse_args(&args(&values)).is_err(), "{values:?}");
        }
        assert!(parse_args(&args(&[
            "-training_data",
            "999999999999999999999999999999",
            "-test_data",
            "0"
        ]))
        .is_err());
    }

    #[test]
    fn vocabulary_has_python_ids_and_conservative_coverage() {
        let vocabulary = vocab();
        assert_eq!(vocabulary.len(), 163);
        assert_eq!(
            &vocabulary[..8],
            args(&[
                "<pad>",
                "<bos>",
                "<eos>",
                "REST",
                "ORN_PRALL",
                "ORN_MORDENT",
                "ORN_TRILL",
                "ORN_TRILL_UD"
            ])
        );
        for midi in 48..=96 {
            assert_eq!(
                vocabulary[8 + midi as usize - 48],
                format!("NOTE_{}", pitch(midi))
            );
        }
        assert_eq!(
            &vocabulary[57..62],
            args(&["UP_1", "UP_2", "UP_3", "DOWN_1", "DOWN_2"])
        );
        for i in 0..=100 {
            assert_eq!(vocabulary[62 + i], format!("AT_{}", i * 50));
        }
        let mut rng = Rng::new(42);
        let mut classes = schedule(&mut rng);
        classes.sort();
        assert_eq!(classes, std::array::from_fn(|i| i));
        assert_eq!(VARIANTS.iter().filter(|v| v.0.is_some()).count(), 13);
        assert!(VARIANTS.iter().all(|v| v.1 <= 3 && v.2 <= 2));
    }

    #[test]
    fn timings_expansion_and_tokens_are_consistent() {
        assert_eq!(at_token(0.0), "AT_0");
        assert_eq!(at_token(0.125), "AT_100");
        assert_eq!(at_token(0.175), "AT_200");
        let vocabulary = vocab();
        let mut rng = Rng::new(42);
        for variant in 0..N_CLASSES {
            for _ in 0..25 {
                let (score, _, _) = make_score(variant, &mut rng);
                let notes = expand(&score);
                assert!(notes.iter().all(|n| n.duration > 0.0));
                for pair in notes.windows(2) {
                    assert_ne!(pair[0].midi, pair[1].midi);
                }
                assert!(tokens(&score)
                    .split_whitespace()
                    .all(|token| vocabulary.iter().any(|v| v == token)));
                let mut index = 0;
                let mut onset = START;
                for event in &score {
                    if event.midi.is_some() {
                        let count = pattern(event.variant).len();
                        assert!((notes[index].onset - onset).abs() < 1e-12);
                        assert!(
                            (notes[index..index + count]
                                .iter()
                                .map(|n| n.duration)
                                .sum::<f64>()
                                - event.duration)
                                .abs()
                                < 1e-12
                        );
                        index += count;
                    }
                    onset += event.duration;
                }
                let last = notes.last().unwrap();
                assert!((last.onset + last.duration - onset).abs() < 1e-12);
            }
        }
    }

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            for i in 0..1000 {
                let path = std::env::temp_dir()
                    .join(format!("balkan-generator-test-{}-{i}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("{e}"),
                }
            }
            panic!("no temporary directory available");
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn check_split(path: &Path, count: usize) {
        assert_eq!(fs::read_dir(path.join("wav")).unwrap().count(), count);
        let labels = fs::read_to_string(path.join("labels.jsonl")).unwrap();
        assert_eq!(labels.lines().count(), count);
        for (i, line) in labels.lines().enumerate() {
            assert!(line.contains(&format!("\"wav\":\"wav/{i:05}.wav\"")));
            assert!(line.contains("\"augmented\":true"));
            assert!(!line.contains("UP_3"));
            let wav = fs::read(path.join("wav").join(format!("{i:05}.wav"))).unwrap();
            assert_eq!(&wav[..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), SR);
            assert_eq!(
                wav.len() - 44,
                u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize
            );
        }
        assert_eq!(
            fs::read_to_string(path.join("vocab.txt")).unwrap(),
            vocab().join("\n") + "\n"
        );
    }

    #[test]
    fn publication_refuses_existing_empty_directory() {
        let temp = Temp::new();
        let source = temp.0.join("source");
        let destination = temp.0.join("destination");
        fs::create_dir(&source).unwrap();
        fs::write(source.join("owned"), b"source").unwrap();
        fs::create_dir(&destination).unwrap();
        assert!(publish(&source, &destination).is_err());
        assert_eq!(fs::read(source.join("owned")).unwrap(), b"source");
        assert_eq!(fs::read_dir(&destination).unwrap().count(), 0);
    }

    #[test]
    fn actual_outputs_are_exact_independent_and_never_overwritten() {
        let first = Temp::new();
        let second = Temp::new();
        run_at(&first.0, 2, 1).unwrap();
        run_at(&second.0, 0, 1).unwrap();
        check_split(&first.0.join("data/training"), 2);
        check_split(&first.0.join("data/test"), 1);
        check_split(&second.0.join("data/training"), 0);
        check_split(&second.0.join("data/test"), 1);
        for file in ["labels.jsonl", "wav/00000.wav", "vocab.txt"] {
            assert_eq!(
                fs::read(first.0.join("data/test").join(file)).unwrap(),
                fs::read(second.0.join("data/test").join(file)).unwrap()
            );
        }
        assert_ne!(
            fs::read_to_string(first.0.join("data/training/labels.jsonl"))
                .unwrap()
                .lines()
                .next(),
            fs::read_to_string(first.0.join("data/test/labels.jsonl"))
                .unwrap()
                .lines()
                .next()
        );
        let original = fs::read(first.0.join("data/test/labels.jsonl")).unwrap();
        assert!(run_at(&first.0, 1, 1).is_err());
        assert_eq!(
            fs::read(first.0.join("data/test/labels.jsonl")).unwrap(),
            original
        );
        assert_eq!(fs::read_dir(first.0.join("data")).unwrap().count(), 2);
    }

    #[test]
    fn rejects_files_symlinks_and_preserves_other_data() {
        let temp = Temp::new();
        fs::create_dir(temp.0.join("data")).unwrap();
        fs::write(temp.0.join("data/test"), b"untouched").unwrap();
        assert!(run_at(&temp.0, 1, 1).is_err());
        assert_eq!(fs::read(temp.0.join("data/test")).unwrap(), b"untouched");
        assert!(!temp.0.join("data/training").exists());
        #[cfg(unix)]
        {
            let link = Temp::new();
            std::os::unix::fs::symlink(&temp.0, link.0.join("data")).unwrap();
            assert!(run_at(&link.0, 0, 0).is_err());
            assert!(fs::symlink_metadata(link.0.join("data"))
                .unwrap()
                .file_type()
                .is_symlink());
        }
    }
}
