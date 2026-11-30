use std::f64::consts::TAU;

pub const SR: u32 = 24_000;

#[derive(Debug, Clone)]
pub struct Note {
    pub midi: u8,
    pub onset: f64,
    pub duration: f64,
}

#[derive(Debug, Clone)]
pub struct Sound {
    pub reeds_cents: Vec<f64>,
    pub brightness: f64,
    pub tuning_cents: f64,
}

pub struct Rng {
    state: u64,
    spare_normal: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        assert!(low.is_finite() && high.is_finite() && low <= high);
        low + (high - low) * ((self.next() >> 11) as f64 / 9_007_199_254_740_992.0)
    }

    pub fn int(&mut self, low: usize, high_exclusive: usize) -> usize {
        assert!(low < high_exclusive);
        let width = (high_exclusive - low) as u64;
        let threshold = width.wrapping_neg() % width;
        loop {
            let value = self.next();
            if value >= threshold {
                return low + (value % width) as usize;
            }
        }
    }

    pub fn normal(&mut self) -> f64 {
        if let Some(value) = self.spare_normal.take() {
            return value;
        }
        let radius = (-2.0 * (1.0 - self.uniform(0.0, 1.0)).ln()).sqrt();
        let (sin, cos) = self.uniform(0.0, TAU).sin_cos();
        self.spare_normal = Some(radius * sin);
        radius * cos
    }
}

struct Oscillator {
    sin: f64,
    cos: f64,
    step_sin: f64,
    step_cos: f64,
    ticks: usize,
}

impl Oscillator {
    fn new(frequency: f64, phase: f64) -> Self {
        let (sin, cos) = phase.sin_cos();
        let (step_sin, step_cos) = (TAU * frequency / SR as f64).sin_cos();
        Self {
            sin,
            cos,
            step_sin,
            step_cos,
            ticks: 0,
        }
    }

    fn sample(&mut self) -> f64 {
        let value = self.sin;
        let sin = self.sin * self.step_cos + self.cos * self.step_sin;
        self.cos = self.cos * self.step_cos - self.sin * self.step_sin;
        self.sin = sin;
        self.ticks += 1;
        if self.ticks == 1024 {
            let scale = self.sin.hypot(self.cos).recip();
            self.sin *= scale;
            self.cos *= scale;
            self.ticks = 0;
        }
        value
    }
}

pub fn render(notes: &[Note], sound: &Sound, rng: &mut Rng) -> Vec<f32> {
    assert!(sound.brightness.is_finite() && sound.brightness > 0.0);
    assert!(sound.tuning_cents.is_finite() && !sound.reeds_cents.is_empty());
    assert!(sound.reeds_cents.iter().all(|c| c.is_finite()));
    let mut end: f64 = 0.0;
    let mut longest: f64 = 0.0;
    for note in notes {
        assert!(note.midi <= 127);
        assert!(note.onset.is_finite() && note.onset >= 0.0);
        assert!(note.duration.is_finite() && note.duration > 0.0);
        end = end.max(note.onset + note.duration);
        longest = longest.max(note.duration);
    }
    let sample_count = (end + 0.3) * SR as f64;
    assert!(sample_count.is_finite() && sample_count < (isize::MAX as f64 / 8.0));
    let mut out = vec![0.0_f32; sample_count as usize];
    // One scratch allocation for the phrase, reused for every note and reed.
    let mut tone = vec![0.0_f64; ((longest + 0.015) * SR as f64) as usize];
    let attack = (0.008 * SR as f64) as usize;
    let release = (0.015 * SR as f64) as usize;
    for note in notes {
        let start = (note.onset * SR as f64) as usize;
        let length =
            (((note.duration + 0.015) * SR as f64) as usize).min(out.len().saturating_sub(start));
        let tone = &mut tone[..length];
        tone.fill(0.0);
        let base =
            440.0 * 2.0_f64.powf((note.midi as f64 - 69.0) / 12.0 + sound.tuning_cents / 1200.0);
        for cents in &sound.reeds_cents {
            let frequency = base * 2.0_f64.powf(*cents / 1200.0);
            assert!(frequency.is_finite() && frequency > 0.0);
            let harmonic_count = (0.45 * SR as f64 / frequency).floor();
            assert!(harmonic_count < usize::MAX as f64);
            for harmonic in 1..=harmonic_count as usize {
                let amplitude = (harmonic as f64).powf(-sound.brightness);
                let mut oscillator =
                    Oscillator::new(frequency * harmonic as f64, rng.uniform(0.0, TAU));
                for sample in tone.iter_mut() {
                    *sample += amplitude * oscillator.sample();
                }
            }
        }
        let attack_end = attack.min(length);
        let release_start = length.saturating_sub(release);
        for (i, (target, sample)) in out[start..start + length]
            .iter_mut()
            .zip(tone.iter())
            .enumerate()
        {
            let a = if i < attack_end {
                i as f64 / attack_end.saturating_sub(1).max(1) as f64
            } else {
                1.0
            };
            let r = if i >= release_start {
                (length - 1 - i) as f64 / (length - release_start).saturating_sub(1).max(1) as f64
            } else {
                1.0
            };
            *target += (sample * a * r) as f32;
        }
    }
    let mut bellows = Oscillator::new(rng.uniform(3.0, 6.0), 0.0);
    let mut peak = 0.0_f32;
    for sample in &mut out {
        *sample *= (1.0 + 0.03 * bellows.sample()) as f32;
        peak = peak.max(sample.abs());
    }
    if peak > 0.0 {
        for sample in &mut out {
            *sample *= 0.8 / peak;
        }
    }
    out
}

pub fn augment(samples: &mut [f32], rng: &mut Rng) {
    assert!(samples.iter().all(|sample| sample.is_finite()));
    let alpha = 1.0 / (1.0 + TAU * rng.uniform(80.0, 250.0) / SR as f64);
    let mut previous_input = samples.first().copied().unwrap_or(0.0) as f64;
    let mut previous_output = 0.0;
    for sample in samples.iter_mut() {
        let input = *sample as f64;
        previous_output = alpha * (previous_output + input - previous_input);
        previous_input = input;
        *sample = previous_output as f32;
    }
    for (milliseconds, gain) in [(23, 0.25), (41, 0.15), (67, 0.08)] {
        let delay = milliseconds * SR as usize / 1000;
        let gain = (gain * rng.uniform(0.5, 1.0)) as f32;
        // Reverse traversal gives a delayed copy, not recursive feedback.
        for i in (delay..samples.len()).rev() {
            samples[i] += gain * samples[i - delay];
        }
    }
    let power =
        samples.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / samples.len().max(1) as f64;
    let noise = (power / 10.0_f64.powf(rng.uniform(20.0, 40.0) / 10.0)).sqrt();
    let mut peak = 0.0_f32;
    for sample in samples.iter_mut() {
        *sample += (noise * rng.normal()) as f32;
        peak = peak.max(sample.abs());
    }
    let gain = rng.uniform(0.3, 1.0) as f32;
    if peak > 0.0 {
        for sample in samples {
            *sample *= gain / peak;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sound() -> Sound {
        Sound {
            reeds_cents: vec![0.0],
            brightness: 8.0,
            tuning_cents: 0.0,
        }
    }

    fn note() -> Note {
        Note {
            midi: 69,
            onset: 0.2,
            duration: 2.0,
        }
    }

    #[test]
    fn deterministic_nonzero_bounded_sound() {
        let notes = [note()];
        let a = render(&notes, &sound(), &mut Rng::new(42));
        assert_eq!(a, render(&notes, &sound(), &mut Rng::new(42)));
        assert_eq!(a.len(), 60_000);
        assert!(a[..4800].iter().all(|x| *x == 0.0));
        assert!(a.iter().any(|x| x.abs() > 0.5));
        assert!(a.iter().all(|x| x.is_finite() && x.abs() <= 0.800001));
        let musette = Sound {
            reeds_cents: vec![0.0, -12.0, 12.0],
            brightness: 1.1,
            tuning_cents: 3.0,
        };
        let b = render(&notes, &musette, &mut Rng::new(42));
        assert!(b.iter().all(|x| x.is_finite() && x.abs() <= 0.800001));
        assert_ne!(a, b);
    }

    fn pitch(samples: &[f32], start: f64, end: f64) -> f64 {
        let mut first = None;
        let mut last = 0.0;
        let mut count = 0;
        for i in (start * SR as f64) as usize..(end * SR as f64) as usize {
            if samples[i] <= 0.0 && samples[i + 1] > 0.0 {
                let crossing = i as f64 - samples[i] as f64 / (samples[i + 1] - samples[i]) as f64;
                first.get_or_insert(crossing);
                last = crossing;
                count += 1;
            }
        }
        assert!(count > 2);
        (count - 1) as f64 * SR as f64 / (last - first.unwrap())
    }

    #[test]
    fn sustained_pitch_and_tuning_stay_stable() {
        for cents in [0.0, -17.0, 23.0] {
            let mut s = sound();
            s.tuning_cents = cents;
            s.reeds_cents[0] = 7.0;
            let samples = render(&[note()], &s, &mut Rng::new(7));
            let expected = 440.0 * 2.0_f64.powf((cents + 7.0) / 1200.0);
            let early = pitch(&samples, 0.3, 0.9);
            let late = pitch(&samples, 1.2, 1.9);
            assert!((early - expected).abs() < 0.05);
            assert!((late - expected).abs() < 0.05);
            assert!((late - early).abs() < 0.05);
        }
    }

    #[test]
    fn augmentation_is_safe_for_silence_and_short_buffers() {
        for length in [0, 1, 100, 2400] {
            let mut silence = vec![0.0; length];
            augment(&mut silence, &mut Rng::new(1));
            assert!(silence.iter().all(|x| *x == 0.0));
        }
        let mut a = render(&[note()], &sound(), &mut Rng::new(9));
        let mut b = a.clone();
        augment(&mut a, &mut Rng::new(3));
        augment(&mut b, &mut Rng::new(3));
        assert_eq!(a, b);
        assert!(a.iter().any(|x| x.abs() > 0.1));
        assert!(a.iter().all(|x| x.is_finite() && x.abs() <= 1.000001));
    }

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut a = Rng::new(123);
        let mut b = Rng::new(123);
        for _ in 0..1000 {
            let integer = a.int(5, 12);
            assert_eq!(integer, b.int(5, 12));
            assert!((5..12).contains(&integer));
            let uniform = a.uniform(-2.0, 3.0);
            assert_eq!(uniform, b.uniform(-2.0, 3.0));
            assert!((-2.0..3.0).contains(&uniform));
            let normal = a.normal();
            assert_eq!(normal, b.normal());
            assert!(normal.is_finite());
        }
    }
}
