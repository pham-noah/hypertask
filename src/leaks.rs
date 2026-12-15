//! Leak hints: a process that looks like it is leaking handles, spawning children it never collects, or
//! leaving idle copies of itself behind. The collector feeds one `Obs` per process per pass; this tracker
//! keeps, per process, a series of its handle count (sampled every 30 s, kept a little past the ten
//! minutes the rise is judged on, so a series holds about twenty samples) and how long it has been idle,
//! and answers which processes to mark. Pure over plain data, so it is tested without a window and without
//! waiting ten real minutes.
//!
//! The rules are observations, not a diagnosis, and they err towards silence: a count is only called
//! growing when the floor of the second half of the last ten minutes sits clearly above the floor of the
//! first (so a process that climbed earlier and then levelled off is not flagged), and leftovers are only
//! flagged as a group of five or more that have all been idle that long. The thresholds were picked from
//! measurements on a busy desktop: 284 processes, the busiest ordinary one (the antivirus engine) at
//! about 9,000 handles and the 99th percentile near 2,600, so the at-once line sits an order of magnitude
//! above the busiest normal process; a browser's main process holds some 2,000 handles and its workers
//! about 300 each, so the rising line needs half again the first floor and at least 500 more handles than
//! it; a parent is only counted apart from Windows' own hosts, which hold dozens of service children by
//! design. The idle allowance is the processor time a process may use over the whole span and still count
//! as idle: one millisecond, which is 10,000 ticks of 100 ns, not 1,000.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::snapshot::{LeakKind, ProcKey};

/// How often a handle count goes into its series.
const RECORD_EVERY: Duration = Duration::from_secs(30);
/// The shortest observation that can call a count growing, or a process idle.
const MIN_SPAN: Duration = Duration::from_secs(10 * 60);
/// At this many open handles a process is flagged at once, without waiting for a series. Measured on a
/// busy desktop, the busiest ordinary process held about 9,000; this is an order of magnitude above that.
const EXTREME_HANDLES: u32 = 100_000;
/// Live children from which a parent is flagged, apart from Windows' own hosts (see `is_system_host`).
const MIN_CHILDREN: usize = 25;
/// Leftovers of one program from which its members are flagged. Five is the smallest group that cannot
/// be one program's normal children coming and going (a browser keeps a handful of idle helpers for
/// seconds, not ten minutes), so a single spare helper never reads as a leak on its own.
const MIN_ORPHANS: usize = 5;
/// Processor time (100 ns ticks) a process may use and still count as idle: a millisecond over the span.
const IDLE_CPU_ALLOWANCE: u64 = 10_000;
/// The second half's floor must clear the first half's by at least this many handles...
const RISING_MIN_STEP: u32 = 500;
/// ...and by at least this fraction of the first floor.
const RISING_MIN_FRACTION: u32 = 2;

/// One process as the tracker needs it: the identity, the parent, the cumulative processor time the idle
/// rule reads, the handle count and the program it belongs to.
#[derive(Clone, Debug)]
pub struct Obs {
    pub key: ProcKey,
    pub pid: u32,
    pub parent: Option<u32>,
    pub start_time: u64,
    pub cpu_time: u64,
    pub handles: u32,
    pub exe: Option<Arc<PathBuf>>,
}

#[derive(Default)]
struct Instance {
    /// When this process was first seen idle, and its processor time then; reset whenever it uses more
    /// than the allowance since.
    idle_since: Option<(Instant, u64)>,
    /// `(when, handles)` sampled every `RECORD_EVERY`.
    series: VecDeque<(Instant, u32)>,
    /// Whether the last recorded sample called this count growing. The finding is judged on a recorded
    /// sample and then kept until the next one, so it does not blink on the passes in between: a rise
    /// needs a full `MIN_SPAN` of samples, and passes land a little after each whole second, so on the
    /// passes between samples the window is always a few seconds short of it.
    rising: bool,
}

impl Instance {
    /// How long the process has been idle, if it has been idle the whole time since `idle_since`.
    fn idle_span(&mut self, now: Instant, cpu_time: u64) -> Duration {
        match self.idle_since {
            None => {
                self.idle_since = Some((now, cpu_time));
                Duration::ZERO
            }
            Some((_at, cpu)) if cpu_time.saturating_sub(cpu) > IDLE_CPU_ALLOWANCE => {
                self.idle_since = Some((now, cpu_time));
                Duration::ZERO
            }
            Some((at, _)) => now.saturating_duration_since(at),
        }
    }

    /// The rise between the floors of the two halves of the last ten minutes of samples. A floor is the
    /// smallest count in its half, so a brief dip does not hide a rise and a brief spike does not fake
    /// one. The rise must clear both a fixed step and half the first floor, so a busy program whose
    /// count merely moves around (a browser opening tabs) is not called growing. The window ends at the
    /// newest sample and reaches back one sample past the ten minutes, so a process that climbed earlier
    /// and then levelled off stops being flagged once the climb leaves it, and samples recorded every
    /// 30 to 31 seconds still span the ten minutes (twenty intervals at 30.5 s come to just over 600 s,
    /// leaving only nineteen inside the window, spanning about 580 s; the one older sample at the head
    /// completes the span).
    fn rising(&self) -> bool {
        let Some(&(last_at, _)) = self.series.back() else {
            return false;
        };
        let mut window: Vec<(Instant, u32)> = Vec::new();
        for &(at, n) in self.series.iter().rev() {
            window.push((at, n));
            if last_at.saturating_duration_since(at) > MIN_SPAN {
                break;
            }
        }
        window.reverse();
        if window.len() < 5 {
            return false;
        }
        let (Some(&(first_at, _)), Some(&(newest_at, _))) = (window.first(), window.last()) else {
            return false;
        };
        let span = newest_at.saturating_duration_since(first_at);
        if span < MIN_SPAN {
            return false;
        }
        let mid = first_at + span / 2;
        let floor = |want_first: bool| {
            window
                .iter()
                .filter(|(at, _)| (*at < mid) == want_first)
                .map(|(_, n)| *n)
                .min()
        };
        let (Some(first_floor), Some(second_floor)) = (floor(true), floor(false)) else {
            return false;
        };
        second_floor
            > first_floor
                .saturating_add(first_floor / RISING_MIN_FRACTION)
                .max(first_floor.saturating_add(RISING_MIN_STEP))
    }
}

/// Watching every process the collector sees. One instance lives in the collector; a panic there resets
/// it, which only delays the hints by ten minutes.
#[derive(Default)]
pub struct LeakWatch {
    last_recorded: Option<Instant>,
    instances: HashMap<ProcKey, Instance>,
}

impl LeakWatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observes one collection pass and returns the processes to mark, by kind. Handles outrank children,
    /// which outrank leftovers: a process gets one sign, for its clearest problem. A process can only
    /// carry one kind here (the map is keyed by process), so if it is both rising in handles and a
    /// parent of many children, only the handles show; the children count is still true, it just has no
    /// second sign to put it on.
    pub fn observe(&mut self, now: Instant, rows: &[Obs]) -> HashMap<ProcKey, LeakKind> {
        let live: HashSet<ProcKey> = rows.iter().map(|r| r.key).collect();
        self.instances.retain(|k, _| live.contains(k));

        // Series are recorded at most every RECORD_EVERY; the other rules read the live rows every pass.
        let record = self
            .last_recorded
            .is_none_or(|at| now.saturating_duration_since(at) >= RECORD_EVERY);
        if record {
            self.last_recorded = Some(now);
        }
        let by_pid: HashMap<u32, &Obs> = rows.iter().map(|r| (r.pid, r)).collect();
        let real_parent = |r: &Obs| -> Option<u32> {
            let ppid = r.parent?;
            let parent = by_pid.get(&ppid)?;
            (parent.pid != r.pid && parent.start_time <= r.start_time).then_some(ppid)
        };

        let mut findings: HashMap<ProcKey, LeakKind> = HashMap::new();
        let mut children: HashMap<u32, usize> = HashMap::new();
        let mut orphans: HashMap<Arc<PathBuf>, Vec<ProcKey>> = HashMap::new();

        for r in rows {
            let inst = self.instances.entry(r.key).or_default();
            let idle = inst.idle_span(now, r.cpu_time);
            if record {
                inst.series.push_back((now, r.handles));
                // trim to a little past the window (see `rising`): keep one sample older than the
                // ten minutes at the head as the span's start, and drop everything the window
                // no longer reaches. A series therefore holds only about twenty samples.
                while inst.series.len() > 2 {
                    let newest = inst.series.back().map(|(at, _)| *at).unwrap_or(now);
                    let second = inst.series[1].0;
                    if newest.saturating_duration_since(inst.series[0].0) > MIN_SPAN
                        && newest.saturating_duration_since(second) > MIN_SPAN
                    {
                        inst.series.pop_front();
                    } else {
                        break;
                    }
                }
                inst.rising = inst.rising();
            }
            // System (pid 4) holds handles for the whole machine; its count says nothing about a leak.
            if r.pid > 4 {
                if r.handles >= EXTREME_HANDLES {
                    findings.insert(r.key, LeakKind::ExtremeHandles);
                } else if inst.rising {
                    findings.insert(r.key, LeakKind::Handles);
                }
            }
            match real_parent(r) {
                Some(ppid) => *children.entry(ppid).or_default() += 1,
                None if idle >= MIN_SPAN && r.pid > 4 => {
                    if let Some(exe) = &r.exe {
                        orphans.entry(exe.clone()).or_default().push(r.key);
                    }
                }
                None => {}
            }
        }

        for (ppid, count) in children {
            if count >= MIN_CHILDREN
                && let Some(parent) = by_pid.get(&ppid)
                && !is_system_host(parent)
            {
                findings.entry(parent.key).or_insert(LeakKind::Children);
            }
        }
        for members in orphans.into_values() {
            if members.len() >= MIN_ORPHANS {
                for key in members {
                    findings.entry(key).or_insert(LeakKind::Orphans);
                }
            }
        }
        findings
    }
}

/// Windows' own hosts hold children by design: `services.exe` starts every service and an
/// `svchost.exe` hosts a bundle of them, so their child count says nothing about a leak. Compared on
/// the file name, lowercased, so `SVCHOST.EXE` is caught too.
fn is_system_host(parent: &Obs) -> bool {
    let Some(exe) = &parent.exe else {
        return false;
    };
    let name = exe
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    name == "services.exe" || name == "svchost.exe"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(pid: u32, parent: Option<u32>, start: u64, cpu_time: u64, handles: u32, exe: Option<&str>) -> Obs {
        Obs {
            key: ProcKey { pid, start_time: start },
            pid,
            parent,
            start_time: start,
            cpu_time,
            handles,
            exe: exe.map(|e| Arc::new(PathBuf::from(e))),
        }
    }

    fn key(pid: u32, start: u64) -> ProcKey {
        ProcKey { pid, start_time: start }
    }

    #[test]
    fn an_extreme_handle_count_is_flagged_at_once() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        let rows = vec![obs(42, None, 10, 0, EXTREME_HANDLES, None)];
        let found = watch.observe(t0, &rows);
        assert_eq!(found.get(&key(42, 10)), Some(&LeakKind::ExtremeHandles));
    }

    #[test]
    fn the_system_process_is_never_flagged_for_its_handles() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        let rows = vec![obs(4, None, 0, 0, EXTREME_HANDLES, None)];
        assert!(watch.observe(t0, &rows).is_empty());
    }

    #[test]
    fn a_rising_floor_is_flagged_after_ten_minutes_but_not_before() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        // 1,000 handles at the start, 100 more every 30 s: the second half's floor ends 1,050 above
        // the first's, clearing both the half-again and the 500-handle lines.
        for step in 0..=20u32 {
            let at = t0 + Duration::from_secs(30 * step as u64);
            let handles = 1_000 + 100 * step;
            let rows = vec![obs(42, None, 10, 0, handles, None)];
            let found = watch.observe(at, &rows);
            if step < 20 {
                assert!(!found.contains_key(&key(42, 10)), "flagged early at step {step}");
            } else {
                assert_eq!(found.get(&key(42, 10)), Some(&LeakKind::Handles));
            }
        }
    }

    #[test]
    fn a_rise_is_judged_on_samples_taken_a_little_late_and_held_between_them() {
        // Real passes land a little after each whole second, so samples come every 30.5 s: twenty
        // intervals come to just over 600 s, and the nineteen inside the ten minutes span only about
        // 580 s, which the old window check never accepted. The finding must also hold on the passes
        // between samples, where no new sample arrives to judge it again.
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        let step = Duration::from_millis(30_500);
        for s in 0..=20u32 {
            let at = t0 + step * s;
            let handles = 1_000 + 100 * s;
            let rows = vec![obs(42, None, 10, 0, handles, None)];
            let found = watch.observe(at, &rows);
            if s < 20 {
                assert!(!found.contains_key(&key(42, 10)), "flagged early at sample {s}");
            } else {
                assert_eq!(found.get(&key(42, 10)), Some(&LeakKind::Handles), "not flagged once the span is there");
            }
            // passes in between the samples judge nothing new: the finding (once there) stays
            let between = watch.observe(at + Duration::from_secs(7), &rows);
            if s == 20 {
                assert_eq!(
                    between.get(&key(42, 10)),
                    Some(&LeakKind::Handles),
                    "the finding blinked out between samples"
                );
            }
        }
    }

    #[test]
    fn a_busy_program_whose_handles_move_around_is_not_flagged() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        // A browser worker climbing 300 to 900 over ten minutes: a real rise, but below both lines.
        for step in 0..=20u32 {
            let at = t0 + Duration::from_secs(30 * step as u64);
            let handles = 300 + 30 * step;
            let rows = vec![obs(42, None, 10, 0, handles, None)];
            assert!(watch.observe(at, &rows).is_empty(), "flagged at step {step}");
        }
    }

    #[test]
    fn a_count_that_levelled_off_is_not_flagged_any_more() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        // Climbs to 3,000 over the first ten minutes, then flat: once the climb leaves the last ten
        // minutes the hint must go away, not stick for the retained hour.
        for step in 0..=60u32 {
            let at = t0 + Duration::from_secs(30 * step as u64);
            let handles = if step <= 20 { 1_000 + 100 * step } else { 3_000 };
            let rows = vec![obs(42, None, 10, 0, handles, None)];
            let found = watch.observe(at, &rows);
            if step == 20 {
                assert_eq!(found.get(&key(42, 10)), Some(&LeakKind::Handles));
            }
            if step == 60 {
                assert!(found.is_empty(), "still flagged after levelling off: {found:?}");
            }
        }
    }

    #[test]
    fn a_flat_handle_count_is_never_flagged() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        for step in 0..=20u32 {
            let at = t0 + Duration::from_secs(30 * step as u64);
            let rows = vec![obs(42, None, 10, 0, 5_000, None)];
            assert!(watch.observe(at, &rows).is_empty(), "flagged at step {step}");
        }
    }

    #[test]
    fn a_parent_of_twentyfive_children_is_flagged_and_of_twentyfour_is_not() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        let mut rows = vec![obs(1, None, 10, 0, 10, Some(r"C:\Apps\parent.exe"))];
        rows.extend((0..24).map(|i| obs(100 + i, Some(1), 20, 0, 10, None)));
        assert!(watch.observe(t0, &rows).is_empty());
        rows.push(obs(200, Some(1), 20, 0, 10, None));
        let found = watch.observe(t0, &rows);
        assert_eq!(found.get(&key(1, 10)), Some(&LeakKind::Children));
    }

    #[test]
    fn a_system_host_is_not_flagged_for_its_children() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        // services.exe and svchost.exe hold dozens of children by design; the count says nothing.
        for host in [r"C:\Windows\System32\services.exe", r"C:\Windows\System32\SVCHOST.EXE"] {
            let mut rows = vec![obs(1, None, 10, 0, 10, Some(host))];
            rows.extend((0..40).map(|i| obs(100 + i, Some(1), 20, 0, 10, None)));
            assert!(watch.observe(t0, &rows).is_empty(), "{host} was flagged");
        }
    }

    #[test]
    fn idle_leftovers_are_flagged_as_a_group_after_ten_minutes() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        let rows: Vec<Obs> = (0..5)
            .map(|i| obs(100 + i, Some(999), 20, 5_000, 10, Some(r"C:\Apps\leftover.exe")))
            .collect();
        assert!(watch.observe(t0, &rows).is_empty());
        let found = watch.observe(t0 + MIN_SPAN, &rows);
        for i in 0..5 {
            assert_eq!(found.get(&key(100 + i, 20)), Some(&LeakKind::Orphans), "member {i}");
        }
    }

    #[test]
    fn one_busy_member_breaks_the_leftover_group() {
        let t0 = Instant::now();
        let mut watch = LeakWatch::new();
        let mut rows: Vec<Obs> = (0..5)
            .map(|i| obs(100 + i, Some(999), 20, 5_000, 10, Some(r"C:\Apps\leftover.exe")))
            .collect();
        watch.observe(t0, &rows);
        rows[0].cpu_time = 5_000 + IDLE_CPU_ALLOWANCE + 1;
        let found = watch.observe(t0 + MIN_SPAN, &rows);
        assert!(found.is_empty(), "flagged with only four idle members: {found:?}");
    }
}
