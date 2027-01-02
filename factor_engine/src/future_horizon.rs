//! Unadjusted next-open labels. The second slice is the SAME contract on
//! the next trading date, ordered by actual timestamps (night session first).
pub fn returns(opens: &[f64], minutes: &[u16], today: usize, bars: usize) -> Vec<f64> {
    assert_eq!(opens.len(), minutes.len());
    assert!(today <= opens.len());
    assert!(matches!(bars, 0 | 5 | 15 | 30 | 60));
    let mut next = [None; 1440];
    let mut night = false;
    for (i, &minute) in minutes.iter().enumerate().skip(today) {
        night |= !(480..1080).contains(&minute);
        next[minute as usize] = Some(i);
    }
    (0..today)
        .map(|signal| {
            let entry = signal + 1;
            // No new entry on a different trading date.
            if entry >= today {
                return f64::NAN;
            }
            let end = if bars == 0 {
                let minute = minutes[entry];
                match next[minute as usize] {
                    Some(i) if i >= entry + 225 => i,
                    None if !night && !(480..1080).contains(&minute) => today.max(entry + 225),
                    _ => return f64::NAN,
                }
            } else {
                entry + bars
            };
            if end >= opens.len() || (matches!(bars, 5 | 15) && end >= today) {
                return f64::NAN;
            }
            let (a, b) = (opens[entry], opens[end]);
            if a.is_finite() && b.is_finite() && a > 0. && b > 0. {
                (b / a - 1.) * 10000.
            } else {
                f64::NAN
            }
        })
        .collect()
}
