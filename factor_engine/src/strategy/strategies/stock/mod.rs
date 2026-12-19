mod model_ranks;
pub mod strategy_001;
pub mod strategy_002;
pub mod strategy_003;

/// Each rebalance starts at the configured limit. Initial construction has no turnover cap.
fn solve_with_turnover_retry<T>(
    date: i32,
    initial: bool,
    base: f64,
    mut solve: impl FnMut(f64) -> crate::error::Result<Option<T>>,
) -> crate::error::Result<Option<T>> {
    let mut step = 0;
    loop {
        let limit = (base + f64::from(step) / 10.0).min(1.0);
        if step > 0 {
            eprintln!("[rebalance] {date} retry one_way_turnover_limit={limit:.4}");
        }
        let result = solve(limit)?;
        if result.is_some() || initial || limit >= 1.0 {
            return Ok(result);
        }
        step += 1;
    }
}
