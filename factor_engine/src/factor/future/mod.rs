mod aroon;
mod cci;
mod flow;
mod ljung_box;
mod long_memory;
mod multiscale_volatility;
pub mod minute_input;
mod moving_average;
mod reversal;
pub mod rolling;
mod runs;
mod rsi;
mod skewness;
mod snr;
mod soft_scoring;
mod trend;
mod variance_amplitude;
mod variance_timing;
mod wait_and_see;
mod windowed;

pub(crate) fn register_minute_factors(factors: &mut Vec<Box<dyn super::Factor>>) {
    moving_average::register(factors);
    trend::register(factors);
    rsi::register(factors);
    aroon::register(factors);
    flow::register(factors);
    multiscale_volatility::register(factors);
    variance_amplitude::register(factors);
    skewness::register(factors);
    snr::register(factors);
    variance_timing::register(factors);
    ljung_box::register(factors);
    long_memory::register(factors);
    runs::register(factors);
    reversal::register(factors);
    wait_and_see::register(factors);
    cci::register(factors);
}
