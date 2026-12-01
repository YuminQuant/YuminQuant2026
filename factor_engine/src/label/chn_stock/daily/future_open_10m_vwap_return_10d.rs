use super::opening_vwap::OpeningVwapReturn;
use crate::label::Label;

pub fn create() -> Box<dyn Label> {
    Box::new(OpeningVwapReturn {
        minutes: 10,
        horizon: 10,
    })
}
