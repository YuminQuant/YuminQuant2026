use super::opening_vwap::OpeningVwapReturn;
use crate::label::Label;

pub fn create() -> Box<dyn Label> {
    Box::new(OpeningVwapReturn {
        minutes: 5,
        horizon: 10,
    })
}
