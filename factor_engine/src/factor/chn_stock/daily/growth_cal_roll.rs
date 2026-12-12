use crate::factor::common::hazq_growth_calendar::GrowthCalendar;
use crate::factor::Factor;

pub fn create() -> Box<dyn Factor> {
    Box::new(GrowthCalendar::Rolling)
}
