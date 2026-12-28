//! Trainer state this worker holds for each bound model, and the tasks that
//! change it. Each model runs one call at a time.

mod checkpoint;
pub(crate) mod routing;
mod runner;
mod slots;

pub(crate) use runner::Training;
