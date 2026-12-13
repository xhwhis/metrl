//! Change stream follower: logical replication and stream heartbeats.

mod heartbeat;
mod stream;

pub use stream::{Cdc, follow};
