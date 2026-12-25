//! Looks for a newer release, only when the user asks.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use ureq::Agent;

const LATEST: &str = "https://api.github.com/repos/VocaHQ/vocagateway/releases/latest";
pub const DOWNLOADS: &str = "https://github.com/VocaHQ/vocagateway/releases/latest";

#[derive(Deserialize)]
struct Release {
    tag_name: String,
}

#[derive(Serialize)]
pub struct Update {
    version: String,
    newer: bool,
}

pub fn check(current: &str) -> Result<Update, String> {
    let agent: Agent =
        Agent::config_builder().timeout_global(Some(Duration::from_secs(15))).build().into();
    let body = agent
        .get(LATEST)
        // GitHub refuses requests without one.
        .header("User-Agent", "vocagateway-desktop")
        .call()
        .and_then(|mut response| response.body_mut().read_to_string())
        .map_err(|error| format!("Could not look for updates: {error}"))?;
    let release: Release = serde_json::from_str(&body).map_err(|error| error.to_string())?;
    let version = release.tag_name.trim_start_matches('v').to_owned();
    Ok(Update { newer: numbers(&version) > numbers(current), version })
}

fn numbers(version: &str) -> Vec<u32> {
    let release = version.split(['-', '+']).next().unwrap_or_default();
    release.split('.').map(|part| part.parse().unwrap_or(0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_by_number() {
        assert!(numbers("0.10.0") > numbers("0.9.9"));
        assert!(numbers("1.0.0") > numbers("0.2.0"));
        assert!(numbers("0.2.0") <= numbers("0.2.0"));
    }
}
