/// Listing the commands puts them behind permissions, so each window may call
/// only what it was given.
const COMMANDS: &[&str] = &[
    "app_state",
    "server_status",
    "restart_server",
    "use_free_port",
    "set_network",
    "set_port",
    "set_keep_running",
    "set_login",
    "set_language",
    "jobs",
    "remove_job",
    "choose_files",
    "add_recording",
    "save_transcript",
    "save_speech",
    "open_admin",
    "open_logs",
    "open_downloads",
    "check_updates",
    "quit",
];

fn main() {
    tauri_build::try_build(
        tauri_build::Attributes::new()
            .app_manifest(tauri_build::AppManifest::new().commands(COMMANDS)),
    )
    .expect("failed to run tauri-build");
}
