//! Looped startup sound.
//!
//! The clip is embedded so the installed executable does not depend on a
//! separate asset folder. On Windows it is written to the system temp folder
//! and played through MCI until the splash screen finishes; other platforms
//! keep the same no-op interface.

#[cfg(windows)]
mod platform {
    use std::sync::atomic::{AtomicBool, Ordering};

    static ACTIVE: AtomicBool = AtomicBool::new(false);
    const AUDIO: &[u8] = include_bytes!("../assets/Steel Audio.mp3");
    const ALIAS: &str = "RustBlockStartup";

    #[link(name = "winmm")]
    extern "system" {
        fn mciSendStringW(
            command: *const u16,
            return_string: *mut u16,
            return_length: u32,
            callback: *mut std::ffi::c_void,
        ) -> u32;
    }

    fn send(command: &str) {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = std::ffi::OsStr::new(command)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: the string is null-terminated and lives for the duration of
        // the call; MCI does not retain the pointer.
        unsafe {
            mciSendStringW(wide.as_ptr(), std::ptr::null_mut(), 0, std::ptr::null_mut());
        }
    }

    pub fn start() {
        if ACTIVE.swap(true, Ordering::SeqCst) {
            return;
        }
        let path = std::env::temp_dir().join("RustBlock-startup.mp3");
        if std::fs::write(&path, AUDIO).is_err() {
            ACTIVE.store(false, Ordering::SeqCst);
            return;
        }
        let path = path.to_string_lossy().replace('"', "");
        send(&format!("close {ALIAS}"));
        send(&format!("open \"{path}\" type mpegvideo alias {ALIAS}"));
        send(&format!("play {ALIAS} repeat"));
    }

    pub fn stop() {
        if !ACTIVE.swap(false, Ordering::SeqCst) {
            return;
        }
        send(&format!("stop {ALIAS}"));
        send(&format!("close {ALIAS}"));
    }
}

#[cfg(not(windows))]
mod platform {
    pub fn start() {}
    pub fn stop() {}
}

pub use platform::{start, stop};
