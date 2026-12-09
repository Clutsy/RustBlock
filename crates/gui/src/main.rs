#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! RustBlock — native desktop GGUF conversion toolkit.
//!
//! The window is frameless: the app draws its own chrome and owns dragging,
//! minimize, maximize and close. Everything else is plain iced.

mod app;
mod deploy;
mod edit;
mod hf;
mod model;
mod startup_audio;
mod theme;
mod update;
mod view;
mod worker;

use iced::window;

fn main() -> iced::Result {
    iced::application(
        app::RustBlock::boot,
        app::RustBlock::update,
        app::RustBlock::view,
    )
    .title(|_: &app::RustBlock| "RustBlock — Native GGUF converter".to_string())
    .theme(|_: &app::RustBlock| theme::theme())
    .subscription(app::RustBlock::subscription)
    .antialiasing(true)
    .window(window::Settings {
        size: app::SPLASH_WINDOW_SIZE,
        min_size: None,
        position: window::Position::Centered,
        decorations: false,
        resizable: false,
        icon: Some(theme::app_icon()),
        ..window::Settings::default()
    })
    .run()
}
