use num_complex::Complex64;
use runtime_core::julia_camera::{landmark_pixel, replay, Camera, Command, ReplayTick};

#[test]
fn locking_and_unlocking_keep_the_visible_center() {
    let mut camera = Camera::default();
    let c = Complex64::new(-0.745, 0.113);
    let before = camera.snapshot(c, 1080).unwrap();
    camera.lock(c, 1080).unwrap();
    let locked = camera.snapshot(c, 1080).unwrap();
    assert!((locked.center - before.center).norm() < 1e-14);
    camera.unlock();
    let unlocked = camera.snapshot(c, 1080).unwrap();
    assert!((unlocked.center - locked.center).norm() < 1e-14);
}

#[test]
fn tracked_center_follows_the_marked_root_and_replays_deterministically() {
    let c = Complex64::new(-0.745, 0.113);
    let moved = c + Complex64::new(0.0001, 0.0001);
    let mut camera = Camera::default();
    camera.lock(c, 1080).unwrap();
    let mut replay = camera.clone();
    let frame = camera.snapshot(moved, 1080).unwrap();
    assert_eq!(frame, replay.snapshot(moved, 1080).unwrap());
    assert!((frame.center - camera.snapshot(c, 1080).unwrap().center).norm() > 0.00001);
}

#[test]
fn retarget_moves_smoothly_in_explicit_steps() {
    let mut camera = Camera::default();
    let c = Complex64::new(-0.745, 0.113);
    camera.retarget(Complex64::new(0.8, -0.4), 4).unwrap();
    assert!((camera.snapshot(c, 1080).unwrap().center - Complex64::new(0.2, -0.1)).norm() < 1e-14);
    for _ in 0..2 {
        camera.snapshot(c, 1080).unwrap();
    }
    assert!((camera.snapshot(c, 1080).unwrap().center - Complex64::new(0.8, -0.4)).norm() < 1e-14);
}

#[test]
fn failed_tracking_update_does_not_move_the_camera() {
    let c = Complex64::new(-0.745, 0.113);
    let mut camera = Camera::default();
    camera.lock(c, 1080).unwrap();
    let before = camera.snapshot(c, 1080).unwrap();
    assert!(camera.snapshot(Complex64::new(0.0, 0.0), 1080).is_err());
    assert_eq!(before, camera.snapshot(c, 1080).unwrap());
}

#[test]
fn replay_seeking_reconstructs_the_same_camera_from_tick_commands() {
    let c = [-0.745, 0.113];
    let ticks = vec![
        ReplayTick {
            parameter: c,
            commands: vec![
                Command::Lock,
                Command::Retarget {
                    center: [-0.73, 0.24],
                    ticks: 4,
                },
            ],
        },
        ReplayTick {
            parameter: [-0.7449, 0.113],
            commands: vec![],
        },
        ReplayTick {
            parameter: [-0.7448, 0.113],
            commands: vec![],
        },
    ];
    let first = replay(&ticks, 1080).unwrap();
    assert_eq!(first, replay(&ticks, 1080).unwrap());
    assert_eq!(replay(&ticks[..2], 1080).unwrap()[1], first[1]);
    assert_ne!(first[0].center, first[1].center);
}

#[test]
fn landmark_pixel_accounts_for_rotation_and_non_square_viewport() {
    let c = Complex64::new(-0.745, 0.113);
    let mut camera = Camera::default();
    camera.lock(c, 1080).unwrap();
    camera.set_view(2.0, std::f64::consts::FRAC_PI_2).unwrap();
    let frame = camera.snapshot(c, 1080).unwrap();
    let anchor = frame.anchor.unwrap();
    let pixel = landmark_pixel(&frame, 1920, 1080);
    assert!((pixel[0] - (960.0 - anchor.im * 800.0)).abs() < 1e-9);
    assert!((pixel[1] - (540.0 + anchor.re * 800.0)).abs() < 1e-9);
}

#[test]
fn retarget_uses_the_landmark_at_the_command_tick() {
    let target = [-0.73, 0.24];
    let ticks = vec![
        ReplayTick {
            parameter: [-0.745, 0.113],
            commands: vec![Command::Lock],
        },
        ReplayTick {
            parameter: [-0.7448, 0.113],
            commands: vec![Command::Retarget {
                center: target,
                ticks: 1,
            }],
        },
    ];
    let result = replay(&ticks, 1080).unwrap();
    assert!((result[1].center - Complex64::new(target[0], target[1])).norm() < 1e-14);
}
