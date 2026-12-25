//! Single-threaded `--release` benchmark for Track 2: 3D Periodic-Boundary Molecular Dynamics
//! trajectory compression (`N_atoms x 3 x T`), evaluating both winning collective/oscillatory
//! PBC regimes and honest losing / negative-control regimes against TNG-style closed-loop
//! minimum-image velocity DPCM and GROMACS XTC-style intra-frame spatial delta baselines.

use satg_codec::compute_psnr;
use satg_codec::decompose::wrap_principal_diff;
use satg_codec::md_baselines::{
    decode_mic_velocity_dpcm_zstd, decode_xtc_spatial_delta_zstd, encode_mic_velocity_dpcm_zstd,
    encode_xtc_spatial_delta_zstd,
};
use satg_codec::md_trajectory::{
    compute_md_bpc, decode_md, encode_md, unwrap_worldlines_1d, MdCarryMode, MdEncodeConfig,
    MdSpectralMode, MdTrajectory,
};
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1.0e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

struct MdEvalRow {
    name: String,
    bytes: usize,
    bpc: f64,
    mic_rmsd_a: f64,
    mic_max_a: f64,
    bond_rmse_a: f64,
    disp_rmse_a: f64,
    fund_psnr_db: f64,
    flip_pct: f64,
    enc_ms: f64,
    dec_ms: f64,
}

/// Computes 3D RMSE (in Angstroms) of end-to-end unwrapped worldline displacements
/// `(u_dec(T-1) - u_dec(0))` vs ground-truth `(u_true(T-1) - u_true(0))` (governing Einstein diffusion).
fn compute_unwrapped_disp_rmse_a(
    u_true: &[i32],
    u_dec: &[i32],
    n_atoms: usize,
    frames: usize,
    ticks_a: [f64; 3],
) -> f64 {
    let mut sum_sq = 0.0_f64;
    for a in 0..n_atoms {
        let mut err2 = 0.0_f64;
        for d in 0..3 {
            let base = (a * 3 + d) * frames;
            let disp_true = ((u_true[base + frames - 1] - u_true[base]) as f64) * ticks_a[d];
            let disp_dec = ((u_dec[base + frames - 1] - u_dec[base]) as f64) * ticks_a[d];
            let diff = disp_dec - disp_true;
            err2 += diff * diff;
        }
        sum_sq += err2;
    }
    (sum_sq / (n_atoms as f64)).sqrt()
}

fn evaluate_md_codec<FE, FD>(
    name: &str,
    ref_traj: &MdTrajectory,
    u_true: &[i32],
    bonds: &[(usize, usize)],
    runs: usize,
    mut enc_fn: FE,
    mut dec_fn: FD,
) -> MdEvalRow
where
    FE: FnMut(&MdTrajectory) -> Vec<u8>,
    FD: FnMut(&[u8]) -> MdTrajectory,
{
    let warm_bytes = enc_fn(black_box(ref_traj));
    let warm_dec = dec_fn(black_box(&warm_bytes));
    assert_eq!(warm_dec.total_coords(), ref_traj.total_coords());

    let mut enc_times = Vec::with_capacity(runs);
    let mut dec_times = Vec::with_capacity(runs);
    let mut final_bytes = warm_bytes;
    let mut final_dec = warm_dec;

    for _ in 0..runs {
        let t0 = Instant::now();
        let b = enc_fn(black_box(ref_traj));
        enc_times.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let d = dec_fn(black_box(&b));
        dec_times.push(t1.elapsed().as_secs_f64() * 1000.0);

        final_bytes = b;
        final_dec = d;
    }

    enc_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dec_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let enc_ms = enc_times[runs / 2];
    let dec_ms = dec_times[runs / 2];

    let n_atoms = ref_traj.n_atoms;
    let frames = ref_traj.frames;
    let ticks = [
        ref_traj.tick_angstrom(0),
        ref_traj.tick_angstrom(1),
        ref_traj.tick_angstrom(2),
    ];

    // 1. 3D Minimum-Image (MIC) positional RMSD (A), MIC L_inf single-axis max error (A), and `[0, M)` flip %
    let mut sum_sq_3d = 0.0_f64;
    let mut mic_max_a = 0.0_f64;
    let mut flips = 0_usize;

    for a in 0..n_atoms {
        for t in 0..frames {
            let mut atom_err2 = 0.0_f64;
            for d in 0..3 {
                let m = ref_traj.grid_moduli[d];
                let idx = (a * 3 + d) * frames + t;
                let y_ref = ref_traj.coords[idx];
                let y_dec = final_dec.coords[idx];
                let mic_ticks = wrap_principal_diff(y_dec - y_ref, m);
                let err_a = (mic_ticks.abs() as f64) * ticks[d];
                if err_a > mic_max_a {
                    mic_max_a = err_a;
                }
                atom_err2 += err_a * err_a;

                if (y_dec - y_ref).abs() >= m / 2 {
                    flips += 1;
                }
            }
            sum_sq_3d += atom_err2;
        }
    }
    let mic_rmsd_a = (sum_sq_3d / ((n_atoms * frames) as f64)).sqrt();
    let flip_pct = (flips as f64) * 100.0 / (ref_traj.total_coords() as f64);

    // 2. Covalent / neighbor bond-length RMSE under Minimum-Image Convention (Angstroms)
    let bond_rmse_a = if bonds.is_empty() {
        0.0
    } else {
        let mut b_sse = 0.0_f64;
        for &(i, j) in bonds {
            for t in 0..frames {
                let mut r2_ref = 0.0_f64;
                let mut r2_dec = 0.0_f64;
                for d in 0..3 {
                    let m = ref_traj.grid_moduli[d];
                    let dr_ref = (wrap_principal_diff(
                        ref_traj.coords[(j * 3 + d) * frames + t]
                            - ref_traj.coords[(i * 3 + d) * frames + t],
                        m,
                    ) as f64)
                        * ticks[d];
                    let dr_dec = (wrap_principal_diff(
                        final_dec.coords[(j * 3 + d) * frames + t]
                            - final_dec.coords[(i * 3 + d) * frames + t],
                        m,
                    ) as f64)
                        * ticks[d];
                    r2_ref += dr_ref * dr_ref;
                    r2_dec += dr_dec * dr_dec;
                }
                let diff = r2_dec.sqrt() - r2_ref.sqrt();
                b_sse += diff * diff;
            }
        }
        (b_sse / ((bonds.len() * frames) as f64)).sqrt()
    };

    // 3. Re-unwrapped end-to-end diffusion displacement RMSE (Angstroms) vs ground-truth `u_true`
    let dec_unw = unwrap_worldlines_1d(&final_dec).unwrap();
    let disp_rmse_a = compute_unwrapped_disp_rmse_a(u_true, &dec_unw.u_est, n_atoms, frames, ticks);

    // 4. Fundamental-domain `[0, M_d)` coordinate array PSNR using `max(M_d) - 1` peak
    let max_peak = (ref_traj.grid_moduli.iter().copied().max().unwrap() - 1) as f64;
    let fund_psnr_db = compute_psnr(&ref_traj.coords, &final_dec.coords, max_peak);

    MdEvalRow {
        name: name.to_string(),
        bytes: final_bytes.len(),
        bpc: compute_md_bpc(final_bytes.len(), ref_traj.total_coords()),
        mic_rmsd_a,
        mic_max_a,
        bond_rmse_a,
        disp_rmse_a,
        fund_psnr_db,
        flip_pct,
        enc_ms,
        dec_ms,
    }
}

fn print_md_table(title: &str, spec: &str, rows: &[MdEvalRow]) {
    println!("========================================================================================================================");
    println!("DATASET: {}", title);
    println!("SPEC   : {}", spec);
    println!("------------------------------------------------------------------------------------------------------------------------");
    println!(
        "{:<34} | {:>7} | {:>6} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>6} | {:>13}",
        "Codec / Operating Point",
        "Bytes",
        "bpc",
        "RMSD(A)",
        "MaxE(A)",
        "Bond(A)",
        "Disp(A)",
        "Fund(dB)",
        "Flip%",
        "Enc/Dec(ms)"
    );
    println!("------------------------------------------------------------------------------------------------------------------------");
    for r in rows {
        let psnr_str = if r.fund_psnr_db.is_infinite() {
            "     inf".to_string()
        } else {
            format!("{:8.2}", r.fund_psnr_db)
        };
        println!(
            "{:<34} | {:>7} | {:>6.4} | {:>8.4} | {:>8.4} | {:>8.4} | {:>7.3} | {} | {:>6.3} | {:>6.2}/{:>5.2}",
            r.name,
            r.bytes,
            r.bpc,
            r.mic_rmsd_a,
            r.mic_max_a,
            r.bond_rmse_a,
            r.disp_rmse_a,
            psnr_str,
            r.flip_pct,
            r.enc_ms,
            r.dec_ms
        );
    }
    println!("========================================================================================================================\n");
}

/// MD-1: 4 solvated helical polymer/protein chains (`4 x 128 = 512` atoms, `T = 128` frames)
/// in a non-dyadic `.xtc`-style periodic box (`48.00 x 48.00 x 52.00 A`, `0.01 A` ticks -> `M = [4800, 4800, 5200]`)
/// undergoing collective normal-mode breathing, local thermal bond fluctuations, and drift across PBC walls.
fn build_dataset_md1_helical_chains() -> (MdTrajectory, Vec<i32>, Vec<(usize, usize)>) {
    let n_chains = 4_usize;
    let chain_len = 128_usize;
    let n_atoms = n_chains * chain_len;
    let frames = 128_usize;
    let moduli = [4800_i32, 4800_i32, 5200_i32];
    let box_len = [48.0_f32, 48.0_f32, 52.0_f32];
    let mut rng = SplitMix64::new(0x2026_1225_0001_ABCD);

    let mut bonds = Vec::new();
    for c in 0..n_chains {
        for i in 0..(chain_len - 1) {
            bonds.push((c * chain_len + i, c * chain_len + i + 1));
        }
    }

    let mut u_true = vec![0_i32; n_atoms * 3 * frames];
    let mut y_obs = vec![0_i32; n_atoms * 3 * frames];

    for c in 0..n_chains {
        let cx0 = 900.0 + (c as f64) * 1150.0;
        let cy0 = 800.0 + ((c % 2) as f64) * 2100.0;
        let cz0 = 500.0 + ((c / 2) as f64) * 1800.0;

        for i in 0..chain_len {
            let a = c * chain_len + i;
            let s = i as f64;
            let hx = cx0 + 230.0 * (0.55 * s).cos();
            let hy = cy0 + 230.0 * (0.55 * s).sin();
            let hz = cz0 + 68.0 * s;

            let mut therm = [[0.0_f64; 128]; 3];
            for d in 0..3 {
                let mut state = 0.0_f64;
                for t in 0..frames {
                    state = 0.90 * state + 1.8 * rng.next_gaussian();
                    therm[d][t] = state;
                }
            }

            for t in 0..frames {
                let tf = t as f64;
                let drift_x = 46.0 * tf + 180.0 * (2.0 * PI * tf / 96.0 + (c as f64)).sin();
                let drift_y = -38.0 * tf + 160.0 * (2.0 * PI * tf / 110.0 + 0.7 * (c as f64)).cos();
                let drift_z = 41.0 * tf + 140.0 * (2.0 * PI * tf / 84.0).sin();

                let mode1 = 95.0 * (2.0 * PI * s / 64.0).sin() * (2.0 * PI * tf / 48.0).cos();
                let mode2 = 55.0 * (2.0 * PI * s / 32.0).cos() * (2.0 * PI * tf / 28.0).sin();
                let mode3 = 32.0 * (2.0 * PI * s / 16.0).sin() * (2.0 * PI * tf / 18.0).cos();

                let ux = (hx + drift_x + mode1 + 0.5 * mode2 + therm[0][t]).round() as i32;
                let uy = (hy + drift_y - 0.8 * mode1 + mode2 + therm[1][t]).round() as i32;
                let uz = (hz + drift_z + 0.6 * mode2 + mode3 + therm[2][t]).round() as i32;

                let u_arr = [ux, uy, uz];
                for d in 0..3 {
                    let base = (a * 3 + d) * frames;
                    u_true[base + t] = u_arr[d];
                    y_obs[base + t] = u_arr[d].rem_euclid(moduli[d]);
                }
            }
        }
    }

    let traj = MdTrajectory::new(n_atoms, frames, moduli, box_len, y_obs).unwrap();
    (traj, u_true, bonds)
}

/// MD-2: `8 x 8 x 8 = 512` atom 3D crystal lattice (`T = 128`) in 16-bit fractional dyadic PBC box
/// (`M = [65536, 65536, 65536]`, `L = [36.0, 36.0, 36.0] A`) with multi-branch phonons + slab drift.
fn build_dataset_md2_phonon_crystal() -> (MdTrajectory, Vec<i32>, Vec<(usize, usize)>) {
    let side = 8_usize;
    let n_atoms = side * side * side;
    let frames = 128_usize;
    let m = 65_536_i32;
    let moduli = [m, m, m];
    let box_len = [36.0_f32, 36.0_f32, 36.0_f32];
    let spacing = (m as f64) / (side as f64);
    let mut rng = SplitMix64::new(0x2026_1225_0002_BEEF);

    let mut bonds = Vec::new();
    for ix in 0..side {
        for iy in 0..side {
            for iz in 0..side {
                let a = (ix * side + iy) * side + iz;
                let nx = (((ix + 1) % side) * side + iy) * side + iz;
                let ny = (ix * side + ((iy + 1) % side)) * side + iz;
                let nz = (ix * side + iy) * side + ((iz + 1) % side);
                bonds.push((a, nx));
                bonds.push((a, ny));
                bonds.push((a, nz));
            }
        }
    }

    let mut u_true = vec![0_i32; n_atoms * 3 * frames];
    let mut y_obs = vec![0_i32; n_atoms * 3 * frames];

    for ix in 0..side {
        for iy in 0..side {
            for iz in 0..side {
                let a = (ix * side + iy) * side + iz;
                let x0 = (ix as f64) * spacing + 120.0;
                let y0 = (iy as f64) * spacing + 120.0;
                let z0 = (iz as f64) * spacing + 120.0;
                let kx = 2.0 * PI * (ix as f64) / (side as f64);
                let ky = 2.0 * PI * (iy as f64) / (side as f64);
                let kz = 2.0 * PI * (iz as f64) / (side as f64);

                let mut anharm = [[0.0_f64; 128]; 3];
                for d in 0..3 {
                    let mut st = 0.0_f64;
                    for t in 0..frames {
                        st = 0.88 * st + 14.0 * rng.next_gaussian();
                        anharm[d][t] = st;
                    }
                }

                for t in 0..frames {
                    let tf = t as f64;
                    let ph1 = 920.0 * (kx + ky - 2.0 * PI * tf / 40.0).sin();
                    let ph2 = 610.0 * (ky + kz - 2.0 * PI * tf / 26.0).cos();
                    let ph3 = 380.0 * (2.0 * kx - kz + 2.0 * PI * tf / 19.0).sin();

                    let ux = (x0 + 640.0 * tf + ph1 + 0.4 * ph3 + anharm[0][t]).round() as i32;
                    let uy = (y0 - 510.0 * tf + ph2 - 0.5 * ph1 + anharm[1][t]).round() as i32;
                    let uz = (z0 + 430.0 * tf + ph3 + 0.6 * ph2 + anharm[2][t]).round() as i32;
                    let arr = [ux, uy, uz];
                    for d in 0..3 {
                        let base = (a * 3 + d) * frames;
                        u_true[base + t] = arr[d];
                        y_obs[base + t] = arr[d].rem_euclid(m);
                    }
                }
            }
        }
    }

    let traj = MdTrajectory::new(n_atoms, frames, moduli, box_len, y_obs).unwrap();
    (traj, u_true, bonds)
}

/// MD-3 [NEGATIVE CONTROL A]: Uncorrelated high-temperature Brownian liquid solvent (`512` independent
/// particles, `T = 128`, `M = [4800, 4800, 4800]`, `L = 48.0 A`, pure 1st-order Markov random walk
/// `sigma_step = 24` ticks = `0.24 A` with zero inter-atom collective modes).
fn build_dataset_md3_brownian_solvent() -> (MdTrajectory, Vec<i32>, Vec<(usize, usize)>) {
    let n_atoms = 512_usize;
    let frames = 128_usize;
    let m = 4800_i32;
    let moduli = [m, m, m];
    let box_len = [48.0_f32, 48.0_f32, 48.0_f32];
    let mut rng = SplitMix64::new(0x2026_1225_0003_CAFE);

    let mut u_true = vec![0_i32; n_atoms * 3 * frames];
    let mut y_obs = vec![0_i32; n_atoms * 3 * frames];

    for a in 0..n_atoms {
        for d in 0..3 {
            let base = (a * 3 + d) * frames;
            let mut u = ((rng.next_u64() as usize) % (m as usize)) as i32;
            u_true[base] = u;
            y_obs[base] = u;
            for t in 1..frames {
                let step = (24.0 * rng.next_gaussian()).round() as i32;
                u += step;
                u_true[base + t] = u;
                y_obs[base + t] = u.rem_euclid(m);
            }
        }
    }

    let traj = MdTrajectory::new(n_atoms, frames, moduli, box_len, y_obs).unwrap();
    (traj, u_true, Vec::new())
}

/// MD-4 [NEGATIVE CONTROL B]: Coarse-stride Nyquist-aliased fast solvent (`512` atoms, `T = 64`,
/// `M = 4000`, `L = 40.0 A`) where frame-to-frame displacements frequently exceed `M/2 = 2000` ticks
/// (`20.0 A`), triggering `worldline_unwrap_half_box_aliasing` sheet errors!
fn build_dataset_md4_nyquist_aliased() -> (MdTrajectory, Vec<i32>, Vec<(usize, usize)>) {
    let n_atoms = 512_usize;
    let frames = 64_usize;
    let m = 4000_i32;
    let moduli = [m, m, m];
    let box_len = [40.0_f32, 40.0_f32, 40.0_f32];
    let mut rng = SplitMix64::new(0x2026_1225_0004_DEAD);

    let mut bonds = Vec::with_capacity(n_atoms / 2);
    let mut u_true = vec![0_i32; n_atoms * 3 * frames];
    let mut y_obs = vec![0_i32; n_atoms * 3 * frames];

    for pair in 0..(n_atoms / 2) {
        let a0 = pair * 2;
        let a1 = a0 + 1;
        bonds.push((a0, a1));
        for d in 0..3 {
            let base0 = (a0 * 3 + d) * frames;
            let base1 = (a1 * 3 + d) * frames;
            let mut u0 = ((rng.next_u64() as usize) % (m as usize)) as i32;
            let bond_off = if d == 0 { 140 } else { 15 };
            u_true[base0] = u0;
            u_true[base1] = u0 + bond_off;
            y_obs[base0] = u0.rem_euclid(m);
            y_obs[base1] = (u0 + bond_off).rem_euclid(m);

            let dir = if (pair + d) % 2 == 0 { 1 } else { -1 };
            for t in 1..frames {
                let big_step = dir * 2250 + ((180.0 * rng.next_gaussian()).round() as i32);
                u0 += big_step;
                let vib = (6.0 * rng.next_gaussian()).round() as i32;
                u_true[base0 + t] = u0;
                u_true[base1 + t] = u0 + bond_off + vib;
                y_obs[base0 + t] = u0.rem_euclid(m);
                y_obs[base1 + t] = (u0 + bond_off + vib).rem_euclid(m);
            }
        }
    }

    let traj = MdTrajectory::new(n_atoms, frames, moduli, box_len, y_obs).unwrap();
    (traj, u_true, bonds)
}

/// MD-5 [NEGATIVE CONTROL C]: Open-boundary non-periodic macromolecular cluster (`K = 0`, zero PBC wraps;
/// all atoms remain strictly inside `[500, 4300]` of `M = 4800`, `512` atoms, `T = 128`).
fn build_dataset_md5_open_cluster_zero_wrap() -> (MdTrajectory, Vec<i32>, Vec<(usize, usize)>) {
    let n_atoms = 512_usize;
    let frames = 128_usize;
    let m = 4800_i32;
    let moduli = [m, m, m];
    let box_len = [48.0_f32, 48.0_f32, 48.0_f32];
    let mut rng = SplitMix64::new(0x2026_1225_0005_F00D);

    let mut bonds = Vec::with_capacity(n_atoms - 1);
    for a in 0..(n_atoms - 1) {
        bonds.push((a, a + 1));
    }

    let mut u_true = vec![0_i32; n_atoms * 3 * frames];
    for a in 0..n_atoms {
        let s = a as f64;
        let x0 = 2400.0 + 700.0 * (0.04 * s).cos();
        let y0 = 2400.0 + 700.0 * (0.04 * s).sin();
        let z0 = 1600.0 + 3.1 * s;
        let base_pos = [x0, y0, z0];

        for d in 0..3 {
            let base = (a * 3 + d) * frames;
            let mut th = 0.0_f64;
            for t in 0..frames {
                let tf = t as f64;
                th = 0.90 * th + 1.5 * rng.next_gaussian();
                let breath = 140.0 * (2.0 * PI * tf / 64.0 + 0.5 * (d as f64)).sin()
                    * (2.0 * PI * s / 128.0).cos();
                let val = (base_pos[d] + breath + th).round() as i32;
                assert!(val >= 500 && val < 4300);
                u_true[base + t] = val;
            }
        }
    }

    let traj = MdTrajectory::new(n_atoms, frames, moduli, box_len, u_true.clone()).unwrap();
    (traj, u_true, bonds)
}

fn main() {
    let runs = 3_usize;
    println!("SATG Track 2 PBC-MD Benchmark Suite (Single-Threaded Native Rust --release, zstd level = 3)");
    println!("All header + box metadata + spectral + carry bytes included in bpc; Median of 3 runs\n");

    // -------------------------------------------------------------------------
    // DATASET MD-1: Solvated Helical Macromolecular Chains (Non-Dyadic Box)
    // -------------------------------------------------------------------------
    let (md1, u1, bonds1) = build_dataset_md1_helical_chains();
    let rows1 = vec![
        evaluate_md_codec(
            "SATG-MD CoupledSVD (Torus 0-Carry)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::CoupledSvdDct {
                            r_spatial: 12,
                            kt: 32,
                        },
                        carry_mode: MdCarryMode::TorusZeroCarry,
                        quant_step: 24.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "SATG-MD CoupledSVD (FundCarry G)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::CoupledSvdDct {
                            r_spatial: 12,
                            kt: 32,
                        },
                        carry_mode: MdCarryMode::FundamentalDomainCarry,
                        quant_step: 24.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "SATG-MD WorldlineDCT (Torus 0-G)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 28 },
                        carry_mode: MdCarryMode::TorusZeroCarry,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "SATG-MD WorldlineDCT (Hi-Fi q=6)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 48 },
                        carry_mode: MdCarryMode::FundamentalDomainCarry,
                        quant_step: 6.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "RawTemporalDCT-MD (No Unwrap!)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 28 },
                        carry_mode: MdCarryMode::NoUnwrapRaw,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (ord=2, q=28)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 28).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (ord=2, q=14)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 14).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (ord=2, q=8)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 8).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "XTC-SpatialDelta (q=14)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| encode_xtc_spatial_delta_zstd(tr, 14).unwrap(),
            |b| decode_xtc_spatial_delta_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (q=1 Lossless)",
            &md1,
            &u1,
            &bonds1,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 1).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
    ];
    print_md_table(
        "MD-1. Solvated Helical Macromolecular Chains Crossing Non-Dyadic PBC Box",
        "512 atoms x 3 x 128 frames (196608 coords), M=[4800,4800,5200] (48x48x52 A, 0.01 A ticks)",
        &rows1,
    );

    // -------------------------------------------------------------------------
    // DATASET MD-2: 3D Anharmonic Phonon Crystal Lattice (16-Bit Fractional Box)
    // -------------------------------------------------------------------------
    let (md2, u2, bonds2) = build_dataset_md2_phonon_crystal();
    let rows2 = vec![
        evaluate_md_codec(
            "SATG-MD CoupledSVD (Torus 0-Carry)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::CoupledSvdDct {
                            r_spatial: 10,
                            kt: 32,
                        },
                        carry_mode: MdCarryMode::TorusZeroCarry,
                        quant_step: 220.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "SATG-MD CoupledSVD (FundCarry G)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::CoupledSvdDct {
                            r_spatial: 10,
                            kt: 32,
                        },
                        carry_mode: MdCarryMode::FundamentalDomainCarry,
                        quant_step: 220.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "SATG-MD WorldlineDCT (Torus 0-G)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 28 },
                        carry_mode: MdCarryMode::TorusZeroCarry,
                        quant_step: 150.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "RawTemporalDCT-MD (No Unwrap!)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 28 },
                        carry_mode: MdCarryMode::NoUnwrapRaw,
                        quant_step: 150.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (ord=2, q=200)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 200).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (ord=2, q=80)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 80).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "XTC-SpatialDelta (q=200)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| encode_xtc_spatial_delta_zstd(tr, 200).unwrap(),
            |b| decode_xtc_spatial_delta_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (q=1 Lossless)",
            &md2,
            &u2,
            &bonds2,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 1).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
    ];
    print_md_table(
        "MD-2. 3D Anharmonic Phonon Crystal Lattice Crossing 16-Bit Fractional Dyadic Box",
        "512 atoms x 3 x 128 frames (196608 coords), M=[65536,65536,65536] (36x36x36 A, 0.00055 A ticks)",
        &rows2,
    );

    // -------------------------------------------------------------------------
    // DATASET MD-3 [NEGATIVE CONTROL A]: Uncorrelated Brownian Liquid Solvent
    // -------------------------------------------------------------------------
    let (md3, u3, bonds3) = build_dataset_md3_brownian_solvent();
    let rows3 = vec![
        evaluate_md_codec(
            "SATG-MD CoupledSVD (r=32, kt=64)",
            &md3,
            &u3,
            &bonds3,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::CoupledSvdDct {
                            r_spatial: 32,
                            kt: 64,
                        },
                        carry_mode: MdCarryMode::TorusZeroCarry,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "SATG-MD WorldlineDCT (kt=64)",
            &md3,
            &u3,
            &bonds3,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 64 },
                        carry_mode: MdCarryMode::TorusZeroCarry,
                        quant_step: 14.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicDelta1 (ord=1, q=28) [WIN]",
            &md3,
            &u3,
            &bonds3,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 1, 28).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicDelta1 (ord=1, q=14) [WIN]",
            &md3,
            &u3,
            &bonds3,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 1, 14).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicDelta1 (q=1 Lossless)[WIN]",
            &md3,
            &u3,
            &bonds3,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 1, 1).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
    ];
    print_md_table(
        "MD-3. [NEGATIVE CONTROL A] High-Temp Uncorrelated Brownian Liquid Solvent (1st-Order Markov)",
        "512 atoms x 3 x 128 frames, M=[4800]^3 (48 A) -- zero collective modes; TNG-MicDelta1 beats SATG-MD",
        &rows3,
    );

    // -------------------------------------------------------------------------
    // DATASET MD-4 [NEGATIVE CONTROL B]: Coarse-Stride Nyquist-Aliased Solvent
    // -------------------------------------------------------------------------
    let (md4, u4, bonds4) = build_dataset_md4_nyquist_aliased();
    let rows4 = vec![
        evaluate_md_codec(
            "SATG-MD WorldlineDCT (Aliased!)",
            &md4,
            &u4,
            &bonds4,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 24 },
                        carry_mode: MdCarryMode::TorusZeroCarry,
                        quant_step: 16.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "TNG-MicVelDPCM (ord=2, q=8) [WIN]",
            &md4,
            &u4,
            &bonds4,
            runs,
            |tr| encode_mic_velocity_dpcm_zstd(tr, 2, 8).unwrap(),
            |b| decode_mic_velocity_dpcm_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "XTC-SpatialDelta (q=8) [WIN]",
            &md4,
            &u4,
            &bonds4,
            runs,
            |tr| encode_xtc_spatial_delta_zstd(tr, 8).unwrap(),
            |b| decode_xtc_spatial_delta_zstd(b).unwrap(),
        ),
        evaluate_md_codec(
            "XTC-SpatialDelta (q=1 Lossless)",
            &md4,
            &u4,
            &bonds4,
            runs,
            |tr| encode_xtc_spatial_delta_zstd(tr, 1).unwrap(),
            |b| decode_xtc_spatial_delta_zstd(b).unwrap(),
        ),
    ];
    print_md_table(
        "MD-4. [NEGATIVE CONTROL B] Coarse-Stride Nyquist-Aliased Fast Dimers (|dx| >= L/2 Steps)",
        "512 atoms x 3 x 64 frames, M=[4000]^3 (40 A) -- steps >20 A break temporal unwrapping; TNG & XTC win",
        &rows4,
    );

    // -------------------------------------------------------------------------
    // DATASET MD-5 [NEGATIVE CONTROL C]: Open-Boundary Cluster (K = 0, Zero Wraps)
    // -------------------------------------------------------------------------
    let (md5, u5, bonds5) = build_dataset_md5_open_cluster_zero_wrap();
    let rows5 = vec![
        evaluate_md_codec(
            "SATG-MD WorldlineDCT (FundCarry)",
            &md5,
            &u5,
            &bonds5,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 24 },
                        carry_mode: MdCarryMode::FundamentalDomainCarry,
                        quant_step: 12.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
        evaluate_md_codec(
            "RawTemporalDCT-MD (No Unwrap)",
            &md5,
            &u5,
            &bonds5,
            runs,
            |tr| {
                encode_md(
                    tr,
                    &MdEncodeConfig {
                        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 24 },
                        carry_mode: MdCarryMode::NoUnwrapRaw,
                        quant_step: 12.0,
                    },
                )
                .unwrap()
            },
            |b| decode_md(b).unwrap(),
        ),
    ];
    print_md_table(
        "MD-5. [NEGATIVE CONTROL C] Open-Boundary Non-Periodic Cluster (K = 0, Zero PBC Crossings)",
        "512 atoms x 3 x 128 frames, M=[4800]^3 -- 0.0000 A gain over RawTemporalDCT while paying unwrap CPU",
        &rows5,
    );
}
