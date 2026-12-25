//! Track 2 integration, Lean-to-Rust physical invariant, DoS security, and fuzz tests
//! for 3D Periodic-Boundary Molecular Dynamics (`md_trajectory` and `md_baselines`).

use satg_codec::decompose::wrap_principal_diff;
use satg_codec::md_baselines::{
    decode_mic_velocity_dpcm_zstd, decode_xtc_spatial_delta_zstd, encode_mic_velocity_dpcm_zstd,
    encode_xtc_spatial_delta_zstd,
};
use satg_codec::md_trajectory::{
    compute_md_bpc, decode_md, encode_md, unwrap_worldlines_1d, validate_md_svd_complexity,
    MdCarryMode, MdEncodeConfig, MdSpectralMode, MdTrajectory, MD_HEADER_LEN,
};
use satg_codec::{DecodeError, EncodeError};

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
}

#[test]
fn test_md_isolated_decode_signatures_and_non_dyadic_worldline_exactness() {
    // Signature isolation verification: decoders accept ONLY `&[u8]`.
    let dec_satg: fn(&[u8]) -> Result<MdTrajectory, DecodeError> = decode_md;
    let dec_tng: fn(&[u8]) -> Result<MdTrajectory, DecodeError> = decode_mic_velocity_dpcm_zstd;
    let dec_xtc: fn(&[u8]) -> Result<MdTrajectory, DecodeError> = decode_xtc_spatial_delta_zstd;

    // Non-dyadic `.xtc`-style periodic box `M = [4800, 5000, 5200]` (`L = [48.0, 50.0, 52.0]` A)
    let moduli = [4800, 5000, 5200];
    let box_len = [48.0_f32, 50.0_f32, 52.0_f32];
    let n_atoms = 16_usize;
    let frames = 64_usize;

    // Build ground-truth smooth unwrapped worldlines crossing multiple negative & positive sheets
    let mut u_true = vec![0_i32; n_atoms * 3 * frames];
    let mut y_obs = vec![0_i32; n_atoms * 3 * frames];
    for a in 0..n_atoms {
        for d in 0..3 {
            let m = moduli[d];
            let base = (a * 3 + d) * frames;
            let k0 = (a as i32 % 5) - 2;
            for t in 0..frames {
                let phase = (t as f64) * 0.11 + (a as f64) * 0.37 + (d as f64) * 0.9;
                let drift = ((t as i32) * (35 - 14 * (d as i32))) + ((a as i32) * 190);
                let osc = (420.0 * phase.sin()).round() as i32;
                let u_val = k0 * m + drift + osc;
                u_true[base + t] = u_val;
                y_obs[base + t] = u_val.rem_euclid(m);
            }
        }
    }

    let traj = MdTrajectory::new(n_atoms, frames, moduli, box_len, y_obs).unwrap();

    // Verify Lean Theorem 3 (`worldline_unwrap_exact_up_to_initial_sheet`):
    let unw = unwrap_worldlines_1d(&traj).unwrap();
    for a in 0..n_atoms {
        for d in 0..3 {
            let base = (a * 3 + d) * frames;
            for t in 0..frames {
                let disp_est = unw.u_est[base + t] - unw.u_est[base];
                let disp_true = u_true[base + t] - u_true[base];
                assert_eq!(disp_est, disp_true, "worldline relative displacement mismatch");
            }
        }
    }

    // Verify exact lossless round-trip of TNG-style (`q_step = 1`, orders 1 & 2) and XTC-style (`q_step = 1`)
    for order in [1_u8, 2_u8] {
        let b_tng = encode_mic_velocity_dpcm_zstd(&traj, order, 1).unwrap();
        let d_tng = dec_tng(&b_tng).unwrap();
        assert_eq!(d_tng, traj);
    }
    let b_xtc = encode_xtc_spatial_delta_zstd(&traj, 1).unwrap();
    let d_xtc = dec_xtc(&b_xtc).unwrap();
    assert_eq!(d_xtc, traj);

    // Verify SATG-MD round-trip on both `TorusZeroCarry` (including negative unwrapped sheets!) and `FundamentalDomainCarry`
    for carry_mode in [MdCarryMode::TorusZeroCarry, MdCarryMode::FundamentalDomainCarry] {
        let cfg_dct = MdEncodeConfig {
            spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 24 },
            carry_mode,
            quant_step: 4.0,
        };
        let b_satg = encode_md(&traj, &cfg_dct).unwrap();
        assert!(compute_md_bpc(b_satg.len(), traj.total_coords()) > 0.0);
        let d_satg = dec_satg(&b_satg).unwrap();
        // `validate()` enforces `0 <= y < M_d` across all negative-sheet worldlines (`rem_euclid` vs `%` contract!)
        d_satg.validate().expect("decoded MD coordinates must lie strictly in [0, M_d)");
        assert_eq!(d_satg.n_atoms, n_atoms);
        assert_eq!(d_satg.grid_moduli, moduli);
    }
}

#[test]
fn test_torus_zero_carry_vs_fundamental_carry_and_nyquist_aliasing_dichotomy() {
    // 1. Verify Lean Theorem 4 (`worldline_unwrap_half_box_aliasing`):
    // Even modulus `M = 2 * H = 1000` (`H = 500`): stepping from `0` to `500` aliases to `-500`!
    let traj_alias = MdTrajectory::new(
        1,
        2,
        [1000, 1000, 1000],
        [10.0, 10.0, 10.0],
        vec![0, 500, 0, 0, 0, 0],
    )
    .unwrap();
    let unw_alias = unwrap_worldlines_1d(&traj_alias).unwrap();
    assert_eq!(unw_alias.u_est[0], 0);
    assert_eq!(unw_alias.u_est[1], -500);
    assert_eq!(unw_alias.u_est[1] - 500, -1000);

    // 2. Verify Lean Theorems 5, 6, and 7 on two covalently bonded atoms straddling a PBC wall
    //    in BOTH upward (`+M`) and downward (`< 0` negative sheet!) directions!
    let m = 4000_i32;
    let frames = 32_usize;
    let mut coords = vec![0_i32; 2 * 3 * frames];
    for t in 0..frames {
        // Axis 0 (`x`): downward crossing across `0` into negative sheet (`u0 = 60 - 5*t -> -95`)!
        let u0_x = 60 - (t as i32) * 5;
        let u1_x = u0_x + 150;
        coords[0 * frames + t] = u0_x.rem_euclid(m);
        coords[3 * frames + t] = u1_x.rem_euclid(m);

        // Axis 1 (`y`): upward crossing across `4000` (`u0 = 3940 + 5*t -> 4095`)
        let u0_y = 3940 + (t as i32) * 5;
        let u1_y = u0_y - 150;
        coords[1 * frames + t] = u0_y.rem_euclid(m);
        coords[4 * frames + t] = u1_y.rem_euclid(m);
    }
    let traj = MdTrajectory::new(2, frames, [m, m, m], [40.0, 40.0, 40.0], coords).unwrap();

    let cfg_torus = MdEncodeConfig {
        spectral_mode: MdSpectralMode::WorldlineDct1D { kt: 6 },
        carry_mode: MdCarryMode::TorusZeroCarry,
        quant_step: 18.0,
    };
    let cfg_fund = MdEncodeConfig {
        carry_mode: MdCarryMode::FundamentalDomainCarry,
        ..cfg_torus
    };
    let cfg_raw = MdEncodeConfig {
        carry_mode: MdCarryMode::NoUnwrapRaw,
        ..cfg_torus
    };

    let bytes_torus = encode_md(&traj, &cfg_torus).unwrap();
    let bytes_fund = encode_md(&traj, &cfg_fund).unwrap();
    let bytes_raw = encode_md(&traj, &cfg_raw).unwrap();

    let g_len_torus = u32::from_le_bytes([
        bytes_torus[52],
        bytes_torus[53],
        bytes_torus[54],
        bytes_torus[55],
    ]);
    assert_eq!(g_len_torus, 0);

    let dec_torus = decode_md(&bytes_torus).unwrap();
    dec_torus.validate().expect("TorusZeroCarry output must stay in [0, M_d)");
    let dec_fund = decode_md(&bytes_fund).unwrap();
    dec_fund.validate().expect("FundamentalDomainCarry output must stay in [0, M_d)");
    let dec_raw = decode_md(&bytes_raw).unwrap();

    let mut max_mic_bond_err_torus = 0_i32;
    let mut max_mic_bond_err_raw = 0_i32;
    let mut max_fund_err_fund = 0_i32;

    for t in 0..frames {
        // Check downward-crossing axis `x` (`true bond_x = u1_x - u0_x = +150`)
        let bond_x_torus =
            wrap_principal_diff(dec_torus.coords[3 * frames + t] - dec_torus.coords[t], m);
        let bond_x_raw = wrap_principal_diff(dec_raw.coords[3 * frames + t] - dec_raw.coords[t], m);
        max_mic_bond_err_torus = max_mic_bond_err_torus.max((bond_x_torus - 150).abs());
        max_mic_bond_err_raw = max_mic_bond_err_raw.max((bond_x_raw - 150).abs());
        max_fund_err_fund = max_fund_err_fund.max((dec_fund.coords[t] - traj.coords[t]).abs());
    }

    assert!(
        max_mic_bond_err_torus < 25,
        "TorusZeroCarry MIC bond error too large: {}",
        max_mic_bond_err_torus
    );
    assert!(
        max_fund_err_fund < 25,
        "FundamentalDomainCarry failed to suppress [0, M) wrap flip: {}",
        max_fund_err_fund
    );
    assert!(
        max_mic_bond_err_raw > 1000,
        "Expected catastrophic mid-box MIC bond rupture without unwrapping, got {}",
        max_mic_bond_err_raw
    );
}

#[test]
fn test_md_adversarial_security_svd_dos_bombs_and_fuzz() {
    // 1. Direct SVD complexity DoS guard (`16384 atoms * 3 * 512 frames * 512 rank = 12.88B ops > 134.2M`)
    assert_eq!(
        validate_md_svd_complexity(16_384, 512, 512, 64),
        Err(DecodeError::InvalidSpectralParams)
    );

    // 2. Unvalidated struct-literal `MdTrajectory` defense (`i32::MAX` / `i32::MIN` coordinates)
    let bogus = MdTrajectory {
        n_atoms: 1,
        frames: 2,
        grid_moduli: [100, 100, 100],
        box_lengths_angstrom: [10.0, 10.0, 10.0],
        coords: vec![i32::MAX, i32::MIN, 0, 0, 0, 0],
    };
    assert_eq!(
        unwrap_worldlines_1d(&bogus).err(),
        Some(EncodeError::SampleOutOfRange)
    );
    assert_eq!(
        encode_mic_velocity_dpcm_zstd(&bogus, 2, 1).err(),
        Some(EncodeError::SampleOutOfRange)
    );
    assert_eq!(
        encode_xtc_spatial_delta_zstd(&bogus, 1).err(),
        Some(EncodeError::SampleOutOfRange)
    );

    let valid_traj = MdTrajectory::new(
        8,
        16,
        [2048, 2048, 2048],
        [25.0, 25.0, 25.0],
        (0..(8 * 3 * 16)).map(|i| (i * 37) % 2048).collect(),
    )
    .unwrap();
    let valid_cfg = MdEncodeConfig {
        spectral_mode: MdSpectralMode::CoupledSvdDct {
            r_spatial: 4,
            kt: 8,
        },
        carry_mode: MdCarryMode::FundamentalDomainCarry,
        quant_step: 8.0,
    };
    let valid_pkt = encode_md(&valid_traj, &valid_cfg).unwrap();
    assert_eq!(decode_md(&valid_pkt).unwrap().n_atoms, 8);

    // 3. Explicit 1-bit payload corruption MUST be rejected with `ChecksumMismatch`
    let mut pkt_bad_crc = valid_pkt.clone();
    pkt_bad_crc[MD_HEADER_LEN] ^= 0x01;
    assert_eq!(decode_md(&pkt_bad_crc), Err(DecodeError::ChecksumMismatch));

    let reseal_crc = |pkt: &mut [u8]| {
        let mut h = crc32fast::Hasher::new();
        h.update(&pkt[0..56]);
        h.update(&pkt[MD_HEADER_LEN..]);
        let crc = h.finalize().to_le_bytes();
        pkt[56..60].copy_from_slice(&crc);
    };

    // 4. Forged `MAX_VOXELS` overflow header (`200_000 atoms * 3 * 1000 frames = 600M > 16.77M`)
    let mut pkt_vox = valid_pkt.clone();
    pkt_vox[8..12].copy_from_slice(&200_000_u32.to_le_bytes());
    pkt_vox[12..16].copy_from_slice(&1_000_u32.to_le_bytes());
    reseal_crc(&mut pkt_vox);
    assert_eq!(decode_md(&pkt_vox), Err(DecodeError::InvalidDimensions));

    // 5. Forged `CoupledSvdDct` FLOP-DoS header (`10_000 atoms * 3 * 512 frames = 15.36M <= MAX_VOXELS`,
    //    `r_spatial = 512, kt = 1` -> `7.86B` MACs > `134.2M`)
    let mut pkt_svd_dos = valid_pkt.clone();
    pkt_svd_dos[5] = 0x04;
    pkt_svd_dos[8..12].copy_from_slice(&10_000_u32.to_le_bytes());
    pkt_svd_dos[12..16].copy_from_slice(&512_u32.to_le_bytes());
    pkt_svd_dos[40..42].copy_from_slice(&512_u16.to_le_bytes());
    pkt_svd_dos[42..44].copy_from_slice(&1_u16.to_le_bytes());
    pkt_svd_dos[52..56].copy_from_slice(&0_u32.to_le_bytes());
    let z_len = valid_pkt.len() - MD_HEADER_LEN;
    pkt_svd_dos[48..52].copy_from_slice(&(z_len as u32).to_le_bytes());
    reseal_crc(&mut pkt_svd_dos);
    assert_eq!(decode_md(&pkt_svd_dos), Err(DecodeError::InvalidSpectralParams));

    // 6. Forged `zstd` decompression bomb inside `g_slice` (`2 MiB` expanding past `max_g_raw = 34` bytes!
    //    If `Read::take` / `out.len() > max_expected` is removed, `deserialize_md_carries` returns
    //    `TrailingBytes` AFTER allocating 2 MiB instead of pre-capped `SectionLengthMismatch`!)
    let z_1x1 = zstd::stream::encode_all(&[0_u8; 12][..], 3).unwrap();
    let bomb_g = zstd::stream::encode_all(&vec![0_u8; 2 * 1024 * 1024][..], 3).unwrap();
    let mut pkt_bomb = vec![0_u8; MD_HEADER_LEN + z_1x1.len() + bomb_g.len()];
    pkt_bomb[0..4].copy_from_slice(b"SGMD");
    pkt_bomb[4] = 0x01;
    pkt_bomb[5] = 0x01; // WorldlineDct1D + FundamentalDomainCarry
    pkt_bomb[8..12].copy_from_slice(&1_u32.to_le_bytes());
    pkt_bomb[12..16].copy_from_slice(&1_u32.to_le_bytes());
    for d in 0..3 {
        pkt_bomb[16 + d * 4..20 + d * 4].copy_from_slice(&1024_i32.to_le_bytes());
        pkt_bomb[28 + d * 4..32 + d * 4].copy_from_slice(&10.0_f32.to_le_bytes());
    }
    pkt_bomb[40..42].copy_from_slice(&1_u16.to_le_bytes());
    pkt_bomb[44..48].copy_from_slice(&1.0_f32.to_le_bytes());
    pkt_bomb[48..52].copy_from_slice(&(z_1x1.len() as u32).to_le_bytes());
    pkt_bomb[52..56].copy_from_slice(&(bomb_g.len() as u32).to_le_bytes());
    pkt_bomb[MD_HEADER_LEN..MD_HEADER_LEN + z_1x1.len()].copy_from_slice(&z_1x1);
    pkt_bomb[MD_HEADER_LEN + z_1x1.len()..].copy_from_slice(&bomb_g);
    reseal_crc(&mut pkt_bomb);
    assert_eq!(decode_md(&pkt_bomb), Err(DecodeError::SectionLengthMismatch));

    // 7. Forged non-canonical `0x80 0x00` varint padding inside `g_slice`
    let g_noncanon = zstd::stream::encode_all(&[1, 0, 0, 0, 0x80, 0x00, 0x02][..], 3).unwrap();
    let mut pkt_varint = vec![0_u8; MD_HEADER_LEN + z_1x1.len() + g_noncanon.len()];
    pkt_varint[0..4].copy_from_slice(b"SGMD");
    pkt_varint[4] = 0x01;
    pkt_varint[5] = 0x01;
    pkt_varint[8..12].copy_from_slice(&1_u32.to_le_bytes());
    pkt_varint[12..16].copy_from_slice(&1_u32.to_le_bytes());
    for d in 0..3 {
        pkt_varint[16 + d * 4..20 + d * 4].copy_from_slice(&1024_i32.to_le_bytes());
        pkt_varint[28 + d * 4..32 + d * 4].copy_from_slice(&10.0_f32.to_le_bytes());
    }
    pkt_varint[40..42].copy_from_slice(&1_u16.to_le_bytes());
    pkt_varint[44..48].copy_from_slice(&1.0_f32.to_le_bytes());
    pkt_varint[48..52].copy_from_slice(&(z_1x1.len() as u32).to_le_bytes());
    pkt_varint[52..56].copy_from_slice(&(g_noncanon.len() as u32).to_le_bytes());
    pkt_varint[MD_HEADER_LEN..MD_HEADER_LEN + z_1x1.len()].copy_from_slice(&z_1x1);
    pkt_varint[MD_HEADER_LEN + z_1x1.len()..].copy_from_slice(&g_noncanon);
    reseal_crc(&mut pkt_varint);
    assert_eq!(decode_md(&pkt_varint), Err(DecodeError::CarryArithmeticOverflow));

    // 8. 1,000-case adversarial mutation/random-packet fuzz sweep across all 3 isolated MD decoders
    let valid_tng = encode_mic_velocity_dpcm_zstd(&valid_traj, 2, 4).unwrap();
    let valid_xtc = encode_xtc_spatial_delta_zstd(&valid_traj, 4).unwrap();
    let mut rng = SplitMix64::new(0x2026_1225_CAFE_BEEF);
    for case_idx in 0..1_000_usize {
        let mut buf = match case_idx % 4 {
            0 => valid_pkt.clone(),
            1 => valid_tng.clone(),
            2 => valid_xtc.clone(),
            _ => {
                let len = (rng.next_u64() as usize) % 180;
                (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect()
            }
        };
        if !buf.is_empty() {
            let flips = 1 + ((rng.next_u64() as usize) % 4);
            for _ in 0..flips {
                let pos = (rng.next_u64() as usize) % buf.len();
                buf[pos] ^= 1_u8 << ((rng.next_u64() % 8) as u32);
            }
            if case_idx % 5 == 0 {
                let trunc = (rng.next_u64() as usize) % buf.len();
                buf.truncate(trunc);
            }
        }
        let _ = decode_md(&buf);
        let _ = decode_mic_velocity_dpcm_zstd(&buf);
        let _ = decode_xtc_spatial_delta_zstd(&buf);
    }
}
